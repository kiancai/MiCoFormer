"""Run the single-card V4.4 non-MA abundance ablation and its real-data probe."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from micoformer.config import DataConfig, ModelConfig, REFERENCE_LAMBDAS, RunConfig, TrainConfig
from micoformer.data.collate import batch_to_device, update_batch_digest
from micoformer.data.corruption import deterministic_negative_ids
from micoformer.data.datasets import CorpusDataset
from micoformer.data.genus import load_genus_data
from micoformer.data.loaders import TrainingData
from micoformer.data.samplers import LengthBucketSampler
from micoformer.data.unifrac import load_unifrac_assets
from micoformer.models import MiCoFormer
from micoformer.utils.io import atomic_json, sha256_file
from micoformer.workflows.checkpoints import _load_resume, _save_training_checkpoint
from micoformer.workflows.distributed import _init_distributed, _seed_all
from micoformer.workflows.pretrain import (
    _make_optimizer, _make_scheduler, fingerprint_initial_model, load_negative_pool,
    run_training, validate_preparation,
)
from micoformer.workflows.validation import _validate_epoch, _weighted_loss

METHODS = ("rclr", "fixed_log", "top8", "threshold_0p1")
GOLD_ARMS = ("gold-batch", "length-global", "gold-global", "gold-learned")


def build_config(root: Path, method: str, arm: str, phase: str, epochs: int) -> RunConfig:
    prepared = root / "inputs/prepared"
    data = DataConfig(
        corpus=root / "inputs/MCFCorpusV4.4.gg2.h5ad",
        train_rows=prepared / "train_rows.npy",
        val_rows=prepared / "val_rows.npy",
        preparation_manifest=prepared / "preparation.json",
        negative_pool=prepared / "pool.npy",
        batch_annotations=root / "inputs/gold.npz",
    )
    learned = arm == "gold-learned"
    return RunConfig(
        data=data,
        output_root=root / "runs" / (arm if phase == "train" else "probe-" + arm),
        training=TrainConfig(
            max_epochs=epochs, min_epochs=epochs, early_stopping_patience=None,
            snapshot_interval=1, validation_unmasked_diagnostics=False, loss_reference="fixed",
            gold_homogeneous_share=.5 if arm.startswith("gold-") else 0.0,
            global_query_negatives=arm.endswith("-global"),
        ),
        model=ModelConfig(abundance_input=method, identity_type="learned" if learned else "fixed",
                          match_fixed_initialization=learned),
    ).normalized()


def check_input_transforms() -> None:
    x = torch.tensor([
        [0.28, 0.18, 0.12, 0.10, 0.08, 0.07, 0.06, 0.04, 0.03, 0.02, .0004, .00008],
        [0.20, 0.30, 0.10, 0.30, 0.10, 1, 1, 1, 1, 1, 1, 1],
    ], dtype=torch.float32)
    padding = torch.zeros_like(x, dtype=torch.bool)
    padding[1, 5:] = True
    hide = torch.zeros_like(padding)
    hide[:, [0, 1]] = True
    empty = torch.zeros_like(hide)

    def rclr_target(a):
        log = a.log().masked_fill(padding, 0.0)
        return (log - log.sum(dim=1, keepdim=True) / (~padding).sum(dim=1, keepdim=True)).masked_fill(padding, 0.0)

    target = rclr_target(x)
    mutated = rclr_target(x * torch.where(hide, 3.0, 1.0))
    assert not torch.equal(target[hide], mutated[hide])
    visible = ~(padding | hide)
    def expected(method):
        out = torch.zeros_like(x)
        for i, selector in enumerate(visible):
            a = x[i, selector]
            if method == "fixed_log":
                transformed = torch.log1p(1e4 * a / a.sum())
            else:
                log = a.log()
                if method == "top8":
                    ref = log.topk(min(8, len(log))).values
                elif method == "threshold_0p1":
                    ref = log[(a / a.sum()) >= 0.001]
                else:
                    ref = log
                transformed = log - ref.mean()
            out[i, selector] = transformed
        return out

    for method in METHODS:
        for query, mlm in ((hide, empty), (empty, hide)):
            actual, encoder_padding = MiCoFormer._prepare_abundance_input(target, padding, query, mlm, method)
            change, _ = MiCoFormer._prepare_abundance_input(mutated, padding, query, mlm, method)
            torch.testing.assert_close(actual, expected(method), atol=2e-6, rtol=0)
            torch.testing.assert_close(actual, change, atol=2e-6, rtol=0)
            torch.testing.assert_close(encoder_padding, padding | query)
    boundary = torch.tensor([[.001, .499, .5]]).log()
    empty = torch.zeros_like(boundary, dtype=torch.bool)
    actual, _ = MiCoFormer._prepare_abundance_input(boundary, empty, empty, empty, "threshold_0p1")
    torch.testing.assert_close(actual, boundary - boundary.mean())
    print("Input formulas, small supports, Query padding, MLM identity, and hidden-value cancellation passed", flush=True)


def check_batch_policies() -> None:
    n = 413
    ds = list(range(n))
    labels = np.resize(np.array([0, 0, 0, 2, 2, 5, -1], dtype=np.int32), n)
    projects = np.arange(n, dtype=np.int32) % 9
    sizes = np.arange(n) % 140
    args = dict(batch_size=16, num_replicas=1, rank=0, seed=42)
    first = LengthBucketSampler(ds, sizes, **args)
    unchanged = LengthBucketSampler(ds, sizes, gold=labels, project=projects, **args)
    mixed = LengthBucketSampler(ds, sizes, gold=labels, project=projects, homogeneous_share=.5, **args)
    for epoch in (0, 1):
        for sampler in (first, unchanged, mixed):
            sampler.set_epoch(epoch)
        assert list(first) == list(unchanged)
        order = list(mixed)
        assert sorted(order) == ds and len(order) == n
        assert order == list(mixed)
        assert mixed.batch_statistics["designated_homogeneous_batches"] > 0
        assert mixed.batch_statistics["mixed_batches_with_distinct_gold"] > 0
    genus = np.array([[2, 3, 4], [3, 7, 8]])
    query = np.array([[True, False, False], [True, False, False]])
    support = (np.array([0, 1, 2, 3]), np.array([1, 5, 6]))
    observed = np.arange(2, 50)
    for prefer_batch in (True, False):
        negative = deterministic_negative_ids(
            genus, query, support, observed, np.array([83, 91]),
            seed=42, stream=1, epoch=0, prefer_batch=prefer_batch,
        )
        for i in range(2):
            assert int(negative[i, 0]) not in support[i] + 2
            if prefer_batch:
                assert int(negative[i, 0]) in support[1-i] + 2
        assert not negative[~query].any()
    print("Baseline batch parity, exact epoch coverage, GOLD mixture and strict negative exclusion passed", flush=True)


def probe(config: RunConfig, steps: int) -> None:
    probe_started = perf_counter()
    t = config.training
    record = validate_preparation(
        config.data.preparation_manifest, config.data.corpus, config.data.train_rows,
        config.data.val_rows, config.data.negative_pool,
    )
    gold = config.data.batch_annotations
    manifest = json.loads(gold.with_name("gold_manifest.json").read_text())
    if sha256_file(gold) != manifest["sha256"] or manifest["train_sha256"] != record["splits"]["train"]["sha256"]:
        raise ValueError("GOLD data fingerprint mismatch")
    record["batch_annotations_sha256"] = manifest["sha256"]
    long_path = config.data.train_rows.parent / "long_batch.npy"
    if sha256_file(long_path) != record["splits"]["long_batch"]["sha256"]:
        raise ValueError("long-bucket probe rows mismatch")
    genus = load_genus_data(config.data.corpus)
    assets = load_unifrac_assets(config.data.corpus)
    record["unifrac"] = assets.identity
    lambdas = dict(REFERENCE_LAMBDAS[t.loss_reference or config.model.identity_type], unifrac=t.unifrac_weight)
    rank, world, _, device = _init_distributed()
    try:
        if world != 1 or device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("probe requires one CUDA device with BF16")
        _seed_all(t.seed)
        model = MiCoFormer(
            genus.prior_table, config.model, unifrac_lengths=assets.branch_lengths,
            teacher_temperature=t.unifrac_teacher_temperature, student_temperature=t.unifrac_student_temperature,
        )
        model.vocabulary = genus.vocabulary
        initial_sha = fingerprint_initial_model(model)
        model.to(device)
        optimizer = _make_optimizer(model, t)
        _seed_all(t.seed)
        data = TrainingData.from_config(
            config, rank=rank, world=world, observed=load_negative_pool(config.data, genus.observed_genus_ids),
            unifrac_assets=assets,
        )
        ddp = DDP(model, device_ids=[device.index], output_device=device.index, broadcast_buffers=False,
                  find_unused_parameters=False, gradient_as_bucket_view=True, static_graph=True)
        scheduler = _make_scheduler(
            optimizer, total_steps=t.max_epochs * len(data.train_loader), warmup_ratio=t.warmup_ratio,
            base_lr=t.learning_rate, minimum_lr=t.minimum_lr,
        )

        def update(batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = ddp(**batch_to_device(batch, device))
                loss = _weighted_loss(output, lambdas)
            if not torch.isfinite(loss) or not all(torch.isfinite(result.loss) for result in output.values()):
                raise RuntimeError("nonfinite probe loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(ddp.parameters(), t.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            return float(loss.detach()), float(norm.detach())

        long = CorpusDataset(config.data.corpus, np.load(long_path, allow_pickle=False), max_seq_len=config.model.max_seq_len,
                             resident=True, include_full_abundance=True)
        data.set_train_epoch(0)
        ddp.train()
        torch.cuda.reset_peak_memory_stats(device)
        long_batch = data.train_loader.collate_fn([long[i] for i in range(len(long))])
        if len(long_batch["row_ids"]) != t.batch_size_per_rank:
            raise RuntimeError("probe did not exercise the intended longest full batch")
        long_digest = hashlib.sha256()
        update_batch_digest(long_digest, long_batch)
        long_loss, long_grad = update(long_batch)
        torch.cuda.synchronize(device)
        long_peak = torch.cuda.max_memory_reserved(device) / 2**30
        print(f"Longest batch {long_batch['genus_ids'].shape} peak {long_peak:.2f} GiB", flush=True)

        digest = hashlib.sha256()
        warmup = min(20, steps // 4)
        timings = []
        tick = perf_counter()
        for i, batch in enumerate(islice(data.train_loader, steps)):
            update_batch_digest(digest, batch)
            loss, grad = update(batch)
            torch.cuda.synchronize(device)
            now = perf_counter()
            if i >= warmup:
                timings.append(now - tick)
            tick = now
        if len(timings) != steps - warmup:
            raise RuntimeError("probe did not execute all requested representative batches")
        train_peak = torch.cuda.max_memory_reserved(device) / 2**30
        val_digest = hashlib.sha256()
        data.reset_validation()
        started = perf_counter()
        val = _validate_epoch(ddp, data.val_loader, lambdas=lambdas, rank=rank, device=device,
                              unmasked_diagnostics=False, batch_digest=val_digest)
        val_seconds = perf_counter() - started
        val_loss = val["loss"]["weighted_total"]
        if not np.isfinite(val_loss):
            raise RuntimeError("nonfinite probe validation loss")

        # Exercise the normal complete-checkpoint path and strict restoration.
        started = perf_counter()
        checkpoint = _save_training_checkpoint(
            config=config, ddp=ddp, optimizer=optimizer, scheduler=scheduler, epoch=0, global_step=steps + 1,
            best_score=val_loss, meaningful_anchor=val_loss, stale_epochs=0, lambdas=lambdas,
            preparation=record, validation=val, is_absolute_best=True, rank=rank, world=world, device=device,
        )
        checkpoint_seconds = perf_counter() - started
        first_parameter = next(model.parameters())
        expected = first_parameter.detach().flatten()[:1024].clone()
        with torch.no_grad():
            first_parameter.zero_()
        epoch, restored_steps, *_ = _load_resume(
            Path(checkpoint["last"]), config=config, preparation=record, lambdas=lambdas, ddp=ddp,
            optimizer=optimizer, scheduler=scheduler, rank=rank, world=world, device=device,
        )
        torch.testing.assert_close(first_parameter.detach().flatten()[:1024], expected, rtol=0, atol=0)
        if (epoch, restored_steps) != (1, steps + 1) or scheduler.last_epoch != steps + 1:
            raise RuntimeError("probe checkpoint did not restore exact optimizer progress")
        properties = torch.cuda.get_device_properties(device)
        result = dict(
            status="PASS", method=config.model.abundance_input, total_gpu_gib=properties.total_memory / 2**30,
            peak_reserved_gib=max(train_peak, torch.cuda.max_memory_reserved(device) / 2**30),
            longest_batch_peak_gib=long_peak, longest_batch_shape=list(long_batch["genus_ids"].shape),
            train_seconds_per_step=float(np.mean(timings)), representative_steps=steps, warmup_steps=warmup,
            train_seconds_per_step_p90=float(np.percentile(timings, 90)), steps_per_epoch=len(data.train_loader),
            validation_seconds=val_seconds, checkpoint_seconds=checkpoint_seconds, validation=val,
            initial_model_sha256=initial_sha, longest_batch_sha256=long_digest.hexdigest(),
            train_batch_sha256=digest.hexdigest(), validation_batch_sha256=val_digest.hexdigest(),
            batch_composition=data.train_sampler.batch_statistics,
            checkpoint=checkpoint, longest_loss=long_loss, longest_grad=long_grad, last_loss=loss, last_grad=grad,
            restored_steps=restored_steps, wall_seconds=perf_counter() - probe_started,
        )
        atomic_json(config.output_root / "audit/probe.json", result)
        print(f"Probe passed at {result['train_seconds_per_step']:.3f} s/step", flush=True)
    finally:
        if "data" in locals():
            data.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("check", "probe", "train"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--arm", choices=GOLD_ARMS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--probe-steps", type=int, default=160)
    parser.add_argument("--stop-at", type=float)
    parser.add_argument("--epoch-estimate", type=float, default=0)
    parser.add_argument("--validation-reserve", type=float, default=0)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    check_input_transforms()
    if args.phase == "check":
        check_batch_policies()
        return
    if args.root is None or args.method is None or args.arm is None:
        parser.error("probe and train require an experiment root, method and arm")
    if not 1 <= args.epochs <= 10:
        parser.error("experiment epoch count must be between one and ten")
    config = build_config(args.root, args.method, args.arm, args.phase, args.epochs)
    if args.phase == "probe":
        if args.probe_steps < 24:
            parser.error("probe requires at least 24 steps")
        probe(config, args.probe_steps)
    else:
        if not args.stop_at:
            parser.error("formal experiment requires a deadline")
        run_training(config, resume=args.resume, audit_batches=True, stop_at=args.stop_at,
                     epoch_estimate=args.epoch_estimate, validation_reserve=args.validation_reserve)


if __name__ == "__main__":
    main()
