"""Run the single-card V4.4 non-MA abundance ablation and its real-data probe."""

import argparse
import hashlib
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from micoformer.config import DataConfig, ModelConfig, REFERENCE_LAMBDAS, RunConfig, TrainConfig
from micoformer.data.collate import batch_to_device, update_batch_digest
from micoformer.data.datasets import CorpusDataset
from micoformer.data.genus import load_genus_data
from micoformer.data.loaders import TrainingData
from micoformer.data.unifrac import load_unifrac_assets
from micoformer.models import MiCoFormer
from micoformer.utils.io import atomic_json, sha256_file
from micoformer.workflows.checkpoints import _load_resume, _save_training_checkpoint
from micoformer.workflows.distributed import _init_distributed, _seed_all
from micoformer.workflows.pretrain import (
    _make_optimizer, _make_scheduler, add_prior_anchor, fingerprint_initial_model, load_negative_pool,
    run_training, validate_preparation,
)
from micoformer.workflows.validation import _validate_epoch, _weighted_loss

METHODS = ("rclr", "fixed_log", "top8", "threshold_0p1")
IDENTITIES = ("fixed", "learned", "residual", "learned_prior")


def build_config(root: Path, method: str, identity: str, seed: int, phase: str, epochs: int) -> RunConfig:
    prepared = root / "inputs/prepared"
    data = DataConfig(
        corpus=root / "inputs/MCFCorpusV4.4.gg2.h5ad",
        train_rows=prepared / "train_rows.npy",
        val_rows=prepared / "val_rows.npy",
        preparation_manifest=prepared / "preparation.json",
        negative_pool=prepared / "pool.npy",
    )
    arm = f"{identity}-s{seed}"
    learned = identity in ("learned", "learned_prior")
    return RunConfig(
        data=data,
        output_root=root / "runs" / (arm if phase == "train" else "probe-" + arm),
        training=TrainConfig(
            max_epochs=epochs, min_epochs=epochs, early_stopping_patience=None, seed=seed,
            snapshot_interval=1, validation_unmasked_diagnostics=False, loss_reference="fixed",
            prior_anchor_weight=.1 if identity == "residual" else 0.0,
        ),
        model=ModelConfig(
            abundance_input=method, identity_type="learned" if learned else "fixed",
            prior_residual_rank=32 if identity == "residual" else 0,
            match_fixed_initialization=learned,
            initialize_learned_with_prior=identity == "learned_prior",
        ),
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


def check_identity() -> None:
    prior = torch.randn((8116, 768), generator=torch.Generator().manual_seed(9))
    prior[:2].zero_()
    models = []
    for config in (
        ModelConfig(num_layers=1),
        ModelConfig(num_layers=1, identity_type="learned", match_fixed_initialization=True),
        ModelConfig(num_layers=1, prior_residual_rank=32),
        ModelConfig(num_layers=1, identity_type="learned", match_fixed_initialization=True,
                    initialize_learned_with_prior=True),
    ):
        torch.manual_seed(42)
        models.append(MiCoFormer(prior, config))
    full_fixed = fingerprint_initial_model(models[0])
    assert all(fingerprint_initial_model(model, shared_only=True) == full_fixed for model in models)
    assert all(torch.equal(model.prior_table, prior) for model in models)
    fixed, residual = (models[i].backbone.input_stem for i in (0, 2))
    ids = torch.tensor([[0, 1, 2, 9]])
    a = torch.tensor([[.0, .0, .4, .6]])
    pad = ids == 0
    expected = fixed(ids, a, pad, prior_table=prior)
    trainable_prior = models[3].backbone.input_stem
    torch.testing.assert_close(trainable_prior(ids, a, pad), expected, atol=0, rtol=0)
    assert trainable_prior.genus_embedding.weight.data_ptr() != models[3].prior_table.data_ptr()
    trainable_prior(ids, a, pad).square().mean().backward()
    assert trainable_prior.genus_embedding.weight.grad[2].norm() > 0
    assert models[3].prior_table.grad is None
    initialized = residual(ids, a, pad, prior_table=prior)
    torch.testing.assert_close(expected, initialized, atol=0, rtol=0)
    initialized.square().mean().backward()
    assert residual.residual_codes.weight.grad[2:].abs().max() > 0
    torch.testing.assert_close(residual.residual_codes.weight.grad[:2], torch.zeros(2, 32))
    with torch.no_grad():
        residual.residual_codes.weight[2:8].fill_(.25)
    explicit = torch.nn.functional.linear(residual.residual_codes.weight[2:], residual.residual_projection)
    torch.testing.assert_close(residual.prior_residual_mean_square(), explicit.square().mean())
    residual.zero_grad(set_to_none=True)
    residual.prior_residual_mean_square().backward()
    assert residual.residual_projection.grad.norm() > 0
    torch.testing.assert_close(residual.residual_codes.weight.grad[:2], torch.zeros(2, 32))
    print("Matched initialization, fixed Query prior, trainable prior copy, zero initial residual and exact FP32 anchor passed", flush=True)


def probe(config: RunConfig, steps: int) -> None:
    probe_started = perf_counter()
    t = config.training
    record = validate_preparation(
        config.data.preparation_manifest, config.data.corpus, config.data.train_rows,
        config.data.val_rows, config.data.negative_pool,
    )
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
        shared_initial_sha = fingerprint_initial_model(model, shared_only=True)
        starts_at_prior = config.model.initialize_learned_with_prior
        if starts_at_prior:
            encoder_table = model.backbone.input_stem.genus_embedding.weight
            if not torch.equal(encoder_table, model.prior_table) or encoder_table.data_ptr() == model.prior_table.data_ptr():
                raise RuntimeError("trainable genus table must start at an independent copy of the prior")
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
            optimization_loss = add_prior_anchor(model, t, loss)
            if not torch.isfinite(optimization_loss) or not all(torch.isfinite(result.loss) for result in output.values()):
                raise RuntimeError("nonfinite probe loss")
            optimization_loss.backward()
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
            shared_initial_model_sha256=shared_initial_sha,
            encoder_starts_at_prior=starts_at_prior,
            train_batch_sha256=digest.hexdigest(), validation_batch_sha256=val_digest.hexdigest(),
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
    parser.add_argument("--identity", choices=IDENTITIES, default="fixed")
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--probe-steps", type=int, default=160)
    parser.add_argument("--stop-at", type=float)
    parser.add_argument("--epoch-estimate", type=float, default=0)
    parser.add_argument("--validation-reserve", type=float, default=0)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    check_input_transforms()
    if args.phase == "check":
        check_identity()
        return
    if args.root is None or args.method is None:
        parser.error("probe and train require an experiment root and method")
    if not 1 <= args.epochs <= 10:
        parser.error("experiment epoch count must be between one and ten")
    config = build_config(args.root, args.method, args.identity, args.seed, args.phase, args.epochs)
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
