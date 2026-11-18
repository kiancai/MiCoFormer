"""Bounded engineering check on real V4.3 rows. Run via torchrun."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from micoformer.data.collate import PretrainingCollator, batch_to_device
from micoformer.data.datasets import CorpusDataset
from micoformer.data.genus import load_genus_data
from micoformer.models import MiCoFormer
from micoformer.utils.io import atomic_json
from micoformer.workflows.checkpoints import _load_resume, _save_training_checkpoint, load_model
from micoformer.workflows.distributed import _init_distributed, _seed_all
from micoformer.workflows.pretrain import _make_optimizer, _make_scheduler, validate_preparation
from micoformer.workflows.validation import _validate_epoch
from scripts.train import make_config


def state_hash(model: MiCoFormer) -> str:
    digest = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_parity(model, batch, samples, make_collator, device):
    reference = batch_to_device(make_collator(1, mlm_only=False)(samples), device)
    for name in ("genus_ids", "abundance", "padding_mask", "mlm_mask"):
        torch.testing.assert_close(batch[name], reference[name], rtol=0, atol=0)
    parameters = [p for p in model.parameters() if p.requires_grad]
    # Disable dropout for an exact comparison of the same input and parameter state.
    model.eval()
    model.mlm_only = False
    expected = model(**reference)["mlm"]
    expected_grads = torch.autograd.grad(expected.loss, parameters)
    model.mlm_only = True
    actual = model(**batch)["mlm"]
    actual_grads = torch.autograd.grad(actual.loss, parameters)
    if actual.count != expected.count:
        raise RuntimeError("effective MLM target count changed")
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual_grads, expected_grads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "prepared", "output-root"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--initial-sha256", required=True)
    args = parser.parse_args()
    config = make_config(args.corpus, args.prepared, args.output_root, mlm_only=True)
    rank, world, _, device = _init_distributed()
    try:
        if rank == 0:
            config.output_root.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        data = config.data
        preparation = validate_preparation(data.preparation_manifest, data.corpus, data.train_rows, data.val_rows)
        preparation["engineering_smoke"] = {"train_batch": "real max-length rows", "validation": "bounded"}
        genus = load_genus_data(data.corpus)
        _seed_all(config.training.seed)
        model = MiCoFormer(genus.prior_table, config.model, mlm_only=True)
        model.vocabulary = genus.vocabulary
        initial_hash = state_hash(model)
        if initial_hash != args.initial_sha256:
            raise RuntimeError(f"V4.3 initial model hash mismatch: {initial_hash}")
        model.to(device)

        def make_collator(stream, mlm_only=True):
            return PretrainingCollator(
                observed_genus_ids=genus.observed_genus_ids, seed=config.training.seed,
                stream=stream, shared_epoch=SimpleNamespace(value=0),
                mlm_mask_probability=config.training.mlm_mask_probability,
                query_mask_probability=config.training.query_mask_probability,
                mlm_only=mlm_only,
            )

        per_rank = config.training.batch_size_per_rank
        train = CorpusDataset(data.corpus, np.load(data.train_rows), max_seq_len=config.model.max_seq_len)
        longest = np.flatnonzero(train.sequence_lengths() == config.model.max_seq_len)
        if len(longest) < world * per_rank:
            raise RuntimeError("not enough real max-length rows for the requested smoke")
        samples = [train[int(i)] for i in longest[rank * per_rank:(rank + 1) * per_rank]]
        collator = make_collator(1)
        check_parity(model, batch_to_device(collator(samples[:2]), device), samples[:2], make_collator, device)
        batch = batch_to_device(collator(samples), device)
        train.close()

        _seed_all(config.training.seed + 10_000 * rank)
        optimizer = _make_optimizer(model, config.training)
        frozen = {id(p) for p in model.query_head.parameters()}
        if any(p.requires_grad for p in model.query_head.parameters()) or any(
            id(p) in frozen for group in optimizer.param_groups for p in group["params"]
        ):
            raise RuntimeError("Query head participates in training")
        ddp = DDP(model, device_ids=[device.index], broadcast_buffers=False,
                  find_unused_parameters=False, gradient_as_bucket_view=True, static_graph=True)
        steps = config.training.max_epochs * ((len(train) + world * per_rank - 1) // (world * per_rank))
        scheduler = _make_scheduler(
            optimizer, total_steps=steps, warmup_ratio=config.training.warmup_ratio,
            base_lr=config.training.learning_rate, minimum_lr=config.training.minimum_lr,
        )
        lambdas = {"mlm": 1.0}

        def step():
            ddp.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = ddp(**batch)
            if set(outputs) != {"mlm"}:
                raise RuntimeError("unexpected supervision in MLM-only smoke")
            loss = outputs["mlm"].loss
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite MLM loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.training.gradient_clip, error_if_nonfinite=True,
            )
            optimizer.step()
            scheduler.step()
            return float(loss.detach()), float(grad_norm)

        torch.cuda.reset_peak_memory_stats(device)
        first = step()
        val = CorpusDataset(data.corpus, np.load(data.val_rows)[:world * 8], max_seq_len=config.model.max_seq_len)
        sampler = DistributedSampler(val, num_replicas=world, rank=rank, shuffle=False)
        validation = _validate_epoch(
            ddp, DataLoader(val, batch_size=per_rank, sampler=sampler, collate_fn=make_collator(2)),
            lambdas=lambdas, rank=rank, device=device,
        )
        val.close()
        score = validation["loss"]["weighted_total"]
        save_hash = state_hash(model)
        _save_training_checkpoint(
            config=config, ddp=ddp, optimizer=optimizer, scheduler=scheduler, epoch=0, global_step=1,
            best_score=score, meaningful_anchor=score, stale_epochs=0, lambdas=lambdas,
            preparation=preparation, validation=validation, is_absolute_best=False,
            rank=rank, world=world, device=device,
        )
        second = step()
        updated_hash = state_hash(model)
        epoch, global_step, *_ = _load_resume(
            config.output_root / "run/checkpoints/last.pt", config=config,
            preparation=preparation, lambdas=lambdas, ddp=ddp, optimizer=optimizer,
            scheduler=scheduler, rank=rank, world=world, device=device,
        )
        if (epoch, global_step) != (1, 1) or state_hash(model) != save_hash:
            raise RuntimeError("strict checkpoint restoration failed")
        replay = step()
        np.testing.assert_allclose(replay, second, rtol=1e-5, atol=1e-6)
        hashes = [None] * world
        dist.all_gather_object(hashes, state_hash(model))
        if len(set(hashes)) != 1:
            raise RuntimeError("DDP model states diverged")
        if rank == 0:
            inferred = load_model(config.output_root / "run/milestones/epoch_001.pt")
            with torch.inference_mode():
                _, embedding = inferred.unmasked_representations(
                    batch["genus_ids"][:1].cpu(), batch["abundance"][:1].cpu(),
                    batch["padding_mask"][:1].cpu(),
                )
            if state_hash(inferred) != save_hash or embedding.shape != (1, config.model.d_model) or not embedding.isfinite().all():
                raise RuntimeError("checkpoint embedding extraction failed")
            atomic_json(config.output_root / "acceptance.json", {
                "status": "PASS", "engineering_smoke": True, "world": world,
                "batch_per_rank": per_rank, "sequence_length": config.model.max_seq_len,
                "initial_model_sha256": initial_hash, "seed": config.training.seed,
                "first_step_loss_and_grad_norm": first, "resumed_step_loss_and_grad_norm": replay,
                "model_sha256_after_second_step": updated_hash,
                "validation": validation, "rank0_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
            })
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
