"""V4.5.1 GenusNEXT 双视图训练、固定验证与样本导出。"""
import hashlib
import json
import math
from pathlib import Path
import random

import h5py
import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch.utils.data import DataLoader

from micoformer.data.collate import batch_to_device
from . import training
from .batches import plan
from .data import NextDataset, collator
from .model import MiCoFormerNEXT


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(batch):
    h = hashlib.sha256()
    for key in sorted(batch):
        h.update(key.encode())
        h.update(np.ascontiguousarray(batch[key]).tobytes())
    return h.hexdigest()


def preflight():
    if torch.cuda.device_count() != 2:
        raise RuntimeError("select exactly two GPUs")
    torch.backends.mha.set_fastpath_enabled(False)
    for i in range(2):
        with torch.cuda.device(i):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 required")
            x = torch.ones((128, 128), dtype=torch.bfloat16, device="cuda")
            if not (x @ x == 128).all().item():
                raise RuntimeError("CUDA preflight failed")


def seed_all():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def verified_assets(folder):
    expected = json.loads((folder / "assets.json").read_text())
    if set(expected) != {"meta.npz", "representatives.h5", "calibration.json"}:
        raise ValueError("incomplete V4.5.1 inputs")
    for name, digest in expected.items():
        if sha256(folder / name) != digest:
            raise ValueError(f"input mismatch: {name}")
    return expected


def build_model(meta, prior="fixed"):
    table = torch.zeros((8116, 768))
    table[2:] = torch.from_numpy(meta["prior"])
    return MiCoFormerNEXT(table, pma_prior=prior,
                          unifrac_lengths=torch.from_numpy(meta["branch"]))


class Runtime:
    """step 是已完成的更新数。所有分支保留主干的绝对数据时钟。"""

    def __init__(self, folder, revision):
        preflight()
        folder = Path(folder)
        assets = verified_assets(folder)
        self.contract = dict(version="V4.5.1", assets=assets, source=revision, seed=42,
                             pma_prior="fixed", batch_size=160, main_epochs=200,
                             decay_epochs=20, mlm=0.20, query=0.10, top_k=512)
        self.weights = json.loads((folder / "calibration.json").read_text())["weights"]
        if set(self.weights) != {"mlm", "continuous", "presence", "unifrac"} or not all(
                math.isfinite(v) and v > 0 for v in self.weights.values()):
            raise ValueError("invalid objective weights")
        with np.load(folder / "meta.npz") as data:
            m = {key: data[key] for key in data.files}
        self.valid = m["valid"]
        ids = np.sort(m["train"][m["train"] >= 0])
        valid_ids = self.valid[self.valid >= 0]
        if (len(ids) != 1606128 or len(valid_ids) != 32810
                or not np.array_equal(np.sort(np.concatenate((ids, valid_ids))), m["rows"])
                or not np.all(np.diff(m["rows"]) > 0)):
            raise ValueError("unexpected split or duplicated rows")
        ix = np.searchsorted(m["rows"], ids)
        self.metadata = (ids, m["lengths"][ix], m["gold"][ix])
        self.steps = len(m["train"])
        if self.steps != 10039 or not np.array_equal(plan(*self.metadata)[0], m["train"]):
            raise ValueError("different GOLD batch schedule")
        corpus = folder / "representatives.h5"
        with h5py.File(corpus, "r") as f:
            n, width = f["X"].attrs["shape"]
        if width != 8114 or m["rows"][-1] >= n or m["rows"][0] < 0:
            raise ValueError("invalid CSR layout")
        self.dataset = NextDataset(corpus, np.arange(n), resident=True)
        self.tree = csr_matrix((m["tx"], m["ti"], m["tp"]), shape=(width, len(m["branch"])))
        self.observed = m["observed"]
        seed_all()
        self.model = build_model(m).cuda()
        self.opt = training.adamw(self.model)
        self.step = 0
        self.branch = None

    def restore(self, path, *, fork=False):
        state = training.restore(path, self.model, self.opt, self.contract)
        if state["weights"] != self.weights:
            raise ValueError("loss weights changed")
        self.step, self.branch = state["step"], state["branch_start"]
        if fork:
            if self.branch is not None:
                raise ValueError("cannot branch from decay")
            training.learning_rate(self.step, self.steps, branch_start=self.step)
            self.branch = self.step

    def save(self, path):
        training.save(path, self.model, self.opt, contract=self.contract, step=self.step,
                      weights=self.weights, branch_start=self.branch)

    def batches(self, *, validation=False, count=None):
        epoch, offset = divmod(self.step, self.steps)
        if validation:
            groups = self.valid
        else:
            groups = plan(*self.metadata, epoch=epoch)[0][offset:]
        groups = [row[row >= 0] for row in groups[:count]]
        build = collator(self.observed, self.tree, validation=validation, epoch=epoch)
        # 独立生成器防止重建 DataLoader 推进 dropout RNG。
        loader = DataLoader(self.dataset, batch_sampler=groups, collate_fn=build,
                            num_workers=2, multiprocessing_context="fork",
                            generator=torch.Generator().manual_seed(42))
        for rows, batch in zip(groups, loader, strict=True):
            if (not np.array_equal(rows, batch["row_ids"])
                    or int(batch["corruption_epoch"]) != (0 if validation else epoch)):
                raise RuntimeError("batch or mask clock mismatch")
            yield batch

    def update(self, batch):
        out = training.update(self.model, self.opt, batch_to_device(batch, torch.device("cuda:0")),
                              self.weights, step=self.step, steps_per_epoch=self.steps,
                              parallel=True, branch_start=self.branch)
        self.step += 1
        return out

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        counts = dict.fromkeys(self.weights, 0)
        sums = dict.fromkeys(self.weights, 0.)
        digest = hashlib.sha256()
        kl = 0.
        for batch in self.batches(validation=True):
            digest.update(fingerprint(batch).encode())
            gpu = batch_to_device(batch, torch.device("cuda:0"))
            losses = training.objectives(self.model, gpu, parallel=True)
            for key, value in losses.items():
                sums[key] += value.loss.item() * value.count
                counts[key] += value.count
            u = losses["unifrac"]
            kl += u.diagnostics["kl"].item() * u.count
        means = {k: v / counts[k] for k, v in sums.items()}
        means["unifrac_kl"] = kl / counts["unifrac"]
        if not all(map(math.isfinite, means.values())) or counts["continuous"] != 32810:
            raise RuntimeError("invalid validation")
        return dict(metrics=means, counts=counts, batch_sha=digest.hexdigest())


@torch.inference_mode()
def export_batch(model, genus_ids, abundance, padding_mask):
    """使用原始 Top512 丰度。PAD 输出置零，属 ID 与有效位随 token 返回。"""
    model.eval()
    tokens, sample = model.unmasked_representations(genus_ids, abundance, padding_mask)
    return dict(tokens=tokens.masked_fill(padding_mask.unsqueeze(-1), 0),
                sample=sample, genus_ids=genus_ids, padding_mask=padding_mask)


def load_encoder(path, expected_sha256, *, device):
    """只加载本项目可信且已核验的正式 checkpoint，推理无需语料和 UniFrac 树。"""
    if sha256(path) != expected_sha256:
        raise ValueError("wrong checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=False)
    contract = state["contract"]
    if (contract["pma_prior"] != "fixed" or contract["top_k"] != 512
            or contract["version"] != "V4.5.1"):
        raise ValueError("incompatible GenusNEXT checkpoint")
    model = MiCoFormerNEXT(state["model"]["prior_table"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()
