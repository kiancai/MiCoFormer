"""MiCoFormer-NEXT-Genus-192 双视图训练、固定验证与样本导出。"""
from functools import partial
import hashlib
import math
from pathlib import Path
import random
import tempfile

import h5py
import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch.utils.data import DataLoader

from micoformer.data.collate import batch_to_device
from . import training
from .inputs192 import (
    BATCH_SIZE, COUNTS, DECAY_EPOCHS, EVAL_SIZE, EXPECTED, Inputs, MAIN_EPOCHS,
    MODEL, STEPS, STREAMS, fingerprint, read_calibration, sha256,
)
from .data import NextDataset, collator
from .model import MiCoFormerNEXT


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


def build_model(meta, prior="fixed"):
    table = torch.zeros((8116, 768))
    table[2:] = torch.from_numpy(meta["prior"])
    return MiCoFormerNEXT(table, pma_prior=prior,
                          unifrac_lengths=torch.from_numpy(meta["branch"]))


def _init_shared_worker(worker_id):
    # Python 3.11 的 AF_UNIX 地址长度有限。只在 worker 内缩短同一临时目录的写法。
    tmp = Path(tempfile.gettempdir())
    if tmp.is_relative_to(Path.cwd()):
        tempfile.tempdir = str(tmp.relative_to(Path.cwd()))


def _collate_shared(build, samples):
    batch = build(samples)
    # 仅树枝质量矩阵通过 PyTorch 的 CPU 共享内存队列传递。
    batch["edge_mass"] = torch.from_numpy(batch["edge_mass"])
    return batch


class BatchSource:
    """训练、校准只读 train。评估使用独立固定随机流。"""

    def __init__(self, inputs):
        self.inputs = inputs
        m = inputs.meta
        corpus = inputs.folder / "representatives.h5"
        with h5py.File(corpus, "r") as f:
            n, width = f["X"].attrs["shape"]
        if width != 8114 or m["rows"][-1] >= n or m["rows"][0] < 0:
            raise ValueError("invalid CSR layout")
        self.dataset = NextDataset(corpus, np.arange(n), resident=True)
        self.tree = csr_matrix((m["tx"], m["ti"], m["tp"]), shape=(width, len(m["branch"])))
        self.observed = m["observed"]

    def training(self, step, count=None):
        epoch, groups = self.inputs.train(step, count)
        return self._load(groups, "train", epoch)

    def evaluation(self, split):
        if split not in ("valid", "test"):
            raise ValueError("invalid evaluation split")
        return self._load(self.inputs.meta[split], split, 0)

    def _load(self, groups, split, epoch):
        groups = [row[row >= 0] for row in groups]
        build = collator(self.observed, self.tree, stream=STREAMS[split], epoch=epoch)
        shared = split == "train"
        # 恢复时重建迭代器不消耗全局 dropout RNG。共享传递故障时限制取批等待。
        loader = DataLoader(
            self.dataset, batch_sampler=groups, num_workers=2, multiprocessing_context="fork",
            collate_fn=partial(_collate_shared, build) if shared else build,
            worker_init_fn=_init_shared_worker if shared else None,
            timeout=30 if shared else 0, generator=torch.Generator().manual_seed(42),
        )
        for rows, batch in zip(groups, loader, strict=True):
            if shared:
                batch["edge_mass"] = batch["edge_mass"].numpy()
            if (not np.array_equal(rows, batch["row_ids"])
                    or int(batch["corruption_epoch"]) != epoch):
                raise RuntimeError("batch or mask clock mismatch")
            yield batch


class Runtime:
    """主干与显式降温分支共享绝对数据时钟，模型从同一套参数复制两个视图。"""

    def __init__(self, folder, revision):
        preflight()
        inputs = Inputs(folder)
        self.weights, digest = read_calibration(inputs.folder / "calibration.json", revision, inputs)
        self.contract = dict(version="V4.5.1", model=MODEL, source=revision, seed=42,
                             assets=EXPECTED, calibration=digest, strategy="B10R35",
                             pma_prior="fixed", batch_size=BATCH_SIZE, eval_size=EVAL_SIZE,
                             steps_per_epoch=STEPS, streams=STREAMS, main_epochs=MAIN_EPOCHS,
                             decay_epochs=DECAY_EPOCHS, mlm=0.20, query=0.10, top_k=512)
        self.steps = STEPS
        self.source = BatchSource(inputs)
        seed_all()
        self.model = build_model(inputs.meta).cuda()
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

    def batches(self, *, count=None):
        return self.source.training(self.step, count)

    def update(self, batch):
        out = training.update(self.model, self.opt, batch_to_device(batch, torch.device("cuda:0")),
                              self.weights, step=self.step, steps_per_epoch=self.steps,
                              parallel=True, branch_start=self.branch)
        self.step += 1
        return out

    def validate(self):
        return self.evaluate("valid")

    @torch.no_grad()
    def evaluate(self, split):
        self.model.eval()
        counts = dict.fromkeys(self.weights, 0)
        sums = dict.fromkeys(self.weights, 0.)
        digest = hashlib.sha256()
        kl = 0.
        for batch in self.source.evaluation(split):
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
        if not all(map(math.isfinite, means.values())) or counts["continuous"] != COUNTS[split]:
            raise RuntimeError(f"invalid {split} results")
        return dict(split=split, metrics=means, counts=counts, batch_sha=digest.hexdigest())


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
