"""MiCoFormer-NEXT-Genus-192 固定输入和绝对步索引。无 PyTorch 依赖。"""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

MODEL = "MiCoFormer-NEXT-Genus-192"
STEPS = 8195
MAIN_EPOCHS = 200
DECAY_EPOCHS = 20
BATCH_SIZE = 192
EVAL_SIZE = 160
COUNTS = {"train": 1573349, "valid": 32810, "test": 32779}
STREAMS = {"train": 1, "valid": 2, "test": 3}
PROBES = 12
# xa2 在冻结的划分上生成，包含主干及末轮手动分支所需的全部索引。
EXPECTED = {
    "meta.npz": "a1ab1bae001ef9f9b2bc82aafd80bd5a2a2c6648ce27e03d1668bc866caa5cf9",
    "representatives.h5": "03cbefc747c47dc8be52bf989dcb250ff69c7cf7fddc9e6bcbc598bd6fade10e",
    "plans.npy": "0a34ad63da063f9eaac6af0c3016ad9f456bc3c07c0167c0b85907ef27bfdf78",
    "kinds.npy": "ee38a1f433078adead415cc131e555ce97f93a6cb9a5645fc7d4f3f2156ceaef"
}


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fingerprint(batch):
    h = hashlib.sha256()
    for key in sorted(batch):
        h.update(key.encode())
        h.update(np.ascontiguousarray(batch[key]).tobytes())
    return h.hexdigest()


def validate_partition(train, valid, test, rows):
    if train.ndim != 1 or not (np.diff(train) > 0).all() or not (np.diff(rows) > 0).all():
        raise ValueError("unordered or duplicated V4.5.1 rows")
    splits = [train]
    for ids in (valid, test):
        if ids.ndim != 2 or ids.shape[1] != EVAL_SIZE:
            raise ValueError("invalid evaluation shape")
        data = ids[ids >= 0]
        flat = ids.ravel()
        if not np.array_equal(data, flat[:len(data)]) or not (flat[len(data):] == -1).all():
            raise ValueError("invalid evaluation padding")
        splits.append(data)
    if tuple(map(len, splits)) != tuple(COUNTS.values()) or not np.array_equal(
            np.sort(np.concatenate(splits)), rows):
        raise ValueError("overlapping, missing or unexpected split")


def batch_window(plans, step, count=None):
    """绝对步跨过轮界后从下一轮开始。调用方单次最多读取一轮的剩余批次。"""
    epoch, offset = divmod(step, STEPS)
    if not 0 <= epoch < len(plans):
        raise ValueError("step outside B10R35 plans")
    size = STEPS - offset if count is None else count
    if not 0 < size <= STEPS - offset:
        raise ValueError("invalid epoch window")
    return epoch, plans[epoch, offset:offset+size]


def calibration_binding(revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("full source SHA required")
    return dict(model=MODEL, source=revision, assets=EXPECTED, seed=42,
                strategy="B10R35", train_steps=STEPS, batch_size=BATCH_SIZE,
                epoch=0, first_batches=PROBES, stream=STREAMS["train"])


def probe_identity(inputs, index):
    rows = inputs.plans[0, index]
    return dict(index=index, kind=inputs.kinds[0, index].decode(),
                rows_sha256=hashlib.sha256(rows).hexdigest())


def read_calibration(path, revision, inputs):
    from .calibration import calibrate

    raw = path.read_bytes()
    report = json.loads(raw)
    if report.get("binding") != calibration_binding(revision):
        raise ValueError("missing or incompatible 192 calibration")
    weights = report["weights"]
    if set(weights) != {"mlm", "continuous", "presence", "unifrac"} or not all(
            math.isfinite(v) and v > 0 for v in weights.values()):
        raise ValueError("invalid objective weights")
    if len(report["batches"]) != PROBES:
        raise ValueError("incomplete gradient calibration")
    for i, item in enumerate(report["batches"]):
        if (not re.fullmatch("[0-9a-f]{64}", item.get("sha256", ""))
                or any(item.get(k) != v for k, v in probe_identity(inputs, i).items())):
            raise ValueError("wrong calibration batches")
    grams = [np.asarray(report[key], dtype=float) for key in ("encoder_gram", "pma_gram")]
    if any(g.shape != (PROBES, 4, 4) or not np.isfinite(g).all() for g in grams):
        raise ValueError("invalid calibration statistics")
    derived, _ = calibrate(list(zip(*grams)))
    if not all(math.isclose(weights[k], v, rel_tol=1e-8) for k, v in derived.items()):
        raise ValueError("weights do not match measured gradients")
    return weights, hashlib.sha256(raw).hexdigest()


class Inputs:
    def __init__(self, folder):
        self.folder = Path(folder)
        if json.loads((self.folder / "assets.json").read_text()) != EXPECTED:
            raise ValueError("expected frozen B10R35 assets")
        for name, digest in EXPECTED.items():
            if sha256(self.folder / name) != digest:
                raise ValueError(f"input mismatch: {name}")
        with np.load(self.folder / "meta.npz") as m:
            self.meta = dict(m)
        validate_partition(*(self.meta[key] for key in ("train", "valid", "test", "rows")))
        self.plans = np.load(self.folder / "plans.npy", mmap_mode="r")
        self.kinds = np.load(self.folder / "kinds.npy", mmap_mode="r")
        if (self.plans.shape != (MAIN_EPOCHS + DECAY_EPOCHS, STEPS, BATCH_SIZE)
                or self.plans.dtype != np.dtype("<i4") or self.kinds.shape != self.plans.shape[:2]
                or self.meta["observed"].shape != (7230,)):
            raise ValueError("wrong 192 schedule or training vocabulary")

    def train(self, step, count=None):
        return batch_window(self.plans, step, count)
