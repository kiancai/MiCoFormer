"""独立制作 MiCoFormer-NEXT-Genus-192 输入。直接运行本文件不依赖 torch。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .b10r35 import Planner
else:
    from b10r35 import Planner


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"asset hash mismatch: {path}")
    return path


def prepare(selection, base, output):
    selection = selection.resolve()
    selected = checked(selection / "SELECTION.json",
                       "9666b507fd968b53e94f90d5760cca3cc1c05ac6321146c1e98535d069028f2e")
    candidate = checked(selection / "CANDIDATE.json",
                        "9419e4a04fcd35da23d93976eee244f6bf641b701dce444c24559cf5f61c7578")
    spec = json.loads(selected.read_text())
    reference = json.loads(candidate.read_text())["schedules"]

    def source(name):
        return checked(selection / name, spec["sha256"][name])

    output.mkdir(parents=True, exist_ok=False)
    with np.load(source(spec["train_only_metadata"])) as data:
        cohort = dict(data)
    train, valid, test = [np.load(source(spec["partitions"][key]["rows_file"]))
                          for key in ("train", "valid", "test")]
    observed = np.load(source(spec["train_only_negative_fallback"]))
    plans = {}
    for key, ids in [("valid", valid), ("test", test)]:
        with np.load(source(spec["partitions"][key]["plan"])) as plan:
            packed = plan["rows"]
        if not np.array_equal(np.sort(packed[packed >= 0]), ids):
            raise ValueError(f"bad {key} plan")
        plans[key] = packed
    if not np.array_equal(cohort["t"], train) or len(observed) != 7230:
        raise ValueError("wrong cohort or negative fallback")
    corpus = checked(base / "representatives.h5",
                     "03cbefc747c47dc8be52bf989dcb250ff69c7cf7fddc9e6bcbc598bd6fade10e")
    # xa2 复用只读 CSR。跨机器传输时复制实际内容并重新校验。
    (output / corpus.name).symlink_to(corpus.resolve())
    meta = checked(base / "meta.npz",
                   "6603d7ce11838d4bb8d3d0ffaa0a09794a7ae366d63de30fa1f71d65a2b3104d")
    with np.load(meta) as old:
        rows = old["rows"]
        if (not np.array_equal(np.sort(np.concatenate((train, valid, test))), rows)
                or not np.array_equal(plans["valid"], old["valid"])
                or not (np.diff(rows) > 0).all()):
            raise ValueError("unexpected V4.5.1 split")
        # 只继承固定先验、树和语料行号，旧训练索引、校准及旧后备词表均不导出。
        np.savez(output / "meta.npz", train=train, observed=observed, **plans,
                 **{name: old[name] for name in ("rows", "prior", "tx", "ti", "tp", "branch")})
    planner = Planner(cohort)
    rows = np.lib.format.open_memmap(output / "plans.npy", mode="w+", dtype="<i4",
                                    shape=(220, 8195, 192))
    kinds = np.empty((220, 8195), dtype="S8")
    for epoch in range(220):
        matrix, labels = planner.build(epoch)
        digest = hashlib.sha256(matrix).hexdigest()
        if epoch < len(reference):
            snap = reference[epoch]
            with np.load(checked(selection / snap["plan"], snap["sha256"])) as golden:
                if (snap["epoch"] != epoch or digest != snap["rows_digest"]
                        or not np.array_equal(matrix, golden["rows"])
                        or not np.array_equal(labels, golden["kind"])):
                    raise ValueError(f"B10R35 reference mismatch at epoch {epoch}: {digest}")
        rows[epoch], kinds[epoch] = matrix, labels
        print(epoch, digest, {str(k): int((labels == k).sum()) for k in np.unique(labels)}, flush=True)
    rows.flush()
    del rows
    np.save(output / "kinds.npy", kinds)
    assets = {k: sha256(output / k)
              for k in ("meta.npz", "representatives.h5", "plans.npy", "kinds.npy")}
    with (output / "assets.json").open("x") as f:
        json.dump(assets, f, indent=2)
    print("B10R35_OK", assets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.selection, args.base, args.output)
