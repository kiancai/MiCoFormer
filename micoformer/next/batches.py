"""按原始行号构建可重放的 GOLD 训练批次，无放回，尾批保留。"""
import numpy as np


def plan(rows, lengths, gold, *, seed=42, epoch=0, validation=False, size=160):
    rows = np.asarray(rows)
    lengths, gold = np.asarray(lengths), np.asarray(gold)
    if rows.ndim != 1 or lengths.shape != rows.shape or gold.shape != rows.shape:
        raise ValueError("unaligned metadata")
    if not len(rows) or size < 2 or len(np.unique(rows)) != len(rows):
        raise ValueError("empty split, invalid batch size or duplicated corpus row")
    rng = np.random.default_rng([seed, 0 if validation else epoch, int(validation)])
    perm = rng.permutation(len(rows))
    known = perm[gold[perm] >= 0]
    known = known[np.argsort(gold[known], kind="stable")]
    taken = np.zeros(len(rows), dtype=bool)
    batches, labels = [], []
    for group in np.split(known, np.flatnonzero(np.diff(gold[known])) + 1):
        chosen = group[:size * (len(group) // (2 * size))]
        if not len(chosen):
            continue
        taken[chosen] = True
        selected = chosen[np.argsort(lengths[chosen], kind="stable")]
        batches.extend(selected.reshape(-1, size))
        labels.extend([gold[chosen[0]]] * (len(chosen) // size))
    pool = rng.permutation(np.flatnonzero(~taken))
    pool = pool[np.argsort(lengths[pool], kind="stable")]
    full = len(pool) // size
    batches.extend(pool[:full * size].reshape(-1, size))
    labels.extend([-1] * full)
    order = rng.permutation(len(batches))
    packed = np.empty((len(order) + int(len(pool) % size > 0), size), dtype=np.int64)
    if len(order):
        packed[:len(order)] = rows[np.asarray(batches)[order]]
    kinds = np.asarray(labels, dtype=np.int32)[order]
    if len(pool) % size:
        tail = pool[full * size:]
        packed[-1] = -1
        packed[-1, :len(tail)] = rows[tail]
        kinds = np.append(kinds, np.int32(-1))
    return packed, kinds
