"""Length-bucketed sampling for distributed training.
用于分布式训练的长度分桶采样。
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, DistributedSampler


class LengthBucketSampler(DistributedSampler[int]):
    """Group similar lengths after epoch-wise rank sharding.
    逐轮随机分配各卡样本后，再将相近长度组批。
    """

    def __init__(
        self,
        dataset: Dataset[Any],
        lengths: np.ndarray,
        *,
        batch_size: int,
        num_replicas: int,
        rank: int,
        seed: int,
        gold: np.ndarray | None = None,
        project: np.ndarray | None = None,
        homogeneous_share: float = 0.0,
    ) -> None:
        # Keep the standard coverage and minimal padding across ranks.
        # 沿用标准分布式采样的样本覆盖及最少重复补齐规则。
        super().__init__(
            dataset, num_replicas=num_replicas, rank=rank,
            shuffle=True, seed=seed, drop_last=False,
        )
        self.lengths = lengths
        self.batch_size = batch_size
        if not 0 <= homogeneous_share <= 1 or (homogeneous_share and gold is None):
            raise ValueError("GOLD mixing requires aligned labels and a valid homogeneous share")
        if gold is not None and (num_replicas != 1 or len(gold) != len(dataset) or project is None or len(project) != len(dataset)):
            raise ValueError("GOLD batch auditing requires aligned annotations and single-card training")
        self.gold = gold
        self.project = project
        self.homogeneous_share = homogeneous_share
        self.batch_statistics = None

    def __iter__(self) -> Iterator[int]:
        # The parent shuffles each epoch; stable sorting keeps ties randomized.
        # 父类逐轮打乱样本，稳定排序让同长度样本仍保持随机顺序。
        indices = np.fromiter(super().__iter__(), dtype=np.int64, count=self.num_samples)
        grouped = []
        if self.homogeneous_share:
            available = np.ones(len(indices), dtype=bool)
            labels = self.gold[indices]
            for label in np.unique(labels[labels >= 0]):
                members = np.flatnonzero(labels == label)
                n = int(len(members) * self.homogeneous_share) // self.batch_size * self.batch_size
                if n:
                    take = members[:n]
                    selection = indices[take]
                    grouped.append(selection[np.argsort(self.lengths[selection], kind="stable")])
                    available[take] = False
            remaining = indices[available]
            if not grouped:
                raise ValueError("the annotated cohort cannot form any homogeneous GOLD batch")
        else:
            remaining = indices
        remaining = remaining[np.argsort(self.lengths[remaining], kind="stable")]
        mixed_boundary = len(remaining) // self.batch_size * self.batch_size
        mixed = remaining[:mixed_boundary]
        batches = np.concatenate([*grouped, mixed]).reshape(-1, self.batch_size)
        complete = len(batches)
        tail = remaining[mixed_boundary:]
        if self.gold is not None:
            homogeneous = sum(len(part) for part in grouped) // self.batch_size
            self.batch_statistics = self._describe(batches, homogeneous)
        # Use the same batch permutation on all ranks to align length ranges.
        # 各卡共用批次排列，让同一步的长度区间尽量接近。
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(complete, generator=generator).numpy()
        # Keep the partial batch last so DataLoader never mixes bucket boundaries.
        # 不足一批的样本留在最后，避免 DataLoader 重新混合分桶边界。
        return iter(np.concatenate((batches[order].reshape(-1), tail)).tolist())

    def _describe(self, batches: np.ndarray, homogeneous: int) -> dict[str, float | int]:
        labels = self.gold[batches]
        known = labels >= 0
        counts = known.sum(axis=1)
        same_pairs = 0
        # Count each unordered known pair once; exclude unknown labels.
        comparable_pairs = int((counts * (counts - 1) // 2).sum())
        for part, valid in zip(np.array_split(labels, 16), np.array_split(known, 16)):
            full = (part[:, :, None] == part[:, None, :]) & valid[:, :, None] & valid[:, None, :]
            same_pairs += int((full.sum() - valid.sum()) // 2)
        smallest = np.where(known, labels, np.iinfo(np.int32).max).min(axis=1)
        largest = labels.max(axis=1)
        diverse = (counts >= 2) & (smallest != largest)
        source = self.project[batches]
        source_known = source >= 0
        source_min = np.where(source_known, source, np.iinfo(np.int32).max).min(axis=1)
        source_max = source.max(axis=1)
        return dict(full_batches=len(batches), designated_homogeneous_batches=homogeneous,
                    known_pairs=comparable_pairs, same_gold_pairs=same_pairs,
                    mixed_batches_with_distinct_gold=int(diverse[homogeneous:].sum()),
                    mixed_batches=len(batches) - homogeneous, unknown_rows_in_full_batches=int((~known).sum()),
                    cross_project_batches=int(((source_known.sum(axis=1) >= 2) & (source_min != source_max)).sum()))
