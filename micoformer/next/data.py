"""NEXT 从原始 CSR 读取。完整支持集用于负采样排除和 UniFrac。"""
from types import SimpleNamespace

import numpy as np

from micoformer.data.collate import PretrainingCollator
from micoformer.data.datasets import CorpusDataset


def sample_from_row(row, row_id):
    columns = row.indices.astype(np.int64, copy=False)
    values = row.data.astype(np.float64, copy=False)
    if len(values) < 2 or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"invalid composition at {row_id}")
    order = np.lexsort((columns, -values))[:512]
    return {
        "row_id": np.int64(row_id),
        "genus_ids": columns[order] + 2,
        "abundance": values[order].astype(np.float32),
        "full_indices": columns,
        "full_relative": values / values.sum(),
        "richness": np.int64(len(columns)),
    }


class NextDataset(CorpusDataset):
    def __init__(self, corpus, corpus_rows, *, resident=False):
        super().__init__(corpus, corpus_rows, max_seq_len=512,
                         include_full_abundance=True, resident=resident)

    def __getitem__(self, index):
        i = int(self.corpus_rows[index])
        return sample_from_row(self._data()[i:i+1, :], i)


def collator(observed, incidence, *, epoch=0, validation=False, seed=42):
    return PretrainingCollator(
        observed_genus_ids=observed,
        seed=seed, stream=2 if validation else 1,
        shared_epoch=SimpleNamespace(value=0 if validation else epoch),
        mlm_mask_probability=0.20, query_mask_probability=0.10,
        unifrac_incidence=incidence,
    )
