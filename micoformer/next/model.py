"""MiCoFormerNEXT. 两个视图共用同一个 Encoder，输入原始的相对丰度。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from micoformer.config import ModelConfig
from micoformer.models.model import LossResult, MiCoFormer


def fixed_log(abundance, excluded):
    """全量 Top-K 目标或可见输入。PAD 和遮盖位置不参与闭合。"""
    visible = abundance.float().masked_fill(excluded, 0.0)
    return torch.log1p(10000 * visible / visible.sum(1, keepdim=True).clamp_min(1e-30))


def row_mean(values, rows, counts):
    totals = values.new_zeros(len(counts)).scatter_add_(0, rows, values)
    return (totals / counts.clamp_min(1)).mean()


class PMA(nn.Module):
    def __init__(self, width=768, heads=16, hidden=2048, *, prior="fixed"):
        super().__init__()
        if prior not in ("base", "fixed", "detect"):
            raise ValueError(f"unknown PMA prior: {prior}")
        self.prior = prior
        self.seed = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.seed, std=0.02)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden),
                                 nn.GELU(), nn.Linear(hidden, width))

    def attention_mask(self, excluded, abundance):
        """在可见组成上计算各头共用的 log 权重，无新增可训练参数。"""
        if self.prior == "base":
            return excluded
        if abundance is None or abundance.shape != excluded.shape:
            raise ValueError("the PMA prior requires an aligned raw abundance tensor")
        visible = abundance.float().masked_fill(excluded, 0.0)
        p = visible / visible.sum(1, keepdim=True).clamp_min(1e-30)
        if self.prior == "fixed":
            weight = torch.log1p(10000 * p)
        else:
            weight = -torch.expm1(3000 * torch.log1p(-p))
        return weight.masked_fill(excluded, 1.0).log().masked_fill(excluded, -torch.inf)

    def forward(self, tokens, excluded, abundance=None):
        mask = self.attention_mask(excluded, abundance)
        seed = self.seed.expand(len(tokens), -1, -1)
        a = self.attention(seed, tokens, tokens, key_padding_mask=mask,
                           need_weights=False)[0][:, 0]
        return a + self.ffn(a)


class MiCoFormerNEXT(MiCoFormer):
    """固定先验。使用 next.data 的原始丰度，历史数据加载器默认的 rCLR 不兼容。"""

    def __init__(self, prior_table, config=None, *, unifrac_lengths=None, pma_prior="fixed"):
        config = config or ModelConfig()
        if config.identity_type != "fixed" or config.lora_rank:
            raise ValueError("NEXT pretraining requires fixed priors and a full encoder")
        super().__init__(prior_table, config, unifrac_lengths=unifrac_lengths)
        self.pma = PMA(config.d_model, config.encoder_heads, config.encoder_ffn_dim,
                       prior=pma_prior)

    def _tokens(self, ids, raw, excluded, masked=None):
        hidden = excluded if masked is None else excluded | masked
        return self.backbone._encode(
            ids, fixed_log(raw, hidden), excluded, abundance_mask=masked,
            prior_table=self.prior_table,
        )

    def unmasked_representations(self, genus_ids, abundance, padding_mask):
        tokens = self._tokens(genus_ids, abundance, padding_mask)
        return tokens, self.pma(tokens, padding_mask, abundance)

    def forward(self, genus_ids, abundance, padding_mask, query_mask, mlm_mask,
                negative_genus_ids, edge_mass=None, *, view="both"):
        if view not in ("both", "mlm", "query"):
            raise ValueError(view)
        target = fixed_log(abundance, padding_mask)
        result = {}
        if view != "query":
            # Resolve variable-length indices before queuing the encoder on GPU 0.
            # 提前取出行列索引，避免另一张卡的前向提交等待 MLM 编码结束。
            mlm_idx = torch.where(mlm_mask)
            tokens = self._tokens(genus_ids, abundance, padding_mask, mlm_mask)
            pred = self.mlm_head(tokens[mlm_idx]).float()
            labels = target[mlm_idx]
            loss = F.smooth_l1_loss(pred, labels)
            result["mlm"] = LossResult(loss, labels.numel(), {})
        if view != "mlm":
            query_idx = torch.where(query_mask)
            rows = query_idx[0]
            excluded = padding_mask | query_mask
            tokens = self._tokens(genus_ids, abundance, excluded)
            sample = self.pma(tokens, excluded, abundance)
            counts = query_mask.sum(1)
            pos = self.prior_table[genus_ids[query_idx]]
            neg = self.prior_table[negative_genus_ids[query_idx]]
            yes, pred = self.query_head(sample[rows], pos)
            no, _ = self.query_head(sample[rows], neg)
            err = F.smooth_l1_loss(pred.float(), target[query_idx], reduction="none")
            bce = (F.softplus(-yes.float()) + F.softplus(no.float())) * 0.5
            for key, values, mult in (("continuous", err, 1), ("presence", bce, 2)):
                result[key] = LossResult(row_mean(values, rows, counts), len(counts), {
                    "target_mean": values.detach().mean(),
                    "target_count": values.new_tensor(mult * rows.numel()),
                })
            result.update(self.sample_objectives(sample, edge_mass))
        return result
