from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from micoformer.config import ModelConfig
from .encoder import EncoderBackbone, masked_token_mean
from .embeddings import FixedPriorTokenStem, LearnedTokenStem
from .heads import AbundanceRegressionHead, ConcatQueryHead
from .lora import add_lora
from .unifrac import neighborhood_loss, weighted_unifrac


class LossResult(NamedTuple):
    """A mean loss, effective target count, and detached diagnostics.
    每项目标的平均损失、有效目标数，以及不参与反传的诊断。
    """
    loss: Tensor
    count: int
    diagnostics: dict[str, Tensor]


class MiCoFormer(nn.Module):
    """Shared encoder with MLM abundance and Query abundance/presence objectives.
    共享编码器，执行 MLM 丰度重建与 Query 丰度、存在性预测。
    """

    def __init__(
        self, prior_table: Tensor, config: ModelConfig, *,
        unifrac_lengths: Tensor | None = None,
        teacher_temperature: float = 0.03,
        student_temperature: float = 0.05,
    ) -> None:
        super().__init__()
        self.config = config
        if config.prior_residual_rank and config.identity_type != "fixed":
            raise ValueError("prior residuals require the fixed-prior encoder")
        if config.initialize_learned_with_prior and config.identity_type != "learned":
            raise ValueError("learned initialization requires a trainable genus table")
        # Tree lengths are training-only targets, not parameters or inference assets.
        # 树枝长度仅用于训练监督，不是参数，也不是推理所需资产。
        self.register_buffer(
            "unifrac_lengths",
            unifrac_lengths.detach().float().clone() if unifrac_lengths is not None else None,
            persistent=False,
        )
        self.teacher_temperature = teacher_temperature
        self.student_temperature = student_temperature

        # Share one non-trainable prior table [vocab_size, D], saved with the model.
        # 共用一份不可训练的先验表 [vocab_size, D]，随模型保存与迁移设备。
        self.register_buffer(
            "prior_table",
            prior_table.detach().float().clone(),
            persistent=True,
        )

        if config.identity_type == "fixed":
            input_stem = FixedPriorTokenStem(config)
        else:
            initial_table = self.prior_table if config.initialize_learned_with_prior else None
            input_stem = LearnedTokenStem(config, initial_table=initial_table)
        self.backbone = EncoderBackbone(config, input_stem)
        self.mlm_head = AbundanceRegressionHead(
            config.d_model, config.mlm_head_hidden_dim
        )
        self.query_head = ConcatQueryHead(config.d_model)
        if config.lora_rank > 0:
            add_lora(self, config)

    def forward(
        self,
        genus_ids: Tensor,
        abundance: Tensor,
        padding_mask: Tensor,
        query_mask: Tensor,
        mlm_mask: Tensor,
        negative_genus_ids: Tensor,
        edge_mass: Tensor | None = None,
    ) -> dict[str, LossResult]:
        """Compute MiCoFormer losses, including Query-view UniFrac when enabled.
        计算 MiCoFormer 损失；开启时包含 Query 视图的 UniFrac 监督。
        """

        # Encode the MLM and Query views separately with shared parameters.
        # MLM 与 Query 采用不同遮盖视图，分别编码并共用参数。
        mlm_loss, mlm_count = self._mlm_loss(genus_ids, abundance, padding_mask, mlm_mask)

        (
            continuous_loss, presence_loss, continuous_count, presence_count, sample_h,
        ) = self._query_losses(
            genus_ids, abundance, padding_mask, query_mask, negative_genus_ids
        )

        objectives = {
            "mlm": LossResult(mlm_loss, mlm_count, {}),
            "continuous": LossResult(continuous_loss, continuous_count, {}),
            "presence": LossResult(presence_loss, presence_count, {}),
        }
        objectives.update(self.sample_objectives(sample_h, edge_mass))
        return objectives

    def sample_objectives(
        self, sample_h: Tensor, edge_mass: Tensor | None,
    ) -> dict[str, LossResult]:
        """Compute sample targets for Query or unmasked representations.
        样本目标共用同一入口，训练与无遮盖诊断分别传入各自的表征。
        """
        if self.unifrac_lengths is None:
            return {}
        count = len(sample_h)
        if count >= 2:
            distances = weighted_unifrac(edge_mass, self.unifrac_lengths)
            loss, entropy, kl = neighborhood_loss(
                sample_h, distances,
                teacher_temperature=self.teacher_temperature,
                student_temperature=self.student_temperature,
            )
        else:
            # A singleton has no neighbors and contributes no effective targets.
            # 单样本没有邻域：保留零损失计算图，但不计入有效目标数。
            loss = sample_h.sum() * 0.0
            entropy = kl = loss.detach()
            count = 0
        return {"unifrac": LossResult(loss, count, {"teacher_entropy": entropy, "kl": kl})}

    def unmasked_representations(
        self,
        genus_ids: Tensor,
        abundance: Tensor,
        padding_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        # Encode unmasked inputs; return token [B, L, D] and sample [B, D] vectors.
        # 不额外遮盖输入，返回 token 表征 [B, L, D] 与样本表征 [B, D]。
        if self.config.abundance_input != "rclr":
            empty_mask = torch.zeros_like(padding_mask)
            abundance, _ = self._prepare_abundance_input(
                abundance, padding_mask, empty_mask, empty_mask, self.config.abundance_input
            )
        token_embeddings = self.backbone._encode(
            genus_ids,
            abundance,
            padding_mask,
            abundance_mask=None,
            prior_table=self.prior_table,
        )
        return token_embeddings, masked_token_mean(token_embeddings, padding_mask)


    @staticmethod
    def _prepare_abundance_input(
        abundance: Tensor,
        padding_mask: Tensor,
        query_mask: Tensor,
        mlm_mask: Tensor,
        method: str = "rclr",
    ) -> tuple[Tensor, Tensor]:
        """Transform visible log ratios, keeping full-view regression targets separate.
        由可见对数比计算输入，回归目标仍取完整视图。
        """
        # Ignore PAD and Query-removed tokens; MLM tokens keep their genus identity.
        # 忽略 PAD 与 Query 移除位置；MLM 位置仍保留菌属身份。
        encoder_padding = padding_mask | query_mask
        visible_mask = ~(encoder_padding | mlm_mask)

        # Both closure and log-ratio centering cancel the shared full-view log offset.
        # 可见闭合与可见中心化都消去完整视图中成分共享的对数偏移。
        visible_count = visible_mask.sum(1, keepdim=True)
        if method == "rclr":
            center = abundance.masked_fill(~visible_mask, 0).sum(1, keepdim=True)
            transformed = abundance - center / visible_count.clamp_min(1)
        elif method == "fixed_log":
            usable = abundance.masked_fill(~visible_mask, torch.finfo(abundance.dtype).min)
            transformed = torch.log1p(1e4 * usable.softmax(dim=1))
        elif method == "top8":
            k = min(8, abundance.size(1))
            selected = abundance.masked_fill(~visible_mask, -torch.inf).topk(k, dim=1).values
            center = selected.masked_fill(~selected.isfinite(), 0).sum(1, keepdim=True)
            transformed = abundance - center / visible_count.clamp(min=1, max=k)
        elif method == "threshold_0p1":
            usable = abundance.masked_fill(~visible_mask, torch.finfo(abundance.dtype).min)
            # Use a few float32 rounding units at the inclusive abundance boundary.
            # 对闭合后的 0.1% 边界保留少量浮点舍入容差。
            cutoff = 1e-3 * (1 - 4 * torch.finfo(abundance.dtype).eps)
            reference = visible_mask & (usable.softmax(dim=1) >= cutoff)
            center = abundance.masked_fill(~reference, 0).sum(1, keepdim=True)
            transformed = abundance - center / reference.sum(1, keepdim=True).clamp_min(1)
        else:
            raise ValueError(f"unsupported abundance input method: {method}")
        return transformed.masked_fill(~visible_mask, 0.0), encoder_padding

    def _mlm_loss(
        self,
        genus_ids: Tensor,
        abundance: Tensor,
        padding_mask: Tensor,
        mlm_mask: Tensor,
    ) -> tuple[Tensor, int]:
        """Retain genus identities, predict hidden abundance, and return mean loss/count.
        保留菌属身份，预测隐藏丰度，返回平均损失与目标数量。
        """
        # MLM keeps identities and replaces hidden abundance with a trainable mask vector.
        # MLM 保留身份，将隐藏丰度替换为可训练的遮盖向量。
        query_mask = torch.zeros_like(mlm_mask)
        centered, encoder_padding = self._prepare_abundance_input(
            abundance, padding_mask, query_mask, mlm_mask, self.config.abundance_input
        )
        token_embeddings = self.backbone._encode(
            genus_ids,
            centered,
            encoder_padding,
            abundance_mask=mlm_mask,
            prior_table=self.prior_table,
        )
        # Predict one centered-log abundance per token: [B, L, D] -> [B, L].
        # 逐 token 预测中心化对数丰度：[B, L, D] -> [B, L]。
        prediction = self.mlm_head(token_embeddings)
        count = int(mlm_mask.sum().item())
        # Compare masked predictions with pre-corruption targets in float32.
        # 仅对遮盖位置计算损失，目标为遮盖前的中心化对数丰度，使用 float32。
        loss = F.smooth_l1_loss(
            prediction[mlm_mask].float(),
            abundance[mlm_mask].float(),
            beta=1.0,
        )
        return loss, count

    def _query_losses(
        self,
        genus_ids: Tensor,
        abundance: Tensor,
        padding_mask: Tensor,
        query_mask: Tensor,
        negative_genus_ids: Tensor,
    ) -> tuple[Tensor, Tensor, int, int, Tensor]:
        """Remove Query targets, predict candidates, and compute abundance/presence losses.
        移除 Query 目标，预测正负候选菌属，并计算丰度与存在性损失。
        """
        # Query removes target tokens without additional MLM abundance masking.
        # Query 移除目标菌属，不额外施加 MLM 丰度遮盖。
        mlm_mask = torch.zeros_like(query_mask)
        centered, encoder_padding = self._prepare_abundance_input(
            abundance, padding_mask, query_mask, mlm_mask, self.config.abundance_input
        )
        token_embeddings = self.backbone._encode(
            genus_ids,
            centered,
            encoder_padding,
            abundance_mask=mlm_mask,
            prior_table=self.prior_table,
        )
        # Pool visible tokens into sample vectors [B, D].
        # 对可见 token 取均值，得到样本向量 [B, D]。
        sample_h = masked_token_mean(token_embeddings, encoder_padding)
        # Match each Query target to its sample; indices and candidate IDs are [N].
        # 将每个 Query 目标配到所属样本，样本索引与候选编号均为 [N]。
        sample_indices = torch.where(query_mask)[0]
        positive_ids = genus_ids[query_mask]
        # Negative IDs are sampled upstream outside the sample's full observed support.
        # 负例由数据层从原样本完整观测集合之外采样。
        negative_ids = negative_genus_ids[query_mask]
        # Candidates use fixed prior vectors [N, D], including learned input mode.
        # 候选向量 [N, D] 始终取固定先验，包括 learned 输入模式。
        positive_candidate = F.embedding(
            positive_ids, self.prior_table, padding_idx=0
        )
        negative_candidate = F.embedding(
            negative_ids, self.prior_table, padding_idx=0
        )
        # Positive candidates produce presence logits and abundance predictions [N].
        # 正例候选输出存在性 logit 与丰度预测，均为 [N]。
        positive_presence, positive_continuous = self.query_head(
            sample_h[sample_indices], positive_candidate
        )
        # Negative candidates supervise presence only.
        # 负例候选仅用于存在性监督。
        negative_presence, _ = self.query_head(
            sample_h[sample_indices], negative_candidate
        )
        # Regress positives against pre-corruption centered-log abundance.
        # 仅对正例回归，目标为遮盖前的中心化对数丰度。
        positive_target = abundance[query_mask].float()
        positive_count = int(positive_ids.numel())
        continuous_loss = F.smooth_l1_loss(
            positive_continuous.float(),
            positive_target.float(),
            beta=1.0,
        )
        # Concatenate logits [2N]: positives first, then negatives, with labels 1/0.
        # 拼接 logit [2N]：先正例、后负例，对应标签为 1/0。
        logits = torch.cat((positive_presence, negative_presence)).float()
        labels = torch.cat(
            (
                torch.ones_like(positive_presence),
                torch.zeros_like(negative_presence),
            )
        ).float()
        # BCEWithLogits computes the mean presence loss directly from logits.
        # BCEWithLogits 直接根据 logit 计算平均存在性损失。
        presence_loss = F.binary_cross_entropy_with_logits(logits, labels)
        # Reuse this same Query view for UniFrac; do not add another encoder pass.
        # UniFrac 复用本次 Query 视图，不新增 encoder 前向。
        return continuous_loss, presence_loss, positive_count, int(labels.numel()), sample_h
