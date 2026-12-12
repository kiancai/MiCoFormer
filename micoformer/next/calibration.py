"""以初始化点上的实际参数梯度标定固定损失权重。"""
import numpy as np
import torch

from .training import objectives


def probe(model, batch):
    model.train()
    model.zero_grad(set_to_none=True)
    losses = objectives(model, batch, parallel=False)
    encoder = list(model.backbone.parameters())
    pma = list(model.pma.parameters())
    grads = []
    for i, key in enumerate(("mlm", "continuous", "presence", "unifrac")):
        grads.append(torch.autograd.grad(losses[key].loss, encoder + pma,
                                         retain_graph=i < 3, allow_unused=True))

    def gram(start, end):
        # 梯度内积矩阵可以在不保留每批所有梯度的情况下重算任意加权合力。
        g = torch.zeros((4, 4), device="cuda")
        for i in range(4):
            for j in range(i + 1):
                for a, b in zip(grads[i][start:end], grads[j][start:end]):
                    if a is not None and b is not None:
                        g[i, j] += torch.dot(a.flatten(), b.flatten())
                if j != i:
                    g[j, i] = g[i, j]
        return g.double().cpu().numpy()

    return gram(0, len(encoder)), gram(len(encoder), None)


def calibrate(records):
    enc, pma = (np.stack(x) for x in zip(*records))
    norm = np.sqrt(np.diagonal(enc, axis1=1, axis2=2))
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError("missing or invalid encoder gradients")
    main = np.array([1, 0.3, 0.1]) / np.median(norm[:, :3] / norm[:, :1], axis=0)

    def ratios(g):
        combined = np.sqrt(np.einsum("i,bij,j->b", main, g[:, :3, :3], main))
        return np.sqrt(g[:, 3, 3]) / combined

    weak = 0.0002 / np.median(ratios(enc))
    weights = dict(zip(("mlm", "continuous", "presence", "unifrac"),
                       map(float, [*main, weak])))
    info = dict(encoder_ratios=(norm[:, :3] * main / norm[:, :1]).tolist(),
                encoder_unifrac=(weak * ratios(enc)).tolist(),
                pma_unifrac=(weak * ratios(pma)).tolist(),
                encoder_gram=enc.tolist(), pma_gram=pma.tolist())
    return weights, info
