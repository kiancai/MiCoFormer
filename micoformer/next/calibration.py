"""以初始化点上的实际参数梯度标定固定损失权重。"""
import numpy as np


def probe(model, batch, *, parallel=False):
    import torch
    from .training import objectives

    model.train()
    model.zero_grad(set_to_none=True)
    losses = objectives(model, batch, parallel=parallel)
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


def main():
    """显式双卡初始梯度标定。没有优化器，不更新参数。"""
    import argparse
    import json
    from pathlib import Path

    import torch
    from micoformer.data.collate import batch_to_device
    from .inputs192 import Inputs, PROBES, calibration_binding, fingerprint, probe_identity
    from .runtime import BatchSource, build_model, preflight, seed_all

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    binding = calibration_binding(args.revision)
    output = args.inputs / "calibration.json"
    if output.exists():
        raise FileExistsError(output)
    preflight()
    inputs = Inputs(args.inputs)
    source = BatchSource(inputs)
    seed_all()
    model = build_model(inputs.meta).cuda()
    records, batches = [], []
    for i, batch in enumerate(source.training(0, PROBES)):
        batches.append(dict(**probe_identity(inputs, i), sha256=fingerprint(batch)))
        gpu = batch_to_device(batch, torch.device("cuda:0"))
        records.append(probe(model, gpu, parallel=True))
    if len(records) != PROBES:
        raise RuntimeError("incomplete training probe")
    weights, info = calibrate(records)
    report = dict(binding=binding, batches=batches, weights=weights, **info)
    text = json.dumps(report, indent=2, allow_nan=False)
    with output.open("x") as f:
        f.write(text + "\n")
    print(json.dumps(dict(weights=weights, batches=batches), allow_nan=False))


if __name__ == "__main__":
    main()
