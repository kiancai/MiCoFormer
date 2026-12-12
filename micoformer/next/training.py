"""同一批、两个视图、一次 AdamW 更新。"""
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


def adamw(model):
    decay, exempt = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name == "pma.seed" or name.endswith("abundance_mask_embedding"):
            exempt.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": exempt, "weight_decay": 0.0}],
        lr=1.5e-4, betas=(0.9, 0.999), eps=1e-8,
    )


def learning_rate(step, steps_per_epoch, *, branch_start=None):
    """step 为已完成的更新数。独立降温从还未降温的检查点启动。"""
    if step < 0 or steps_per_epoch < 1:
        raise ValueError("invalid schedule")
    if branch_start is None:
        if step >= 200 * steps_per_epoch:
            raise StopIteration("end of mainline")
        return 1.5e-4 * min((step + 1) / 20000, 1.0)
    if not 20000 <= branch_start <= min(step, 200 * steps_per_epoch):
        raise ValueError("decay must start from a stable checkpoint")
    offset = step - branch_start
    if offset >= 20 * steps_per_epoch:
        raise StopIteration("end of decay")
    t = offset / (20 * steps_per_epoch - 1)
    return 1e-6 + 0.5 * (1.5e-4 - 1e-6) * (1 + math.cos(math.pi * t))


def objectives(model, batch, *, parallel):
    """主卡持有唯一的参数和优化器。复制算子的反向传播为梯度求和。"""
    if not parallel:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**batch)
    if torch.cuda.device_count() != 2 or model.prior_table.device.index != 0:
        raise RuntimeError("view parallelism requires two visible GPUs and a master on cuda:0")
    # 先投递两端计算，再将标量损失合到主卡。两端使用完全相同的样本和掩码。
    replicas = nn.parallel.replicate(model, [0, 1], detach=not torch.is_grad_enabled())
    other = {k: v.to("cuda:1", non_blocking=True) for k, v in batch.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses = replicas[0](**batch, view="mlm")
        with torch.cuda.device(1):
            query = replicas[1](**other, view="query")
    for key, value in query.items():
        losses[key] = value._replace(loss=value.loss.to("cuda:0"))
    return losses


def weighted(losses, weights):
    if losses.keys() != weights.keys():
        raise ValueError("objective and weight keys differ")
    return sum(weights[k] * v.loss for k, v in losses.items())


def update(model, opt, batch, weights, *, step, steps_per_epoch, parallel, branch_start=None):
    model.train()
    opt.zero_grad(set_to_none=True)
    lr = learning_rate(step, steps_per_epoch, branch_start=branch_start)
    for group in opt.param_groups:
        group["lr"] = lr
    losses = objectives(model, batch, parallel=parallel)
    total = weighted(losses, weights)
    total.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if not torch.isfinite(total).item():
        raise FloatingPointError("nonfinite loss")
    opt.step()
    return {"lr": lr, "loss": total.item(), "grad_norm": norm.item(),
            **{k: v.loss.item() for k, v in losses.items()}}


def save(path, model, opt, *, contract, step, weights, branch_start=None):
    """完整状态。批次顺序与遮盖由 contract、step 和原始行号确定。"""
    path = Path(path)
    tmp = path.with_suffix(".partial")
    if path.exists() or tmp.exists():
        raise FileExistsError(path)
    state = dict(model=model.state_dict(), optimizer=opt.state_dict(), contract=contract,
                 step=step, branch_start=branch_start, weights=weights,
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                 python=random.getstate(), numpy=np.random.get_state())
    with tmp.open("xb") as fp:
        torch.save(state, fp)
    tmp.rename(path)


def restore(path, model, opt, contract):
    # 仅用于本地可信、已核验的本项目完整训练状态。
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["contract"] != contract or len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("different data, model, batch schedule or devices")
    model.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    return {k: state[k] for k in ("step", "weights", "branch_start")}
