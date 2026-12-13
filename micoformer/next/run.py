"""MiCoFormer-NEXT-Genus-192 双卡训练入口。仅在显式指定终止步时推进。"""
import argparse
import fcntl
import json
from pathlib import Path
import re

from .delivery import Checkpoints, Receiver, write_json
from .inputs192 import DECAY_EPOCHS, MAIN_EPOCHS, STEPS, fingerprint, sha256


def log(**event):
    print(json.dumps(event, sort_keys=True, allow_nan=False), flush=True)


def advance(runtime, store, stop, *, trace=False):
    """推进到绝对步 stop，每轮和本次终点均保存，完整轮做固定验证。"""
    origin = runtime.branch
    n = runtime.steps
    limit = MAIN_EPOCHS * n if origin is None else origin + DECAY_EPOCHS * n
    if not runtime.step < stop <= limit:
        raise ValueError("invalid absolute stop step")
    while runtime.step < stop:
        size = min(n - runtime.step % n, stop - runtime.step)
        start = runtime.step
        for batch in runtime.batches(count=size):
            metrics = runtime.update(batch)
            if trace or runtime.step % 100 == 0 or runtime.step == start + size:
                log(step=runtime.step, branch_start=origin, metrics=metrics,
                    batch_sha=fingerprint(batch), rows=len(batch["row_ids"]))
        if runtime.step != start + size:
            raise RuntimeError("incomplete epoch")
        if runtime.step % n == 0:
            validation = runtime.validate()
            write_json(store.folder / f"v{runtime.step:08d}.json", validation)
            log(step=runtime.step, validation=validation)
        receipt = store.save(runtime)
        log(step=runtime.step, receipt=receipt,
            milestone=(runtime.step - (origin or 0)) % (5 * n) == 0)


def main():
    from .runtime import Runtime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--target", required=True, help="SSH_ALIAS:/absolute/unique/run")
    parser.add_argument("--revision", required=True, help="source commit from verified export")
    parser.add_argument("--until-step", type=int, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--new", action="store_true")
    sources.add_argument("--resume", action="store_true", help="recover latest in --run")
    sources.add_argument("--restore", type=Path, help="trusted archive into a new directory")
    sources.add_argument("--fork", type=Path, help="decay from a stable main checkpoint")
    parser.add_argument("--sha256", help="required for --fork and --restore")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("full source SHA required")
    if args.until_step <= 0 or (args.new and args.until_step > MAIN_EPOCHS * STEPS):
        parser.error("invalid stop for 192 training")
    source = args.fork or args.restore
    if source and (not args.sha256 or sha256(source) != args.sha256):
        parser.error("invalid checkpoint digest")
    if args.sha256 and not source:
        parser.error("checkpoint digest requires --fork or --restore")
    if not (args.inputs / "calibration.json").is_file():
        parser.error("run micoformer.next.calibration on 192 training batches first")
    receiver = Receiver(args.target)
    if not args.resume:
        args.run.mkdir(parents=True, exist_ok=False)
    with (args.run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = Runtime(args.inputs, args.revision)
        store = Checkpoints(args.run, receiver)
        info = args.run / "run.json"
        if args.resume:
            binding = json.loads(info.read_text())
            if binding["contract"] != runtime.contract or binding["target"] != args.target:
                raise ValueError("different execution contract or destination")
            latest = store.recover()
            if latest is None:
                raise RuntimeError("no complete checkpoint")
            runtime.restore(latest)
            if runtime.branch != binding["branch_start"]:
                raise ValueError("different branch")
        else:
            if source:
                runtime.restore(source, fork=bool(args.fork))
            write_json(info, dict(contract=runtime.contract, weights=runtime.weights,
                                  target=args.target, branch_start=runtime.branch,
                                  parent=args.sha256, start=runtime.step))
        log(start=runtime.step, stop=args.until_step, contract=runtime.contract,
            weights=runtime.weights, branch_start=runtime.branch)
        advance(runtime, store, args.until_step)


if __name__ == "__main__":
    main()
