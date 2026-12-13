"""只对已选定的 192 检查点执行一次独立内部测试。训练入口不调用此模块。"""
import argparse
import json
from pathlib import Path

from .runtime import Runtime, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha256(args.checkpoint) != args.sha256:
        parser.error("checkpoint hash mismatch")
    runtime = Runtime(args.inputs, args.revision)
    runtime.restore(args.checkpoint)
    result = runtime.evaluate("test")
    result.update(step=runtime.step, branch_start=runtime.branch, contract=runtime.contract,
                  checkpoint_sha256=args.sha256)
    text = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
