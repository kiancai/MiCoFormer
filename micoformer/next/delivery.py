"""有界 checkpoint 队列。远端按哈希验收后才能回收上一个本地副本。"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

from .inputs192 import sha256


class Receiver:
    """目标为预先建好的独立 SSH 目录。不可覆盖，丢失回执时允许幂等重试。"""

    def __init__(self, target):
        host, sep, root = target.partition(":")
        if (not sep or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", host)
                or not re.fullmatch(r"/[A-Za-z0-9_./-]+", root) or ".." in Path(root).parts):
            raise ValueError("expected ssh_alias:/absolute/run/path")
        self.host = host
        self.root = root.rstrip("/")

    def publish(self, path, digest):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", path.name):
            raise ValueError("unsafe checkpoint name")
        final = f"{self.root}/{path.name}"
        staging = final + "." + uuid.uuid4().hex + ".incoming"
        ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12"]
        for attempt in range(3):
            try:
                subprocess.run(["rsync", "-t", "--timeout=90", "-e", " ".join(ssh),
                                str(path.resolve()), f"{self.host}:{staging}"],
                               check=True, timeout=240)
                # 唯一的临时名，硬链接发布。并发同名不同内容会被拒绝。
                script = (
                    f"set -eu; test $(sha256sum {staging} | cut -d' ' -f1) = {digest}; "
                    f"ln {staging} {final} 2>/dev/null || "
                    f"test $(sha256sum {final} | cut -d' ' -f1) = {digest}; "
                    f"unlink {staging}; echo {digest}"
                )
                receipt = subprocess.check_output(ssh + [self.host, script], text=True, timeout=120)
                if receipt.strip() != digest:
                    raise ValueError("invalid checksum receipt")
                return dict(sha256=digest, target=f"{self.host}:{final}", tries=attempt + 1)
            except (subprocess.SubprocessError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, allow_nan=False, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class Checkpoints:
    """最多一份已验和一份待验。失败后停止推进，恢复时先补发。"""

    def __init__(self, folder, receiver):
        self.folder = Path(folder)
        self.receiver = receiver

    def files(self):
        return sorted(self.folder.glob("s[0-9]*.pt"))

    def deliver(self, path):
        digest = sha256(path)
        receipt = path.with_suffix(".json")
        if receipt.exists():
            record = json.loads(receipt.read_text())
        else:
            record = self.receiver.publish(path, digest)
        if record["sha256"] != digest or sha256(path) != digest:
            raise ValueError("checkpoint checksum mismatch")
        if not receipt.exists():
            write_json(receipt, record)
        return record

    def recover(self):
        paths = self.files()
        if len(paths) > 2 or list(self.folder.glob("*.partial")):
            raise RuntimeError("inspect incomplete checkpoint directory")
        for p in paths:
            self.deliver(p)
        if len(paths) == 2:
            paths[0].unlink()
        return paths[-1] if paths else None

    def save(self, runtime):
        name = f"s{runtime.step:08d}.pt"
        path = self.folder / name
        previous = self.files()
        if len(previous) > 1 or (previous and previous[0] >= path):
            raise RuntimeError("unresolved or non-monotone checkpoint")
        if previous:
            self.deliver(previous[0])
        if shutil.disk_usage(self.folder).free < 2 * 1024**3:
            raise OSError("insufficient checkpoint headroom")
        runtime.save(path)
        record = self.deliver(path)
        if previous:
            previous[0].unlink()
        return record
