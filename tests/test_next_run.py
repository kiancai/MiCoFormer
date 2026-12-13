import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from micoformer.next.delivery import Checkpoints, Receiver
from micoformer.next.model import PMA
from micoformer.next.run import advance
from micoformer.next.runtime import sha256
from micoformer.next.training import learning_rate


class Fake:
    steps = 10
    step = 49
    branch = None

    def save(self, path):
        path.write_bytes(str(self.step).encode())

    def batches(self, count):
        return [{"row_ids": [0, 1]}] * count

    def update(self, batch):
        self.step += 1
        return {"loss": 1.0}

    def validate(self):
        return {"metrics": {"mlm": 1.0}}


class RunTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(PMA(8, 2, 12).prior, "fixed")
        with self.assertRaises(StopIteration):
            learning_rate(200 * 10039, 10039)
        with self.assertRaises(ValueError):
            learning_rate(19999, 10039, branch_start=19999)
        with self.assertRaises(StopIteration):
            learning_rate(30117 + 20 * 10039, 10039, branch_start=30117)
        for stop in (49, 2001):
            with self.assertRaises(ValueError):
                advance(Fake(), None, stop)
        receiver = Receiver("example:/tmp/run")
        self.assertEqual(receiver.host, "example")
        for invalid in ["-o:/tmp", "x:relative", "x:/tmp/../run", "x:/invalid;bad"]:
            with self.assertRaises(ValueError):
                Receiver(invalid)

    @patch("micoformer.next.delivery.time.sleep")
    @patch("micoformer.next.delivery.subprocess.check_output")
    @patch("micoformer.next.delivery.subprocess.run")
    def test_retry_checksums_and_space(self, send, confirm, sleep):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            store = Checkpoints(folder, Receiver("example:/tmp/run"))
            runtime = Fake()
            send.side_effect = [subprocess.TimeoutExpired("rsync", 1), None]
            confirm.side_effect = lambda *a, **kw: sha256(store.files()[-1])
            advance(runtime, store, 50)
            self.assertEqual(json.loads((folder / "s00000050.json").read_text())["tries"], 2)
            self.assertTrue((folder / "v00000050.json").exists())
            send.side_effect = None
            confirm.side_effect = None
            confirm.return_value = "mismatch"
            with self.assertRaises(ValueError):
                advance(runtime, store, 51)
            self.assertEqual(len(store.files()), 2)
            with self.assertRaises(RuntimeError):
                store.save(runtime)
            confirm.return_value = sha256(store.files()[-1])
            self.assertEqual(store.recover().name, "s00000051.pt")
            self.assertEqual(len(store.files()), 1)
            store.files()[0].write_bytes(b"broken")
            with self.assertRaises(ValueError):
                store.recover()

    def test_low_disk(self):
        with tempfile.TemporaryDirectory() as tmp, patch("shutil.disk_usage") as disk:
            disk.return_value.free = 1
            with self.assertRaises(OSError):
                Checkpoints(tmp, None).save(Fake())
