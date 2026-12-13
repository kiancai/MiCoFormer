"""CPU tests for split isolation, masking clocks and explicit run boundaries."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from micoformer.next import inputs192 as inputs
from micoformer.next.b10r35 import Planner
from micoformer.next.calibration import calibrate
from micoformer.next.run import advance


class ScheduleTests(unittest.TestCase):
    def test_split_and_tail(self):
        train = np.array([1, 4, 9])
        valid = np.full((1, 160), -1)
        test = valid.copy()
        valid[0, :2], test[0, :2] = [8, 5], [3, 2]
        rows = np.array([1, 2, 3, 4, 5, 8, 9])
        with patch.object(inputs, "COUNTS", dict(train=3, valid=2, test=2)):
            inputs.validate_partition(train, valid, test, rows)
            for bad in (valid, np.roll(test, 1), test[:, :2]):
                with self.assertRaises(ValueError):
                    inputs.validate_partition(train, valid, bad, rows)
            with self.assertRaises(ValueError):
                inputs.validate_partition(train[::-1], valid, test, rows)
        self.assertEqual(inputs.STREAMS, {"train": 1, "valid": 2, "test": 3})

    def test_resume_offsets(self):
        plans = np.arange(3 * inputs.STEPS).reshape(3, -1)
        for step in (0, 1, 8194, 8195, 16555):
            epoch, window = inputs.batch_window(plans, step)
            self.assertEqual(epoch, step // inputs.STEPS)
            self.assertEqual(window[0], step)
            self.assertEqual(len(window), inputs.STEPS - step % inputs.STEPS)
        for pos, size in ((-1, 1), (8194, 2), (0, 0), (plans.size, 1)):
            with self.assertRaises(ValueError):
                inputs.batch_window(plans, pos, size)

    def test_no_random_access_during_generation(self):
        planner = Planner.__new__(Planner)
        planner.epoch = 1
        for e in (0, 2):
            with self.assertRaises(ValueError):
                planner.build(e)

    def test_study_limit(self):
        planner = Planner.__new__(Planner)
        planner.study = np.array([0]*97 + [1]*96)
        self.assertFalse(planner.bad_study(np.arange(1, 193)))
        self.assertTrue(planner.bad_study(np.arange(192)))

    def test_reject_legacy_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "calibration.json"
            revision = "a" * 40
            plans = np.arange(12*192, dtype="<i4").reshape(1, 12, 192)
            source = Mock(plans=plans, kinds=np.full((1, 12), b"mix"))
            weights, info = calibrate([(np.eye(4), np.eye(4))] * 12)
            file.write_text(json.dumps(dict(weights=weights)))
            with self.assertRaises(ValueError):
                inputs.read_calibration(file, revision, source)
            report = dict(weights=weights, binding=inputs.calibration_binding(revision),
                          batches=[dict(**inputs.probe_identity(source, i), sha256="0"*64)
                                   for i in range(12)], **info)
            file.write_text(json.dumps(report))
            self.assertEqual(inputs.read_calibration(file, revision, source), (weights, inputs.sha256(file)))
            with self.assertRaises(ValueError):
                inputs.read_calibration(file, "b"*40, source)
            report["encoder_gram"][0][0][0] = float("nan")
            file.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                inputs.read_calibration(file, revision, source)
            report["encoder_gram"][0][0][0] = 1.
            report["weights"]["unifrac"] *= 10
            file.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                inputs.read_calibration(file, revision, source)

    def test_refuse_unknown_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "assets.json"
            file.write_text(json.dumps({"meta.npz": "legacy"}))
            with self.assertRaises(ValueError):
                inputs.Inputs(tmp)

    @patch("micoformer.next.run.log")
    def test_advance_across_epoch_and_stop(self, log):
        runtime = Mock(steps=8195, step=8194, branch=None)
        runtime.batches.side_effect = lambda count: [dict(row_ids=np.arange(101))] * count
        runtime.validate.return_value = {"split": "valid"}

        def update(batch):
            runtime.step += 1
            return {}

        runtime.update.side_effect = update
        with tempfile.TemporaryDirectory() as tmp:
            store = Mock(folder=Path(tmp))
            advance(runtime, store, 8196)
            self.assertEqual(runtime.step, 8196)
            runtime.validate.assert_called_once_with()
            runtime.evaluate.assert_not_called()
            self.assertEqual(store.save.call_count, 2)
            self.assertTrue((store.folder / "v00008195.json").exists())
        self.assertEqual(200 * runtime.steps, 1639000)
        runtime.step = 1639000
        with self.assertRaises(ValueError):
            advance(runtime, None, 1639001)
        runtime.branch = runtime.step
        with self.assertRaises(ValueError):
            advance(runtime, None, 1802901)


if __name__ == "__main__":
    unittest.main()
