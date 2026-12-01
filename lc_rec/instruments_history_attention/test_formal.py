"""CPU-only checks of Instruments formal admission and recovery isolation."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lc_rec.beauty_history_attention.identity import IDENTITY_FILE, sha, verify_adapter_identity
from lc_rec.beauty_history_attention import identity
from . import formal, settings


class FormalGateTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.args = Namespace(plan=self.root / "plan.json", plan_sha256="1" * 64,
                              formal_authorization=self.root / "auth.json", formal_authorization_sha256=None,
                              attempt=1)
        self.plan = {"experiment_id": settings.PROFILE.experiment_id, "run_commit": "f" * 40}
        self.web = self.root / "web.json"
        self.write(self.web, self.plan | {"plan_sha256": self.args.plan_sha256,
                                        "web_second_review": "PASS",
                                        "review_reference": "synthetic fixture"})
        self.auth = self.plan | {"plan_sha256": self.args.plan_sha256,
                                 "formal_run_authorized": True, "user_authorization_reference": "fixture",
                                 "web_review_path": str(self.web), "web_review_sha256": sha(self.web)}

    @staticmethod
    def write(path, content):
        path.write_text(json.dumps(content))

    def check(self, **edits):
        self.write(self.args.formal_authorization, self.auth | edits)
        self.args.formal_authorization_sha256 = sha(self.args.formal_authorization)
        with patch.object(formal, "checked_plan", return_value=(self.plan, self.args.plan_sha256)):
            return formal.approval(self.args)

    def test_bind_approval_and_review_to_exact_plan(self):
        self.assertEqual(self.check()[0], self.plan)
        for values in ({"experiment_id": identity.EXPERIMENT_ID}, {"formal_run_authorized": False},
                       {"run_commit": "0" * 40}, {"plan_sha256": "0" * 64}, {"web_review_sha256": "0" * 64}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.check(**values)

    def test_requires_user_authority(self):
        with self.assertRaisesRegex(ValueError, "separate user authorization"):
            formal.approval(self.args)

    def test_wrong_experiment_mode_and_scope(self):
        entry = {
            "experiment_id": settings.PROFILE.experiment_id, "dataset": "Instruments",
            "mode": "bidirectional", "checkpoint_purpose": "formal", "model_revision": identity.MODEL_REVISION,
            "run_commit": self.plan["run_commit"], "data_identity": settings.PROFILE.assets,
            "files": {name: {"sha256": "empty"} for name in identity.ADAPTER_MEMBERS}, "adapter_sha256": "empty",
        }
        for change in ({"dataset": "Beauty"}, {"experiment_id": identity.EXPERIMENT_ID},
                       {"checkpoint_purpose": "preflight"}, {"mode": "causal"},
                       {"data_identity": identity.ASSETS}):
            self.write(self.root / IDENTITY_FILE, entry | change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "adapter metadata mismatch"):
                verify_adapter_identity(self.root, scope="formal", mode="bidirectional", profile=settings.PROFILE)

    def test_sole_latest_validated_checkpoint_in_prior_lineage(self):
        attempt = self.root / "attempt-r1"
        training = self.root / "training-r1"
        attempt.mkdir()
        training.mkdir()
        self.write(attempt / "training.json", {"path": str(training)})
        for step in settings.EPOCH_STEPS[:3]:
            point = training / f"checkpoint-{step}"
            point.mkdir()
            if step < settings.EPOCH_STEPS[2]:
                self.write(point / "complete.json", {})
        self.args.attempt = 2
        with patch.object(formal, "OUTPUT", self.root), patch.object(formal, "checkpoint") as validate:
            resume = training / "checkpoint-4120"
            self.assertEqual(formal.recovery_training(self.args, self.plan), (training, resume))
            validate.assert_called_once_with(resume, self.plan)

    def test_completed_prior_attempt_cannot_restart(self):
        self.args.attempt = 2
        done = {"status": "SUCCEEDED", "cleanup_verified": True}
        with patch.object(formal, "query", return_value=done), self.assertRaisesRegex(ValueError, "clean failure"):
            formal.previous_attempts(self.args, self.args.plan_sha256, "x")

    def test_preflight_output_isolated(self):
        with self.assertRaises(ValueError):
            settings.preflight_destination(formal.OUTPUT / "training-r1")
        settings.preflight_destination(settings.ROOT / "preflight-fixture/metrics")


if __name__ == "__main__":
    unittest.main()
