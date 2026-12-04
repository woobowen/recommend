"""Synthetic authority fixtures; this test grants no actual formal authorization."""
import json
from pathlib import Path
import tempfile
import unittest

from formal_gate import formal_gate, sha


class Gates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.commit = "1" * 40
        self.snapshot = self.home / self.commit
        self.snapshot.mkdir()
        (self.snapshot / "SOURCE.sha256").write_text("test fixture manifest\n")
        self.binding = dict(source_commit=self.commit,
                            source_manifest_sha256=sha(self.snapshot / "SOURCE.sha256"))

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, value):
        p = self.home / name
        p.write_text(json.dumps(value) if isinstance(value, dict) else value)
        return dict(path=str(p), sha256=sha(p))

    def fixture(self):
        ready = self.put("ready.json", dict(kind="IMPLEMENTATION_READY", **self.binding,
            status="PRE_FORMAL_READY_PENDING_WEB_REVIEW", preflight_receipt=self.put("preflight.json", {
                "status": "PASS", "scope": "preflight", "prediction_binding": {"commit": self.commit}})))
        web = self.put("web.json", dict(kind="WEB_SECOND_REVIEW", status="PASS", **self.binding,
            reviewer="SYNTHETIC_TEST_ONLY", implementation_ready_sha256=ready["sha256"],
            evidence=self.put("web.txt", "SYNTHETIC TEST ONLY")))
        auth = self.put("auth.json", dict(kind="USER_TASK_FORMAL_RUN", **self.binding,
            formal_run_authorized=True, web_review_sha256=web["sha256"],
            evidence=self.put("auth.txt", "SYNTHETIC TEST ONLY")))
        return dict(schema=1, experiment="LETTER-Beauty-LLaMA-ED", **self.binding,
                    implementation_ready=ready, web_second_review=web, formal_authorization=auth)

    def check(self, record, required=True):
        gate = self.put("gate.json", record)
        return formal_gate(self.snapshot, self.commit, gate["path"], gate["sha256"], required=required)

    def test_pending_dryrun_is_readonly(self):
        before = sorted(self.home.rglob("*"))
        state, inputs = formal_gate(self.snapshot, self.commit)
        self.assertEqual(state["status"], "PENDING")
        self.assertFalse(inputs)
        self.assertEqual(before, sorted(self.home.rglob("*")))

    def test_pending_submit_rejected(self):
        with self.assertRaisesRegex(ValueError, "gate rejected"):
            formal_gate(self.snapshot, self.commit, required=True)

    def test_valid_synthetic_chain(self):
        state, inputs = self.check(self.fixture())
        self.assertEqual(state["status"], "PASS")
        self.assertEqual(len(inputs), 7)

    def test_wrong_manifest_rejected(self):
        gate = self.fixture()
        (self.snapshot / "SOURCE.sha256").write_text("changed")
        with self.assertRaisesRegex(ValueError, "source binding"):
            self.check(gate)

    def test_missing_web_rejected(self):
        gate = self.fixture()
        del gate["web_second_review"]
        with self.assertRaisesRegex(ValueError, "gate record identity"):
            self.check(gate)

    def test_altered_original_review_rejected(self):
        gate = self.fixture()
        (self.home / "web.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "record changed"):
            self.check(gate)

    def test_formal_authorization_false_rejected(self):
        gate = self.fixture()
        auth = json.loads((self.home / "auth.json").read_text())
        auth["formal_run_authorized"] = False
        gate["formal_authorization"] = self.put("auth.json", auth)
        with self.assertRaisesRegex(ValueError, "does not permit formal"):
            self.check(gate)

    def test_invalid_dryrun_does_not_pass(self):
        gate = self.fixture()
        del gate["implementation_ready"]
        self.assertEqual(self.check(gate, required=False)[0]["status"], "INVALID")


if __name__ == "__main__":
    unittest.main(verbosity=2)
