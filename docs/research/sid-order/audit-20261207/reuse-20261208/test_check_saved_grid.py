"""Regression tests for saved GRID recommendations with duplicated target SIDs."""

import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from check_saved_grid import inspect_candidates


class SavedTopKTests(unittest.TestCase):
    def inspect(self, relevant_slots, *, scores=tuple(range(10, 0, -1)), recall_order=tuple(range(5))):
        target = (0, 0, 0, 0)
        other = (1, 1, 1, 1)
        full_order = sorted(range(10), key=lambda i: scores[i], reverse=True)
        row = {
            "global_row": 0,
            "user_id": "0",
            "target_item_id": 0,
            "target_sid": target,
            "history_item_ids": [],
            "ids": [target if i in relevant_slots else other for i in range(10)],
            "scores_f32le": struct.pack("<10f", *scores).hex(),
            "native_topk": {
                "recall@5": recall_order,
                "recall@10": full_order,
                "ndcg@5": full_order[:5],
                "ndcg@10": full_order,
            },
        }
        payload = (json.dumps(row) + "\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.jsonl.gz"
            with gzip.open(path, "wb") as stream:
                stream.write(payload)
            return inspect_candidates(path, [[0]], [target, other], hashlib.sha256(payload).hexdigest())[
                "native_recomputed"
            ]

    def test_recall_caps_total_relevant_at_k(self):
        metrics = self.inspect({0, 1, 2, 3, 5, 6})
        self.assertEqual(metrics["recall@5"], 4 / 5)
        self.assertEqual(metrics["recall@10"], 1)

    def test_recall_uses_total_below_k(self):
        self.assertEqual(self.inspect({0, 5})["recall@5"], 1 / 2)

    def test_no_relevant_slot(self):
        self.assertEqual(self.inspect(set())["recall@5"], 0)

    def test_cutoff_score_tie_can_use_either_slot(self):
        scores = (10, 9, 8, 7, 6, 6, 4, 3, 2, 1)
        self.assertEqual(self.inspect({5}, scores=scores)["recall@5"], 0)
        alternate = self.inspect({5}, scores=scores, recall_order=(0, 1, 2, 3, 5))
        self.assertEqual(alternate["recall@5"], 1)

    def test_rejects_sorted_subset_missing_a_higher_score(self):
        with self.assertRaises(AssertionError):
            self.inspect({0}, recall_order=(0, 1, 2, 3, 5))


if __name__ == "__main__":
    unittest.main()
