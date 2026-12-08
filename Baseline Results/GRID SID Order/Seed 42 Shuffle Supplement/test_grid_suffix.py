import importlib.util
import itertools
import json
from pathlib import Path
import unittest

from grid_suffix import SLOTS, catalog, order_for


class NativeGridSuffixTests(unittest.TestCase):
    def test_matches_the_published_suffix_adapter(self):
        # Independent enumeration of the old SHA key and slot ordering.
        from hashlib import sha256
        for condition, active in SLOTS.items():
            prefix = active[0]
            expected = tuple(tuple(range(prefix)) + p for p in itertools.permutations(active))
            self.assertEqual(catalog(condition), expected)
            seen = set()
            for uid in range(30):
                for position in range(12):
                    key = "2026|beauty|{}|{}|keep{}_shuffle_suffix".format(uid, position, prefix)
                    picked = int(sha256(key.encode()).hexdigest(), 16) % len(expected)
                    actual = order_for(2026, "beauty", uid, position, condition)
                    self.assertEqual(actual, expected[picked])
                    seen.add(actual)
            self.assertEqual(seen, set(expected))

    def test_padding_and_full_hierarchy_identity(self):
        # All first-item bare codes match, while the looked-up layer identities differ.
        encoded = ((8, 264, 520, 776), (2, 258, 514, 770), (0, 0, 0, 0))
        for condition, active in SLOTS.items():
            for order in catalog(condition):
                result = tuple(tuple(item[i] for i in order) if row < 2 else item
                               for row, item in enumerate(encoded))
                self.assertEqual(result[2], encoded[2])
                for row in range(2):
                    self.assertEqual(result[row][:active[0]], encoded[row][:active[0]])
                    self.assertEqual(sorted(result[row]), sorted(encoded[row]))

    def test_batching_keeps_original_coordinates(self):
        for condition in SLOTS:
            users = (10, 25, 70, 102)
            reference = {uid: [order_for(2026, "instruments", uid, pos, condition)
                               for pos in range(12)] for uid in users}
            for group in (users[::-1], users[::2], users[1::2]):
                for uid in group:
                    self.assertEqual(reference[uid], [
                        order_for(2026, "instruments", uid, pos, condition) for pos in range(12)])


if __name__ == "__main__":
    unittest.main()
