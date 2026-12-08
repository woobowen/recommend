"""Seed-42 GRID suffix permutations with the original post-lookup gather."""
import hashlib
import itertools

SLOTS = {"S2": (2, 3), "S3b": (1, 2, 3)}


def catalog(condition):
    slots = SLOTS[condition]
    prefix = tuple(range(slots[0]))
    return tuple(prefix + order for order in itertools.permutations(slots))


def order_for(seed, dataset, user, position, condition):
    choices = catalog(condition)
    key = f"{seed}|{dataset}|{user}|{position}|keep{SLOTS[condition][0]}_shuffle_suffix"
    value = int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")
    return choices[value % len(choices)]


def adapted_model(original, condition):
    import torch

    class Supplement(original):
        def permutation(self, uid, num_items, count):
            if condition not in SLOTS:
                return super().permutation(uid, num_items, count)
            if count != len(SLOTS[condition]) or self.num_hierarchies != 4:
                raise ValueError("Incompatible SID width or suffix size")
            key = (uid, num_items, condition)
            if key not in self._permutation_cache:
                rows = [order_for(self.eval_seed, self.dataset_name, uid, pos, condition)
                        for pos in range(num_items)]
                self._permutation_cache[key] = torch.tensor(rows, dtype=torch.long)
            return self._permutation_cache[key]

    return Supplement
