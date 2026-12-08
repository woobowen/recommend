"""CPU checks for V2 extension and regression against the frozen source."""
import importlib.util
import json
from pathlib import Path
import sys
from itertools import permutations

from shuffle import (IDENTITY, LEVELS, cpu_replay, draw, expected_tokens, fixtures,
                     shifted, source_positions, verify_input)
from shuffle_reference import relative


def frozen_module(path):
    spec = importlib.util.spec_from_file_location("frozen_g6_shuffle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test(original):
    old = frozen_module(original)
    coordinates = 0
    reached = {mode: set() for mode in LEVELS}
    orders = list(range(257))
    for row in orders:
        for mode, active in LEVELS.items():
            plans = list(source_positions(mode, row, 20))
            if mode in old.LEVELS:
                assert plans == list(old.source_positions(mode, row, 20))
            for occurrence, (full, index, rejected) in enumerate(plans):
                if active:
                    ri, rp, rr = relative(len(active), row, occurrence)
                    assert (index, rejected) == (ri, rr)
                    assert tuple(active.index(full[pos]) for pos in active) == tuple(rp)
                    assert all(full[pos] == pos for pos in IDENTITY if pos not in active)
                else:
                    assert (full, index, rejected) == (IDENTITY, 0, 0)
                reached[mode].add(full)
                coordinates += 1
        prefix = list(source_positions("Shuffle3a", row, 20))
        suffix = list(source_positions("Shuffle3b", row, 20))
        for (a, i, c), (b, j, d) in zip(prefix, suffix, strict=True):
            assert (tuple(a[:3]), i, c) == (tuple(k - 1 for k in b[1:]), j, d)

    for mode, active in LEVELS.items():
        expected = set()
        for permutation in permutations(active):
            remapped = dict(zip(active, permutation, strict=True))
            expected.add(tuple(remapped.get(pos, pos) for pos in IDENTITY))
        assert reached[mode] == expected

    codes = [(5, 5, 5, 5), (5, 5, 5, 6), (255, 255, 0, 0), (0, 4, 7, 0), (6, 5, 5, 5)]
    values = list(codes[0] + codes[1]) + [-1] * 112
    mask = [1] * 8 + [0] * 112
    verify_input(values, mask, [0, 1], codes)
    unshuffled = shifted(values, mask)
    for mode in LEVELS:
        for row in orders:
            after = expected_tokens(unshuffled, 2, list(source_positions(mode, row, 2)))
            assert after[8:] == [0] * 112
            assert sorted(after[:4]) == [5, 261, 517, 773]
            assert sorted(after[4:8]) == [5, 261, 517, 774]
            assert values == list(codes[0] + codes[1]) + [-1] * 112
            assert codes[2] == (255, 255, 0, 0)

    sequences = [[0, 1, 2, 3, 4] for _ in orders]
    replay = cpu_replay(sequences, {i: 256 - i for i in orders}, codes)
    # Two permutations divide the 256-bit sample space exactly.
    assert draw(2, 0, 0, lambda _: type("Digest", (), {"digest": lambda self: b"\xff" * 32})()) == (1, (1, 0), 0)
    return {"coordinates": coordinates, "fixture_users": len(sequences), "production_assets": False,
            "frozen_old_modes_identical": True, "width3_relative_draw_shared": True,
            "permutations_reached": {mode: len(value) for mode, value in reached.items()},
            "fixtures": fixtures(), "replays": replay}


if __name__ == "__main__":
    print(json.dumps(test(Path(sys.argv[1])), indent=2))
