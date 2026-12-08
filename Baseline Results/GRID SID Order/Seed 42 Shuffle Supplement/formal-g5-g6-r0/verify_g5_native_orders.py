import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for condition, count in (("S3a", 3), ("S4", 4)):
    choices = tuple(itertools.permutations(range(count)))
    tail = tuple(range(count, 4))
    seen = 0
    groups = 0
    with gzip.open(root / condition / "candidates.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            seen += 1
            for pos, (mask, actual) in enumerate(zip(row["history_mask"], row["permutation"], strict=True)):
                expected = (0, 1, 2, 3)
                if any(mask):
                    token = f"2026|instruments|{row['user_id']}|{pos}|shuffle_{count}".encode()
                    number = int.from_bytes(hashlib.sha256(token).digest(), "big")
                    expected = choices[number % len(choices)] + tail
                    groups += 1
                if tuple(actual) != expected:
                    raise ValueError(f"{condition}: user {row['user_id']} position {pos}")
    if seen != 24772:
        raise ValueError(f"{condition}: found {seen} users")
    print(json.dumps({"condition": condition, "users": seen, "verified_history_groups": groups}))

