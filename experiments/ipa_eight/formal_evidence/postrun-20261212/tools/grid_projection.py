"""Lossless projection of the GRID fields needed for recommendation replay.

Per-user candidate SIDs, both native rank vectors, the identity axis and
shuffle positions are represented exactly. Raw float32 score bits are kept
for score ties and any native-rank exception. The all-row original score and
per-user metric checks run separately on the same source traversal.
"""
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from uuid import uuid4

MAGIC = b"GRIDPA01"
HEADER = struct.Struct("<8sIIII")
RANK = struct.Struct("<I15B")
TOP5 = [0, 1, 2, 3, 4]
TOP10 = list(range(10))
AXIS_KEYS = ("user_id", "history_items", "target_item")

def store(root, group, suffix, data):
    digest = sha256(data).hexdigest()
    path = Path(group) / (digest + suffix)
    destination = root / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file():
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}")
        temporary.write_bytes(data)
        os.replace(temporary, destination)
    return {"member": path.as_posix(), "sha256": digest, "bytes": len(data)}

class GridProjection:
    def __init__(self, task, items, output_root):
        self.output = Path(output_root)
        self.catalog_size = len(items)
        self.codes = {bytes(sid): i for i, sid in enumerate(items)}
        if self.catalog_size != len(self.codes):
            raise ValueError("GRID item catalog is not injective")
        self.row_count = 0
        self.candidate_codes = array("I")
        self.extra_sids = bytearray()
        self.axis = bytearray()
        self.shuffle = bytearray()
        self.rank_exceptions = bytearray()
        self.rank_count = 0

    def observe(self, row):
        self.axis.extend(json.dumps({key: row[key] for key in AXIS_KEYS},
                                    sort_keys=True, separators=(",", ":")).encode() + b"\n")
        for sid in row["candidate_sid"]:
            sid = bytes(sid)
            code = self.codes.get(sid)
            if code is None:
                code = len(self.codes)
                self.codes[sid] = code
                self.extra_sids.extend(sid)
            self.candidate_codes.append(code)
        ranks = row["topk_indices"]
        if ranks["5"] != TOP5 or ranks["10"] != TOP10 or len(set(row["scores"])) != 10:
            self.rank_exceptions.extend(RANK.pack(self.row_count, *ranks["5"], *ranks["10"]))
            self.rank_exceptions.extend(bytes.fromhex("".join(row["scores_f32le_hex"])))
            self.rank_count += 1
        positions = row["shuffle_source_positions"]
        if positions is None:
            self.shuffle.append(255)
        else:
            if len(positions) > 254:
                raise ValueError("Unexpected number of shuffle groups")
            self.shuffle.append(len(positions))
            for a, b, c, d in positions:
                if sorted((a, b, c, d)) != [0, 1, 2, 3]:
                    raise ValueError("Invalid native shuffle permutation")
                self.shuffle.append(a | b << 2 | c << 4 | d << 6)
        self.row_count += 1

    def finish(self, prediction_sha256, axis_sha256):
        if sha256(self.axis).hexdigest() != axis_sha256:
            raise ValueError("Projection axis differs from the source score traversal")
        codes = array("H", self.candidate_codes) if len(self.codes) <= 65536 else self.candidate_codes
        if sys.byteorder != "little":
            codes.byteswap()
        body = b"".join((
            HEADER.pack(MAGIC, self.row_count, len(self.extra_sids) // 4, self.rank_count, codes.itemsize),
            self.extra_sids, codes.tobytes(), self.rank_exceptions,
        ))
        return {
            "format": MAGIC.decode(), "rows": self.row_count, "catalog_size": self.catalog_size,
            "source_sha256": prediction_sha256, "rank_exception_rows": self.rank_count,
            "axis": store(self.output, "axes", ".jsonl", self.axis),
            "shuffle": store(self.output, "shuffle", ".bin", self.shuffle),
            "candidates": store(self.output, "candidates", ".bin", body),
        }
