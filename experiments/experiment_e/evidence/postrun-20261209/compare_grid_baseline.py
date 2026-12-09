"""Compare full-test GRID-E metrics with the corresponding seed-42 B0."""
import argparse
import json
from pathlib import Path

METRICS = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")
CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")

def read(path):
    return json.loads(path.read_bytes())

def analyze(current, baseline):
    anchor = "177e56c9cb45cf7cbd6afa98ad3db7c64a99ac9505cd002fad4d68a57879478c"
    assert current["audit"]["source_checkpoint"] == anchor
    assert anchor in json.dumps(baseline)
    baseline_metrics = baseline["baseline"]
    assert all(c in baseline_metrics and c in current["conditions"] for c in CONDITIONS)
    results = {}
    for condition in CONDITIONS:
        case = current["conditions"][condition]
        b0 = baseline_metrics[condition]
        normal_b0 = baseline_metrics["Normal"]
        normal_e = current["conditions"]["Normal"]["recomputed"]
        assert case["server"]["users"] == 22363
        output = {}
        for metric in METRICS:
            base, updated = b0[metric], case["recomputed"][metric]
            drop_base, drop_e = normal_b0[metric] - base, normal_e[metric] - updated
            output[metric] = {"B0": base, "E": updated, "E_minus_B0": updated - base,
                              "B0_drop_absolute": drop_base, "B0_drop_relative": drop_base / normal_b0[metric],
                              "E_drop_absolute": drop_e, "E_drop_relative": drop_e / normal_e[metric],
                              "E_minus_B0_drop_relative": drop_e / normal_e[metric] - drop_base / normal_b0[metric]}
        results[condition] = output
    return {"checkpoints": {"B0_sha256": anchor, "E": current["audit"]["best"]},
            "seed": 42, "denominator_per_condition": 22363, "conditions": results}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(read(args.current), read(args.baseline)), indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
