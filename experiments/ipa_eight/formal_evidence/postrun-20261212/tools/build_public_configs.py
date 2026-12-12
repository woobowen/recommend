"""Export the effective run settings with private validation rows represented by digest."""
import argparse
import hashlib
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    capture = json.loads((args.raw / "capture-metadata.json").read_bytes())
    configs = {}
    for relative, info in capture["files"].items():
        parts = Path(relative).parts
        if len(parts) != 4 or parts[0] != "jobs" or parts[-1] != "effective.json":
            continue
        data = (args.raw / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != info["sha256"] or info["changed_while_read"]:
            raise ValueError(f"Effective config differs from captured artifact: {relative}")
        settings = json.loads(data)
        validation = settings.pop("validation_axis")
        schedule = settings.get("schedule", {})
        indices = schedule.pop("indices", None)
        if indices is not None:
            schedule["captured_index_count"] = len(indices)
            schedule["captured_index_sha256"] = hashlib.sha256(
                json.dumps(indices, separators=(",", ":")).encode()
            ).hexdigest()
        configs["/".join(parts[1:3])] = {
            "executed_effective_path": info["source"],
            "executed_effective_sha256": info["sha256"],
            "archive_path": f"raw/{relative}",
            "validation_axis_rows": len(validation),
            "validation_axis_sha256": settings["validation_axis_sha256"],
            "settings": settings,
        }
    args.output.write_text(json.dumps(configs, indent=2) + "\n")
    print(f"{len(configs)} effective configs")

if __name__ == "__main__":
    main()
