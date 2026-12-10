"""Retain exact resource/progress values while removing third-party process identities."""
import argparse
import json
from pathlib import Path

GPU0 = "GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae"
PROJECT_UID = 1005


def safe_devices(gpus):
    return {gpu: {**{key: val for key, val in info.items() if key != "apps"},
                  "apps": [{**({k: app[k] for k in ("pid", "start_ticks") if k in app}
                               if app.get("uid") == PROJECT_UID else {}),
                            "used": app["used"],
                            "owner_scope": ("campaign" if app.get("marker") else
                                            "project_old_job" if app.get("uid") == PROJECT_UID else
                                            "third_party_or_unconfirmed")}
                           for app in info["apps"]]}
            for gpu, info in gpus.items()}


def safe_queue(queue):
    if not queue:
        return None
    value = dict(queue)
    resources = dict(value.get("resources", {}))
    resources["gpus"] = safe_devices(resources.get("gpus", {}))
    known = resources.pop("gpu0_known_external_group_leaders", [])
    resources["gpu0_known_external_group_count"] = len(known)
    value["resources"] = resources
    value["grid_share_gpu0_confirmed"] = value.pop("grid_share_gpu0_uid", None) is not None
    for info in value.get("jobs", {}).values():
        for attempt in info.get("attempts", ()):
            attempt.pop("token", None)
    return value


def safe_record(source):
    row = json.loads(source.read_text())
    latest_events = row.pop("latest_events", None)
    if latest_events:
        special = {"external_process_change", "external_gpu0_launcher_gone",
                   "external_gpu0_launcher_observed", "scoped_gpu0_grid_sharing_authorized"}
        records = [json.loads(line) for line in latest_events["raw_complete_lines"]]
        row["events"] = [{k: v for k, v in record.items() if k not in {
            "pid", "pids", "start_ticks", "identity", "permit",
        }} if record["event"] in special else record for record in records]
    row["fresh_gpus"] = safe_devices(row["fresh_gpus"])
    row["queue"] = safe_queue(row["queue"])
    row["publication_scope"] = ("Identity of third-party GPU processes and launchers suppressed. "
                                "Timestamps, counts, memory, utilization and evaluation indices retained.")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    for file in sorted(args.source.glob("*.json")):
        (args.target / file.name).write_text(json.dumps(safe_record(file), indent=2) + "\n")


if __name__ == "__main__":
    main()
