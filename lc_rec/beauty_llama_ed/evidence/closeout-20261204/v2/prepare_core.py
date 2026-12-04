"""Extract archived Beauty V2 records and reconcile the bounded generation inputs."""

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
REPLAY = "references/data/v2/inputs.jsonl"
REPLAY_SHA = "2e69ea72e47eb978e3d7375c47aa62cd3d3588fa633bdf7b6d1cf7000adc23b2"
INTERACTIONS = "references/data/Beauty/Beauty.inter.json"
ASSIGNMENT = "evidence/history-20261203/independent-data/cpu-replay/r0/output/preflight_users.json"
ROW_MEMBER = "results/replay-users.original-lines.jsonl"
SPEC = "results/generation/generation-spec.json"
GENERATION = "results/generation/final/generation.json"
COMPLETION = "results/generation/final/completion.json"
POLICY = "source/lc_rec/beauty_llama_ed/numerical_policy.json"
AUDIT = "evidence/data-replay-audit.original.json"
INDEX = "results/Beauty.index.json"
NUMERICAL = {"calibration": "evidence/numerical/calibration-all10.json",
             "heldout": "evidence/numerical/heldout-all40.json"}
PROTOCOL = "GRID-LETTER-SHUFFLE-V2"
MODES = {"shuffle2": (2, 3), "shuffle3a": (0, 1, 2), "shuffle3b": (1, 2, 3), "shuffle4": (0, 1, 2, 3)}


def require(condition, description):
    if not condition:
        raise ValueError(description)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def load(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prediction_member(mode):
    return f"results/generation/final/{mode}/predictions.rank0.jsonl"


def archive_original(archive, manifest, logical):
    origin = manifest[logical]
    data = archive.read(origin["stored_as"])
    require(len(data) == origin["bytes"] and sha(data) == origin["sha256"], f"Original identity: {logical}")
    return data


def unique_indices(values, label):
    require(isinstance(values, list) and bool(values) and all(type(x) is int and x >= 0 for x in values),
            f"Invalid {label} axis")
    require(len(set(values)) == len(values), f"Duplicate indices in {label}")
    return values


def cohorts_for(core, assignment_bytes):
    spec = load(core / SPEC)
    policy = load(core / POLICY)
    final = unique_indices(json.loads(assignment_bytes), "final assignment")
    require(final == spec["assignment"], "Assignment file differs from generation specification")
    generation = load(core / GENERATION)
    require(generation["assigned_users"] == len(final) and generation["assignment_sha256"] == sha(canonical(final)),
            "Generation summary does not bind the final assignment")
    require(generation["prediction_binding"] == spec["binding"] and spec["binding"]["replay"] == REPLAY_SHA,
            "Generation summary/spec or historical V2 source identity disagreement")
    require(policy["conditions"] == ["normal", *MODES], "Unexpected conditions in numerical policy")
    cohorts = {"final": final}
    for name, member in NUMERICAL.items():
        rows = unique_indices(policy[f"{name}_users"], name)
        summary = load(core / member)
        expected = {(row, mode) for row in rows for mode in policy["conditions"]}
        observed = [(r["user"], r["condition"]) for r in summary["results"]]
        require(summary["cohort"] == name and summary["policy"] == policy and summary["users"] == rows
                and len(observed) == len(expected) and set(observed) == expected,
                f"Actual numerical audit cases differ from {name} policy")
        cohorts[name] = rows
    return cohorts


def selected_rows(data, cohorts):
    records = {}
    for line in data.splitlines(keepends=True):
        record = json.loads(line)
        row = record["row_idx"]
        require(type(row) is int and row >= 0 and row not in records, f"Duplicate or invalid source index: {row}")
        records[row] = (line, record)
    wanted = set().union(*cohorts.values())
    require(set(records) == wanted,
            f"Cohort coverage mismatch: missing {sorted(wanted - records.keys())}, extra {sorted(records.keys() - wanted)}")
    require(len({rec["user_id"] for _, rec in records.values()}) == len(records), "Duplicate source users")
    return records


def replay_permutation(width, row, occurrence):
    """Use the recorded V2 SHA-256 draws and the lexicographic catalog."""
    choices = list(permutations(range(width)))
    limit = (2**256 // len(choices)) * len(choices)
    counter = 0
    while True:
        key = [PROTOCOL, 42, width, row, occurrence, counter]
        value = int(sha(canonical(key)), 16)
        if value < limit:
            index = value % len(choices)
            return index, choices[index]
        counter += 1


def check_final_row(row, records, predictions, index, token_ids, interaction):
    source = records[row][1]
    normal = predictions["normal"][row]
    require(interaction["row_idx"] == row and interaction["user_id"] == source["user_id"],
            f"Interaction source axis: {row}")
    items = interaction["items"]
    target = "".join(index[str(items[-1])])
    require(source["target"] == target, f"Archived target SID: {row}")
    raw = normal["input_token_ids"]
    mask = [1] * len(raw)
    positions = list(range(len(raw)))
    vocab = set(token_ids.values())
    history_mask = [token in vocab for token in raw]
    slots = [i for i, active in enumerate(history_mask) if active]
    history = [[token_ids[name] for name in index[str(item)]] for item in items[:-1][-20:]]
    require(len(history) == source["visible_history_length"] and len(slots) == 4 * len(history),
            f"Number of history groups: {row}")
    chunks = [slots[i:i + 4] for i in range(0, len(slots), 4)]
    for chunk, sid in zip(chunks, history, strict=True):
        require(chunk == list(range(chunk[0], chunk[0] + 4)) and [raw[i] for i in chunk] == sid,
                f"Contiguous SID boundary, group order or tokens: {row}")
    original_sha, mask_sha, history_sha, pos_sha = [sha(canonical(x)) for x in (raw, mask, history_mask, positions)]
    require((len(raw), original_sha, mask_sha) ==
            (source["encoded_length"], source["original_sha256"], source["attention_mask_sha256"]),
            f"Original tokens or mask disagree with archived row: {row}")
    require(set(source["conditions"]) == MODES.keys(), f"Archived condition coverage: {row}")

    checked = {}
    for mode, run in predictions.items():
        changed_ids = raw.copy()
        permutation_ids = []
        mode_fields = {}
        if mode != "normal":
            active = MODES[mode]
            mode_fields = dict(protocol=PROTOCOL, seed=42, identity_policy="allow_identity", active_positions=list(active))
            for j, (chunk, sid) in enumerate(zip(chunks, history, strict=True)):
                draw_id, perm = replay_permutation(len(active), row, j)
                permutation_ids.append(draw_id)
                for dst, src in enumerate(perm):
                    changed_ids[chunk[active[dst]]] = sid[active[src]]
        input_sha = sha(canonical(changed_ids))
        changed = changed_ids != raw
        comparison = dict(input_sha256=input_sha, input_changed=changed, permutation_ids=permutation_ids)
        if mode != "normal":
            require(comparison == source["conditions"][mode], f"Archived V2 transformation: {row}/{mode}")
        prediction = run[row]
        require((prediction["row_idx"], prediction["user_id"], str(prediction["target_item_id"]),
                 prediction["target"], prediction["prompt_id"], prediction["input_nonpadding_tokens"]) ==
                (row, source["user_id"], str(items[-1]), target, 0, len(raw)), f"Prediction labels/axis: {row}/{mode}")
        require(prediction["input_token_ids"] == changed_ids and prediction["original_callback_verified_all_tokens"],
                f"Prediction source token mismatch: {row}/{mode}")
        expected_trace = dict(row_idx=row, original_sha256=original_sha, attention_mask_sha256=mask_sha,
                              cpu_manifest_sha256=REPLAY_SHA, history_group_count=len(history),
                              history_sid_mask_sha256=history_sha, mode=mode, input_changed=changed,
                              shuffled_sha256=input_sha, permutation_ids=permutation_ids, **mode_fields,
                              actual_prefill=dict(input_sha256=input_sha, attention_mask_sha256=mask_sha,
                                                  history_sid_mask_sha256=history_sha, position_ids_sha256=pos_sha,
                                                  cache_length=0, beam_expansion=20))
        require(prediction["shuffle"] == expected_trace, f"Prediction trace mismatch: {row}/{mode}")
        beam = prediction["beam"]
        require((beam["actual_source_ids"], beam["actual_source_masks"], beam["actual_source_positions"]) ==
                ([changed_ids], [mask], [positions]), f"Actual encoder input mismatch: {row}/{mode}")
        checked[mode] = comparison
    return dict(row_idx=row, user_id=source["user_id"], target_item_id=str(items[-1]), target=target,
                encoded_length=len(raw), history_sid_group_positions=chunks, original_sha256=original_sha,
                attention_mask_sha256=mask_sha, history_sid_mask_sha256=history_sha, position_ids_sha256=pos_sha,
                conditions=checked)


def verify(core, rows_bytes, assignment_bytes, interactions):
    cohorts = cohorts_for(core, assignment_bytes)
    records = selected_rows(rows_bytes, cohorts)
    spec = load(core / SPEC)
    completion = load(core / COMPLETION)
    require(completion["spec_sha256"] == sha((core / SPEC).read_bytes()), "Generation completion spec identity")
    predictions = {}
    for mode in ("normal", *MODES):
        member = prediction_member(mode)
        data = (core / member).read_bytes()
        require(completion["files"][f"{mode}/predictions.rank0.jsonl"] == dict(bytes=len(data), sha256=sha(data)),
                f"Generation completion identity: {mode}")
        batch = [json.loads(line) for line in data.splitlines()]
        require([entry["row_idx"] for entry in batch] == cohorts["final"], f"Prediction assignment or order: {mode}")
        predictions[mode] = {entry["row_idx"]: entry for entry in batch}

    audit = load(core / AUDIT)
    require(audit["manifest_sha256"] == REPLAY_SHA and audit["protocol"] == PROTOCOL and audit["shuffle_seed"] == 42,
            "Archived V2 audit identity")
    require(sha(canonical(audit["token_ids"])) == spec["binding"]["training"]["tokenizer"]["token_to_id_sha256"],
            "V2 and generated SID token identity")
    catalog_bytes = (core / INDEX).read_bytes()
    assets = spec["binding"]["training"]["assets"]
    require((len(catalog_bytes), sha(catalog_bytes)) == (assets["index"]["bytes"], assets["index"]["sha256"]),
            "Beauty SID catalog differs from the preflight asset")
    require(interactions["source_sha256"] == assets["inter"]["sha256"], "Frozen interaction asset identity")
    index = json.loads(catalog_bytes)
    names = sorted({name for sid in index.values() for name in sid})
    require(audit["token_ids"] == {name: i + 32000 for i, name in enumerate(names)}, "Full V2 SID token mapping")
    require([x["row_idx"] for x in interactions["rows"]] == cohorts["final"], "Interaction extract final axis")
    checked = [check_final_row(row, records, predictions, index, audit["token_ids"], interaction)
               for row, interaction in zip(cohorts["final"], interactions["rows"], strict=True)]
    return dict(cohorts=cohorts, covered={name: list(rows) for name, rows in cohorts.items()},
                covered_union=sorted(records), row_original_line_sha256={str(r): sha(b) for r, (b, _) in records.items()},
                selected_rows_sha256=sha(rows_bytes), final_predictions_checked=sum(len(x) for x in predictions.values()),
                final_shuffle_inputs_checked=sum(len(x) for mode, x in predictions.items() if mode != "normal"),
                checked_final_users=checked)


def extract(args):
    core = args.core
    with zipfile.ZipFile(args.archive) as archive:
        manifest = json.loads(archive.read("MANIFEST.json"))
        originals = load(core / "evidence/material-origins.json")
        critical = [SPEC, GENERATION, COMPLETION, AUDIT, INDEX, POLICY, *NUMERICAL.values(),
                    *map(prediction_member, ("normal", *MODES))]
        for member in critical:
            entry = originals.get(member, {})
            logical = entry.get("original_logical_path", "references/data/v2/audit.json" if member == AUDIT else member)
            require((core / member).read_bytes() == archive_original(archive, manifest, logical),
                    f"Core member differs from archived original: {member}")
        replay = archive_original(archive, manifest, REPLAY)
        assignment = archive_original(archive, manifest, ASSIGNMENT)
        interactions = archive_original(archive, manifest, INTERACTIONS)
    require(sha(replay) == REPLAY_SHA, "Full historical V2 identity")
    if args.replay_source is not None:
        require(args.replay_source.read_bytes() == replay, "WSL replay differs from archived bytes")
    cohorts = cohorts_for(core, assignment)
    wanted = set().union(*cohorts.values())
    lines = replay.splitlines(keepends=True)
    inter = list(json.loads(interactions).items())
    require(len(lines) == len(inter) == 22363, "Original full Beauty V2 axes")
    selected = []
    for ordinal, line in enumerate(lines):
        record = json.loads(line)
        require(record["row_idx"] == ordinal and record["user_id"] == inter[ordinal][0],
                f"Original full Beauty replay/interactions axis disagreement: {ordinal}")
        if ordinal in wanted:
            selected.append(line)
    extracted_inter = dict(source_logical_path=INTERACTIONS, source_sha256=sha(interactions),
                           scope="Complete interaction values for final assignment users, in assignment order",
                           rows=[dict(row_idx=r, user_id=inter[r][0], items=inter[r][1]) for r in cohorts["final"]])
    selected_bytes = b"".join(selected)
    result = verify(core, selected_bytes, assignment, extracted_inter)
    old = (core / ROW_MEMBER).read_bytes()
    old_axis = [json.loads(line)["row_idx"] for line in old.splitlines()]
    try:
        selected_rows(old, cohorts)
    except ValueError as exc:
        require(str(exc).startswith("Cohort coverage mismatch:"), "Previous selection must fail on membership")
        old_error = str(exc)
    else:
        raise ValueError("Incorrect historical extraction unexpectedly passed")
    legacy = dict(member=ROW_MEMBER, bytes=len(old), sha256=sha(old), original_scope=originals[ROW_MEMBER]["scope"],
                  row_indices=old_axis, rows=len(old_axis), missing=sorted(wanted - set(old_axis)),
                  extra=sorted(set(old_axis) - wanted), rejected_with=old_error)
    require(len(old_axis) == len(selected), "Historical regression should have the same row count")
    origin = dict(kind="WHOLE_ORIGINAL_LINE_SELECTION", source_logical_path=REPLAY,
                  source_stored_as=manifest[REPLAY]["stored_as"], source_sha256=REPLAY_SHA,
                  source_bytes=len(replay), source_rows=len(lines), row_idx=result["covered_union"],
                  cohorts=cohorts, bytes=len(selected_bytes), sha256=sha(selected_bytes), stored_as=ROW_MEMBER,
                  scope="Byte-for-byte complete V2 JSONL records for the union of the actual final assignment, "
                        "numerical-policy calibration and numerical-policy heldout users, in original source order.")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / Path(ROW_MEMBER).name).write_bytes(selected_bytes)
    (args.output / "preflight_users.original.json").write_bytes(assignment)
    dump(args.output / "interactions.final.json", extracted_inter)
    dump(args.output / "material-origins.json", {ROW_MEMBER: origin})
    result.update(status="PASS", full_source=manifest[REPLAY], archive_logical_path=REPLAY,
                  source_matches_wsl=args.replay_source is not None, source_original_user_axis_checked=len(lines),
                  assignment_source={"logical_path": ASSIGNMENT, **manifest[ASSIGNMENT]},
                  historical_wrong_same_size_selection=legacy)
    dump(args.output / "coverage.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True, help="Extracted prior or replacement core package")
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare = subcommands.add_parser("extract", help="Use the prior core plus the original repair archive")
    prepare.add_argument("--archive", type=Path, required=True)
    prepare.add_argument("--replay-source", type=Path, help="Optional WSL original for independent byte comparison")
    prepare.add_argument("--output", type=Path, required=True)
    audit = subcommands.add_parser("verify", help="Use extracted evidence and the packaged original prediction bytes")
    audit.add_argument("--evidence", type=Path, default=HERE)
    audit.add_argument("--rows", type=Path, help="Default is the corrected member inside the core package")
    args = parser.parse_args()
    if args.command == "extract":
        result = extract(args)
    else:
        result = verify(args.core, (args.rows or (args.core / ROW_MEMBER)).read_bytes(),
                        (args.evidence / "preflight_users.original.json").read_bytes(),
                        load(args.evidence / "interactions.final.json"))
        baseline = load(args.evidence / "coverage.json")
        require(all(baseline[k] == v for k, v in result.items()), "V2 full-source extraction result drift")
    print(json.dumps(dict(status="PASS", cohorts=result["cohorts"], rows=len(result["covered_union"]),
                          checked_prediction_rows=result["final_predictions_checked"],
                          checked_shuffle_rows=result["final_shuffle_inputs_checked"],
                          selected_rows_sha256=result["selected_rows_sha256"],
                          old_rejection=result.get("historical_wrong_same_size_selection", {}).get("rejected_with")),
                     indent=2))


if __name__ == "__main__":
    main()
