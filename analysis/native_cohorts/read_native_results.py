"""Load and verify modality-native sensor results against the submitted manifest."""
import json


def read_native_results(run):
    manifest = json.loads((run/"manifest.json").read_text())
    grouped = {"eeg": [], "meg": []}
    for index,unit in enumerate(manifest,1):
        path = run/"results"/f"{index:03d}_{unit['modality']}_{unit['subject']}.json"
        row = json.loads(path.read_text())
        if row["unit"] != unit:
            raise ValueError(f"Result does not match its indexed input: {path.name}")
        grouped[unit["modality"]].append(row)
    reference = grouped["eeg"][0]
    for field in ("time_ms","grid_ms","baseline_ms","window_ms","timing_sha256"):
        if any(row[field] != reference[field] for records in grouped.values() for row in records):
            raise ValueError(f"Mixed analysis definitions in native sensor results: {field}")
    for modality,records in grouped.items():
        keys = {(r["unit"]["subject"],r["unit"]["session"]) for r in records}
        if len(keys) != len(records):
            raise ValueError(f"Duplicate {modality} participants")
        regular = {r["analysis_sha256"] for r in records if not r.get("initial_partial_block_trials")}
        recovered = [r for r in records if r.get("initial_partial_block_trials")]
        if len(regular)!=1 or any((modality,r["unit"]["subject"])!=("meg","CA101") for r in recovered):
            raise ValueError(f"Unexpected {modality} analysis revisions")
    return grouped
