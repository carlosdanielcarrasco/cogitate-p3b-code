"""Record the paired EEG/MEG cohort common to all main panels in Figures 1 and 2."""
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent
    audit=json.loads((root/"WYNTON_AUDIT_20261206.json").read_text())["MEEG"]
    run=root/"figure2/wynton_p3b_figure2.vc3PCE"
    units=json.loads((run/"manifest.json").read_text())
    records={}
    hashes=set()
    for i,unit in enumerate(units,1):
        if "eeg" not in unit:
            continue
        row=json.loads((run/"results"/f"{i:03d}_{unit['subject']}.json").read_text())
        if row["unit"]!=unit:
            raise ValueError("Figure 2 manifest mismatch")
        key=f"{unit['subject']}/{unit['session']}"
        records[key]=row["result"]
        hashes.add(row["analysis_sha256"])
    if len(hashes)!=1:
        raise ValueError("Expected one frozen Figure 2 revision")
    included,excluded=[],{}
    for key,entry in sorted(audit.items()):
        if "verified_paired" not in entry:
            continue
        row=records[key]
        reasons=[]
        if "selected_meg_source" not in entry:
            reasons.append("No selected MEG source reconstruction")
        if row["meg"]["main"] is None:
            reasons.append("Figure 2 two-way held-out MEG contrast unavailable")
        if row["eeg"]["main"] is None or row["eeg"]["exact"] is None:
            reasons.append("Figure 2 EEG identity adjustment or exact-match sensitivity unavailable")
        if reasons:
            excluded[key]=reasons
        else:
            included.append(key.split("/"))
    if len(included)!=88 or len(excluded)!=7:
        raise ValueError("Unexpected common-cohort counts")
    output={"participants":included,"n":len(included),"n_sensor_paired":len(included)+len(excluded),
            "excluded_from_sensor_pairs":excluded,"source_audit":"WYNTON_AUDIT_20261206.json",
            "figure2_run":str(run.relative_to(root)),"figure2_analysis_sha256":hashes.pop()}
    (root/"FIGURES_1_2_MEEG_COHORT.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
