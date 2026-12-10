"""Descriptive, cross-fitted condition ERPs for the Figure 1 overview."""
import argparse
import json
from pathlib import Path

import numpy as np

from amplitude_windows import half_max_window, interval_mean
from audit_support import read_json,read_table,truth

ROLES=("relevant target","relevant non-target","irrelevant")


def participant(record, path, names_to_regions, region="Parietal", per_contact=False):
    name=record["subject"]
    lookup=[key for key,anatomy in names_to_regions.items() if region is None or anatomy==region]
    if not lookup:
        return None
    folder=path/name
    table=read_table(folder/"trials.csv")
    roles=np.array([row["condition"].lower() for row in table])
    correct=np.array([truth(row["correct"]) for row in table])
    parity=np.array([int(row["run"])%2 for row in table])
    with np.load(folder/"voltage_200hz.npz",allow_pickle=False) as d:
        ids={str(channel):i for i,channel in enumerate(d["names"]) if d["historical_contact_eligible"][i]}
        voltage=d["voltage_uv"]
        mask=d["mask"]&d["event_valid"]&correct
        time=np.rint(d["time_s"]*1000).astype(int)
    early=(time>=-200)&(time<=0)
    late=(time>=250)&(time<750)
    wanted=(time>=-500)&(time<=2000)
    signals=[]
    retained=[]
    for channel in lookup:
        i=ids[channel]
        waveform=voltage[i]-voltage[i][:,early].mean(axis=-1,keepdims=True)
        clean=mask[i]&np.isfinite(waveform).all(axis=-1)
        averages=[]
        for fold in (0,1):
            run=clean&(parity==fold)
            members=[run&(roles==role) for role in ROLES]
            if min(member.sum() for member in members)<5:
                break
            averages.append(np.stack([waveform[member].mean(axis=0) for member in members]))
        if len(averages)!=2:
            continue
        signs=[np.sign((avg[0,late]-avg[2,late]).mean()) or 1 for avg in averages]
        signals.append((signs[0]*averages[1][:,wanted]+signs[1]*averages[0][:,wanted])/2)
        retained.append(channel)
    if not signals:
        return None
    return dict(subject=name,contacts=retained,time_ms=time[wanted].tolist(),
                waveforms_uV=(np.stack(signals) if per_contact else np.mean(signals,axis=0)).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ieeg",type=Path,required=True)
    p.add_argument("--cortical-contacts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--region", choices=("Parietal", "Cortical"), default="Parietal")
    p.add_argument("--spatial-out", type=Path,
                   help="write contact estimates over the half-maximum window of the cortical mean")
    a = p.parse_args()
    if a.spatial_out and a.region != "Cortical":
        p.error("--spatial-out requires --region Cortical")
    region = None if a.region == "Cortical" else a.region
    manifest = read_json(a.ieeg / "COHORT_COMPLETE.json")
    eligible = read_json(a.cortical_contacts)["contacts"]
    selected, contact_signals = [], {}
    for record in manifest["subjects"]:
        lookup = eligible.get(record["subject"], {})
        sample = participant(record, a.ieeg, lookup, region, per_contact=bool(a.spatial_out))
        if sample is None:
            continue
        if a.spatial_out:
            waves = np.asarray(sample["waveforms_uV"])
            contact_signals[record["subject"]] = waves
            sample["waveforms_uV"] = waves.mean(axis=0).tolist()
        selected.append(sample)
    if not selected or not all(row["time_ms"] == selected[0]["time_ms"] for row in selected):
        raise ValueError("Unexpected time grids")
    result = {"participants": selected, "roles": list(ROLES), "baseline_ms": [-200,0],
              "polarity_window_ms": [250,750], "region": a.region}
    if a.spatial_out:
        time = np.asarray(selected[0]["time_ms"])
        waves = np.asarray([row["waveforms_uV"] for row in selected])
        bounds = half_max_window(time, waves[:,0] - waves[:,2])["window_ms"]
        subjects = {}
        for row in selected:
            means = interval_mean(time, contact_signals[row["subject"]], bounds)
            subjects[row["subject"]] = dict(zip(row["contacts"], (means[:,:2]-means[:,2:3]).tolist()))
        with a.spatial_out.open("x") as stream:
            json.dump(dict(window_ms=bounds, subjects=subjects), stream, allow_nan=False)
    with a.out.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    print(len(selected), "participants", sum(len(row["contacts"]) for row in selected), "contacts")


if __name__=="__main__":
    main()
