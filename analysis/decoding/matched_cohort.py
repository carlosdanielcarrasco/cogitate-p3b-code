"""Match EEG and MEG participant summaries for the transfer analysis."""
import json
import numpy as np

TIMES=np.arange(-475,2000,50)
DIRECTIONS = ('target_to_relevant', 'relevant_to_target')

def read(path):
    return json.loads(path.read_text())


def pairing(eeg_dir,meg_dir,regional_dir):
    scalp={r["subject"].removeprefix("sub-"):r for r in map(read,sorted(eeg_dir.glob("sub-*.json")))}
    source={r["subject"]:r for r in map(read,sorted(meg_dir.glob("*.json"))) if r["matrices"]}
    regional={r["subject"]:r for r in map(read,sorted(regional_dir.glob("*.json"))) if r["regions"]}
    assert len(scalp)==95 and len(source)==87 and set(source)==set(regional)
    people=sorted(set(source)&set(scalp))
    estimates=np.stack([np.array([[scalp[person]["accuracy_matrices"][key] for key in DIRECTIONS]
                                 for person in people])[:,:,:50,:50],
                        np.array([source[person]["matrices"] for person in people])])
    assert estimates.shape==(2,len(people),2,50,50) and np.isfinite(estimates).all()
    return people,estimates,scalp,regional,sorted(set(source)-set(scalp))
