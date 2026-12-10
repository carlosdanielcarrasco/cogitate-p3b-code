"""Apply the frozen single-trial EEG transfer estimator to one staged participant."""
import json
from pathlib import Path
import sys
from eeg_role_transfer import run_subject

root = Path(sys.argv[1])
unit = json.loads((root / "manifest.json").read_text())[int(sys.argv[2]) - 1]
result = run_subject(unit["path"], 1, 2, True)
output = root / "results" / f"sub-{unit['subject']}.json"
tmp = output.with_suffix(".partial")
tmp.write_text(json.dumps(result, allow_nan=False))
tmp.replace(output)
