"""Manual sanity check: run the saved model on real isolates and compare with the lab result.
Usage:  python manual_check.py                -> 300 random isolates, overall + per-class summary
        python manual_check.py PDT000602076.1 -> one isolate (all its antibiotics)
"""
import json, sys
from pathlib import Path
import joblib, pandas as pd
from amr_core import NUM, CAT

H = Path(__file__).parent
model = joblib.load(H / "outputs" / "amr_unified_model.joblib")
meta = json.load(open(H / "outputs" / "model_meta.json"))
thr = meta["threshold"]
df = pd.read_csv(H / "data" / "amr_frozen.csv.gz", usecols=["target_acc"] + CAT + NUM + ["y"])

if len(sys.argv) > 1:
    d = df[df.target_acc == sys.argv[1]].copy()
    if d.empty:
        sys.exit("accession not found")
else:
    d = df.sample(300, random_state=1).copy()

d["p_resistant"] = model.predict_proba(d[CAT + NUM])[:, 1]
d["predicted"] = (d.p_resistant >= thr).astype(int)
d["lab"] = d.y
d["match"] = d.predicted == d.lab
cols = ["target_acc", "taxgroup_name", "antibiotic"] + NUM + ["lab", "p_resistant", "predicted", "match"]
print(d[cols].round(3).head(30).to_string(index=False))
print(f"\nthreshold = {thr:.4f}   rows = {len(d)}   agreement = {d.match.mean():.1%}")
if d.lab.nunique() > 1:
    print("resistant caught (recall):", f"{d[d.lab==1].predicted.mean():.1%}",
          "| susceptible correct:", f"{(d[d.lab==0].predicted==0).mean():.1%}")
print("NOTE: these isolates may be in the training data, so agreement here is optimistic;"
      " the honest numbers are in the About tab / VALIDATION_REPORT.md.")
