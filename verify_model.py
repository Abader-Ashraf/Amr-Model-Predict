"""Run on ANY machine:  python verify_model.py
Three checks, ALL must pass (exit code 0):
  1. dataset SHA-256 matches data/amr_frozen.sha256
  2. library versions match the ones the model was saved with (scikit-learn exact; numpy/pandas same major.minor; joblib same major)
  3. the model reproduces the golden predictions
A version mismatch is a FAILURE - it can never be reported as PASS."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
H = Path(__file__).parent
sys.path.insert(0, str(H))
from amr_core import NUM, CAT, verify_frozen_data, version_problems, runtime_versions  # noqa: E402  (also registers CalibratedModel for joblib)
import json

failed = []
try:
    print('1. dataset checksum OK:', verify_frozen_data(H / 'data')[:16], '...')
except RuntimeError as e:
    failed.append(str(e)); print('1. dataset checksum FAILED:', e)

meta = json.load(open(H / 'outputs' / 'model_meta.json'))
have = runtime_versions()
for lib in ('scikit-learn', 'pandas', 'numpy', 'joblib'):
    print(f'   {lib:13s} built with {meta["versions"].get(lib, "?"):8s} | here {have[lib]}')
bad = version_problems(meta)
if bad:
    failed += bad; print('2. library versions FAILED:\n   ' + '\n   '.join(bad))
else:
    print('2. library versions OK')

if not failed:                              # never load a model that was saved under incompatible versions
    model = joblib.load(H / 'outputs' / 'amr_unified_model.joblib')
    g = pd.read_csv(H / 'outputs' / 'golden_predictions.csv')
    diff = float(np.abs(model.predict_proba(g[NUM + CAT])[:, 1] - g['probability'].values).max())
    print('3. max |difference| vs golden predictions:', diff)
    if diff >= 1e-6:
        failed.append(f'golden predictions differ by {diff}')
else:
    print('3. golden predictions NOT checked (fix 1-2 first)')

print('FAIL - ' + '; '.join(failed) if failed else 'PASS - data, versions and predictions are all as expected')
sys.exit(1 if failed else 0)
