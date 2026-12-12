"""Shared pieces for the AMR project (notebook + app + verification).

Kept in a real module (not inside the notebook) so a saved model can be
loaded on ANY machine:  joblib looks for `amr_core.CalibratedModel`.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUM = ['number_amr_genes', 'number_core_amr_genes', 'number_virulence_genes', 'number_stress_genes']
CAT = ['antibiotic', 'taxgroup_name']                       # taxgroup_name = bacterial species group
CONTEXT = ['isolation_source', 'host', 'country', 'epi_type']  # only used in the ablation study
SEED = 42

HGB_DEFAULT = dict(max_depth=6, learning_rate=0.08, max_iter=250, min_samples_leaf=20,
                   l2_regularization=0.0, class_weight='balanced')

# A (species, antibiotic) pair is only "assessed" if its test subset is big enough and has both classes.
PAIR_MIN_N = 100          # at least this many test records
PAIR_MIN_PER_CLASS = 20   # at least this many resistant AND this many susceptible records


def make_pipeline(kind, num, cat, seed=SEED, **params):
    """kind = 'hgb' (gradient boosting) or 'lr' (logistic regression)."""
    if kind == 'lr':
        pre = ColumnTransformer([
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat),
            ('num', StandardScaler(), num)])
        model = LogisticRegression(max_iter=2000, class_weight='balanced')
    else:
        pre = ColumnTransformer([
            ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), cat)],
            remainder='passthrough')                       # categorical columns first, numeric after
        p = {**HGB_DEFAULT, **params}
        model = HistGradientBoostingClassifier(
            categorical_features=list(range(len(cat))) if cat else None,
            random_state=seed, **p)
    return Pipeline([('pre', pre), ('model', model)])


class CalibratedModel:
    """base pipeline + isotonic calibration -> predict_proba means what it says."""

    def __init__(self, base, iso):
        self.base, self.iso = base, iso

    def predict_proba(self, X):
        raw = self.base.predict_proba(X)[:, 1]
        p = np.clip(self.iso.predict(raw), 0.0, 1.0)
        return np.column_stack([1 - p, p])


# ------------------------------------------------------------------ dataset checksum (Priority 5)
def sha256_of_gz(path):
    """SHA-256 of the *uncompressed* content of a .gz file (stable across gzip settings)."""
    h = hashlib.sha256()
    with gzip.open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_data(data_dir, expected=None):
    """Raise RuntimeError unless data/amr_frozen.csv.gz matches its stored SHA-256.
    `expected` overrides the value in data/amr_frozen.sha256. Returns the checksum."""
    data_dir = Path(data_dir)
    f, sha_file = data_dir / 'amr_frozen.csv.gz', data_dir / 'amr_frozen.sha256'
    if not f.exists():
        raise RuntimeError(f'Dataset missing: {f}')
    if expected is None:
        if not sha_file.exists():
            raise RuntimeError(f'Checksum file missing: {sha_file}')
        expected = sha_file.read_text().strip()
    got = sha256_of_gz(f)
    if got != expected:
        raise RuntimeError(f'Dataset checksum mismatch for {f.name}: expected {expected[:16]}..., got {got[:16]}... '
                           '(the data differs from the version the model was built on)')
    return got


# ------------------------------------------------------------------ runtime versions (Priority 5)
def _ver(v):
    return [int(x) if x.isdigit() else x for x in str(v).split('+')[0].split('.')]


def runtime_versions():
    import sklearn, joblib, platform  # noqa: E401
    return {'python': platform.python_version(), 'scikit-learn': sklearn.__version__, 'pandas': pd.__version__,
            'numpy': np.__version__, 'joblib': joblib.__version__}


# how strictly each package must match the version the model was saved with
VERSION_RULES = {'scikit-learn': 3, 'numpy': 2, 'pandas': 2, 'joblib': 1}   # number of leading version parts that must match


def version_problems(meta):
    """List of human-readable version mismatches between this machine and the saved model."""
    have, bad = runtime_versions(), []
    for lib, parts in VERSION_RULES.items():
        want = meta['versions'].get(lib)
        if want is None:
            bad.append(f'{lib}: model metadata has no version')
        elif _ver(want)[:parts] != _ver(have[lib])[:parts]:
            bad.append(f'{lib}: model built with {want}, this machine has {have[lib]}')
    return bad


def check_runtime(meta, strict=True):
    """Raise RuntimeError on any version mismatch (default). strict=False only returns the problems."""
    bad = version_problems(meta)
    if bad and strict:
        raise RuntimeError('Incompatible library versions - install the versions in requirements.txt:\n  ' + '\n  '.join(bad))
    return bad


def load_model(root, strict=True):
    """Check versions FIRST, then load the saved model + metadata. Returns (model, meta)."""
    import joblib
    root = Path(root)
    meta = json.load(open(root / 'outputs' / 'model_meta.json'))
    check_runtime(meta, strict=strict)
    return joblib.load(root / 'outputs' / 'amr_unified_model.joblib'), meta


def app_strict():
    """The app is strict unless AMR_ALLOW_VERSION_MISMATCH=1 is set on purpose."""
    return os.environ.get('AMR_ALLOW_VERSION_MISMATCH', '') != '1'


# ------------------------------------------------------------------ input validation (section 6C)
def validate_inputs(vals, gene_ranges):
    """Return a list of error messages (empty list = inputs are acceptable)."""
    errs = []
    for c in NUM:
        v = vals.get(c)
        if v is None or not np.isfinite(v):
            errs.append(f'{c} is missing'); continue
        if float(v) != int(v):
            errs.append(f'{c} must be a whole number')
        if v < 0:
            errs.append(f'{c} cannot be negative')
        if v > max(gene_ranges[c][2] * 2, 50):
            errs.append(f'{c}={v} is impossible (more than twice the largest value ever seen)')
    if not errs and vals['number_core_amr_genes'] > vals['number_amr_genes']:
        errs.append('number_core_amr_genes cannot be higher than number_amr_genes')
    return errs


# ------------------------------------------------------------------ metrics
def recall_precision(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    pos, called = int((y == 1).sum()), int((pred == 1).sum())
    return (tp / pos if pos else np.nan), (tp / called if called else np.nan)


def group_bootstrap_ci(groups, y, p, pred, n_boot=500, seed=SEED, alpha=0.05):
    """95% CI for AP / ROC-AUC / Recall / Precision by resampling WHOLE biosamples (groups),
    keeping every antibiotic record of a sampled biosample. Returns {metric: (point, lo, hi)}."""
    groups, y, p, pred = map(np.asarray, (groups, y, p, pred))
    codes, _ = pd.factorize(groups)
    order = np.argsort(codes, kind='stable')
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    members = np.split(order, bounds)
    rng = np.random.default_rng(seed)
    names = ['AP', 'ROC_AUC', 'recall', 'precision']

    def metrics(idx):
        yy = y[idx]
        if yy.min() == yy.max():
            return None
        r, pr = recall_precision(yy, pred[idx])
        return [average_precision_score(yy, p[idx]), roc_auc_score(yy, p[idx]), r, pr]

    point = metrics(np.arange(len(y)))
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        m = metrics(np.concatenate([members[i] for i in pick]))
        if m is not None:
            boots.append(m)
    boots = np.array(boots)
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return {n: (float(point[k]), float(lo[k]), float(hi[k])) for k, n in enumerate(names)}


def _ece(y, p, bins=5):
    try:
        b = pd.qcut(p, bins, duplicates='drop')
    except ValueError:
        return float('nan')
    d = pd.DataFrame({'y': y, 'p': p, 'b': b}).groupby('b', observed=True).agg(y=('y', 'mean'), p=('p', 'mean'), n=('y', 'size'))
    return float((d['n'] * (d['y'] - d['p']).abs()).sum() / d['n'].sum())


def pair_metrics(te):
    """te needs columns taxgroup_name, antibiotic, y, p (probability), pred (0/1).
    One record per (taxgroup_name, antibiotic). Too small / one-class subsets -> status 'Not Assessed'."""
    rows = []
    for (tax, abx), g in te.groupby(['taxgroup_name', 'antibiotic']):
        y, p, pred = g['y'].values, g['p'].values, g['pred'].values
        n, pos = len(g), int(y.sum())
        rec = {'taxgroup_name': tax, 'antibiotic': abx, 'n_test': n, 'n_resistant': pos,
               'prevalence': round(pos / n, 4), 'status': 'Assessed',
               'ROC_AUC': None, 'AP': None, 'recall': None, 'precision': None,
               'FP': None, 'FN': None, 'mean_predicted': None, 'brier': None, 'ece': None}
        if n < PAIR_MIN_N or pos < PAIR_MIN_PER_CLASS or (n - pos) < PAIR_MIN_PER_CLASS:
            rec['status'] = 'Not Assessed'
        else:
            r, pr = recall_precision(y, pred)
            rec.update({'ROC_AUC': round(roc_auc_score(y, p), 4), 'AP': round(average_precision_score(y, p), 4),
                        'recall': round(r, 4), 'precision': None if np.isnan(pr) else round(pr, 4),
                        'FP': int(((pred == 1) & (y == 0)).sum()), 'FN': int(((pred == 0) & (y == 1)).sum()),
                        'mean_predicted': round(float(p.mean()), 4), 'brier': round(brier_score_loss(y, p), 4),
                        'ece': round(_ece(y, p), 4)})
        rows.append(rec)
    return rows


def threshold_for_recall(y, p, target=0.80):
    """Highest-precision threshold that still reaches Recall >= target (the project's threshold rule)."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= target)[0]
    if len(ok) == 0:
        return float(thr[0])
    return float(thr[ok[np.argmax(prec[ok])]])


# ------------------------------------------------------------------ reliability shown in the app (Priority 4)
def reliability_tier(auc):
    if auc is None:
        return 'Not assessed'
    return 'High' if auc >= 0.93 else 'Moderate' if auc >= 0.85 else 'Limited'


def pair_reliability(meta, taxgroup, antibiotic):
    """Reliability for EXACTLY this (taxgroup, antibiotic). Never falls back to an antibiotic-only AUC."""
    for r in meta.get('pair_metrics_test', []):
        if r['taxgroup_name'] == taxgroup and r['antibiotic'] == antibiotic:
            if r['status'] != 'Assessed' or r['ROC_AUC'] is None:
                return {'tier': 'Not assessed', 'auc': None, 'n_test': r['n_test'], 'record': r}
            return {'tier': reliability_tier(r['ROC_AUC']), 'auc': r['ROC_AUC'], 'n_test': r['n_test'], 'record': r}
    return {'tier': 'Not assessed', 'auc': None, 'n_test': None, 'record': None}
