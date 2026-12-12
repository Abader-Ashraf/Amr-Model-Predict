# AMR Resistance Predictor
https://amr-model-predict.streamlit.app/
Early estimate of the probability that a bacterial isolate resists an antibiotic, from 4 genome gene counts. One calibrated model (HistGradientBoosting + isotonic calibration) for **3 bacteria groups, 25 antibiotics, 40 valid pairs**, trained on 251,559 public laboratory tests (NCBI Pathogen Detection; mostly USA/Canada). Streamlit app with a per-pair reliability indicator.

| Held-out test | ROC-AUC | Recall | Precision |
|---|---|---|---|
| Random group split | 0.937 | 0.80 | 0.68 |
| Newer years (train <= 2018, test > 2018) | 0.906 | 0.75 | 0.59 |
| New BioProjects (5 folds) | 0.906 | 0.81 | 0.57 |

Some pairs are weak (for example E. coli + imipenem, recall about 0.28); the app warns about them. Not externally validated in Egypt. See `VALIDATION_REPORT.md`.

## Quick start
```
pip install -r requirements.txt
python verify_model.py      # must print PASS
streamlit run app.py
```
Windows: double-click `run_app.bat`. To re-run the notebook: `pip install -r requirements-dev.txt`.

## Deploy (Streamlit Community Cloud)
Push this folder to GitHub, then on share.streamlit.io create an app with main file `app.py`, and in *Advanced settings* choose **Python 3.13**. If the page looks different from your local run, pin the exact `streamlit==` version in `requirements.txt`.

---

# AMR Unified Predictor / موديل واحد شامل لمقاومة المضادات

One model: (bacteria group + antibiotic + 4 gene counts) -> probability of resistance. 25 antibiotics, 3 bacteria groups, 40 valid pairs.
**Status: development and validation - research/education tool, NOT approved for clinical use. It never replaces laboratory susceptibility testing.**

## Run on any machine / تشغيل على أي جهاز
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python verify_model.py                    # must print PASS (data checksum + library versions + golden predictions)
streamlit run app.py                      # the app  (run from this folder so .streamlit/config.toml is used)
# Windows: just double-click run_app.bat (creates .venv + installs on first run, runs verify_model.py, opens the app)
pip install -r requirements-dev.txt && jupyter notebook amr_unified_model.ipynb  # whole analysis, from the frozen data (~15 min)
```
`verify_model.py` and the app **stop with a clear error** if the dataset checksum differs or scikit-learn / numpy / pandas / joblib
are not the versions in `requirements.txt`. (Emergency override for the app only: set `AMR_ALLOW_VERSION_MISMATCH=1`.)

## What is in this folder / إيه الملفات دي
| File | Why it exists |
|---|---|
| `app.py` | Streamlit app (UI + prediction + per-pair reliability). |
| `amr_core.py` | Shared code: model class, SHA-256 + version checks, input validation, group bootstrap, per-pair metrics. Needed by the model file, so it must stay. |
| `amr_unified_model.ipynb` | The full analysis: training, corrected validation, per-pair metrics, experiments, saving. |
| `verify_model.py` | One-command safety check (see above). |
| `requirements.txt` / `requirements-dev.txt` | Pinned runtime libraries / extra libraries for the notebook. |
| `VALIDATION_REPORT.md` | Final validation method and numbers. |
| `data/amr_frozen.csv.gz`, `data/amr_frozen.sha256` | The prepared dataset (251,559 rows) and its checksum. The raw tables are **not** needed unless you rebuild this file. |
| `outputs/amr_unified_model.joblib` | The saved model. |
| `outputs/model_meta.json` | Threshold, metrics, **per-pair metrics**, gene ranges, library versions, data checksum. The app reads it. |
| `outputs/golden_predictions.csv` | 60 reference predictions used by `verify_model.py`. |
| `outputs/evaluation_plots.png` | One figure: precision-recall, calibration, AUC per pair, feature importance. |
| `.streamlit/config.toml` | App colour theme only (the app also has a light/dark toggle). |
| `run_app.bat` | Windows double-click launcher: sets up `.venv` on first run, runs `verify_model.py`, then starts the app. |

## User guide: the 4 inputs / دليل المدخلات
The model needs four **whole-number gene counts** from a bacterial genome annotation (they are not something a person can read off a lab report):

| Input | Meaning | Typical (99th pct) / max in data |
|---|---|---|
| `number_amr_genes` | all resistance genes found | 23 / 52 |
| `number_core_amr_genes` | the well-established subset of those (**never above the total**) | 20 / 46 |
| `number_virulence_genes` | genes that help cause disease | 49 / 57 |
| `number_stress_genes` | genes for surviving disinfectants, metals, heat, acid | 29 / 40 |

**Where the numbers come from:** the gene lists produced by NCBI **AMRFinderPlus** (or shown on NCBI Pathogen Detection for public isolates); count the genes of each type. Ask whoever ran the sequencing/bioinformatics if unsure.
**Not yet done:** an automatic converter from a raw AMRFinderPlus report to these four numbers, and a real report example - no such report was available when this version was built, so counting is manual and unverified by this project.

**Input rules the app enforces:** whole numbers, not negative, `core <= total`, nothing above twice the largest value ever seen (above the largest seen = warning).

**Example isolates (real rows of the dataset):**

| Isolate | Bacteria | genes: total / core / virulence / stress | Lab result for the antibiotic |
|---|---|---|---|
| PDT000138056.2 | Salmonella enterica | 2 / 0 / 33 / 3 | tetracycline: susceptible |
| PDT000682683.1 | Salmonella enterica | 11 / 9 / 29 / 12 | tetracycline: resistant |
| PDT002693004.1 | E. coli / Shigella | 9 / 6 / 0 / 11 | ciprofloxacin: susceptible |
| PDT002136307.1 | E. coli / Shigella | 19 / 16 / 13 / 3 | ciprofloxacin: resistant |

(These isolates were in the training data, so they demonstrate the app; they are not an accuracy test.)

**Reading the result:** the percentage is the estimated probability of resistance; red/green is decided by one global threshold (0.3656, chosen so about 80% of truly resistant isolates are caught overall). **Reliability (High / Moderate / Limited / Not assessed) is for the exact bacteria + antibiotic you picked.** Important: at that global threshold, recall differs a lot between pairs (see `VALIDATION_REPORT.md`) - for rare-resistance pairs (e.g. *E. coli* + carbapenems, amikacin) many resistant isolates are missed, so "likely susceptible" is weak evidence there.

## Limits
Data are mostly USA/Canada (patients, farm animals, food). Not externally validated in Egypt or any other setting. 3 bacteria groups, 25 antibiotics only.
