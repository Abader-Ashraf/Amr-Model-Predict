# Validation report - AMR unified model (HistGradientBoosting + isotonic calibration)

Everything below is produced by `amr_unified_model.ipynb` and stored in `outputs/model_meta.json`. Seed 42, data checksum `7458aef6...`.
**Not approved for clinical use. No external (other institution / country, e.g. Egypt) validation exists.**

## 1. Method
* **Data:** 251,559 records, 22,961 biosamples, 108 BioProjects, 40 valid (bacteria, antibiotic) pairs.
* **Main test set:** 20% of biosamples (50,318 records), chosen with a biosample-grouped split; touched once. Tuning (6 random configurations, grouped 3-fold CV, score = Average Precision), isotonic calibration and the threshold use the other 80% only.
* **Threshold:** one global threshold = highest-precision cut-off with recall >= 0.80 on out-of-fold training predictions -> **0.3656**. Reason: a missed resistant isolate costs more than a false alarm.
* **Confidence intervals:** group bootstrap, 500 resamples of whole `biosample_acc` groups (all antibiotic records of a sampled biosample kept).
* **Pair metrics:** per (bacteria, antibiotic) on the main test set. *Not Assessed* if < 100 test records or < 20 resistant or < 20 susceptible records. Result: all 40 pairs are assessed (smallest pair: 482 test records; fewest resistant records in a pair: 29).

## 2. Main test result (random isolate-grouped split)
| Metric | Value | 95% CI (group bootstrap) |
|---|---|---|
| Average Precision | 0.803 (chance 0.199) | 0.793 - 0.813 |
| ROC-AUC | 0.937 | 0.931 - 0.942 |
| Recall at 0.3656 | 0.800 | 0.790 - 0.813 |
| Precision at 0.3656 | 0.682 | 0.670 - 0.694 |

The AP interval is 0.020 wide with the group bootstrap vs 0.0145 with the old row-level bootstrap (the old one was too narrow).
Leakage check: with shuffled labels AP falls to 0.200 (chance 0.199).

## 3. Robustness - corrected (tuning, calibration and threshold inside the training part only)
| Validation | AUC | AP | Recall | Precision |
|---|---|---|---|---|
| Temporal: train <= 2018, test > 2018 once (146,175 / 105,384 records; no shared biosamples) | 0.906 (CI 0.902-0.911) | 0.706 (0.696-0.721) | 0.752 | 0.587 |
| New BioProjects, 5 held-out folds (mean) | 0.906 (worst fold 0.838, sd 0.042) | 0.722 | 0.812 | 0.573 |
| Same, adding context (source, host, country, epi) | temporal 0.886 / BioProject 0.889 | 0.664 / 0.686 | - | - |

* The earlier numbers were nearly the same (temporal 0.906 / 0.712, BioProject 0.907 / 0.735), so the tuning leak was small; the new numbers are the ones to quote.
* Adding context makes new-study and new-year results **worse**, so it is not used.
* BioProject folds are very uneven (fold 1 holds out one single BioProject of ~60,000 records; fold 5 is hardest: AUC 0.838, AP 0.519). Read the mean together with the worst fold.
* Recall drifts: the threshold learned on <= 2018 gives recall 0.75 on newer years instead of 0.80.
* In 2 BioProject folds, 14 test records each were removed because one biosample belongs to two BioProjects.

## 4. Per-pair results at the global threshold (main finding)
* Pair AUC ranges 0.73 - 0.99: **15 pairs High (>= 0.93), 12 Moderate (0.85-0.93), 13 Limited (< 0.85)** - this is what the app shows for the selected pair.
* **Recall at the global threshold is very uneven: 0.28 - 0.97, median 0.74; 10 of 40 pairs are below 0.60** (9 of them *E. coli*/Shigella, e.g. imipenem 0.28, amoxicillin-clavulanic acid 0.30, amikacin 0.31, ertapenem 0.32, piperacillin-tazobactam 0.33, meropenem 0.36). These are rare-resistance pairs (3-15% resistant). The overall "recall 0.80" does not hold for them.
* **Calibration per pair is good:** mean predicted probability matches the observed resistance rate; expected calibration error median 0.019, max 0.060. It is still an estimate for this dataset, not a guaranteed real-world frequency.

## 5. Threshold policy
The global threshold stays deployed. Pair-specific thresholds were only explored (pairs with >= 50 resistant and >= 50 susceptible training records: all 40; threshold stability by biosample bootstrap, sd <= 0.05: 39 of 40; unstable: Salmonella + chloramphenicol, sd 0.063).
They bring recall close to 0.80 (median 0.79, median distance from 0.80: 0.03 vs 0.12) **but precision collapses for rare-resistance pairs** (e.g. *E. coli* + imipenem: precision 0.33 -> 0.11, threshold 0.04). "Stable" here only means the threshold does not move in probability units, which is easy to satisfy when the threshold is tiny, so it is not proof of usefulness. **Not deployed.** Decision for the team: keep one global threshold and show per-pair recall to the user, or accept low precision for rare-resistance pairs.

## 6. Feature check: is `number_core_amr_genes` redundant?
| Feature set | AUC isolate-grouped | AUC new BioProject | AUC temporal | AP temporal |
|---|---|---|---|---|
| 1. all four (deployed) | 0.9397 | 0.9050 | 0.9042 | 0.7090 |
| 2. without core | 0.9373 | 0.9007 | 0.8997 | 0.6957 |
| 3. core + non-core + virulence + stress | 0.9401 | 0.9052 | 0.9047 | 0.7095 |

Dropping `core` costs at most 0.0045 AUC (0.013 AP); the non-overlapping split is equal to the deployed set. **Decision: keep all four features** (the difference is small but consistent). Permutation importance on the test set ranks `core` first (AP drop 0.47), then antibiotic (0.42), virulence (0.09), stress (0.07), total AMR (0.03), species (0.03). Not tested: removing `number_amr_genes` instead of `core`. (The handover's experiments 2 and 3 describe the same feature set if read literally, so experiment 3 uses the non-overlapping decomposition.)

## 7. Known limits / not done
* No external or Egyptian validation; data mostly USA/Canada.
* No automatic AMRFinderPlus-report parser and no real report example (none was available).
* Pair metrics come from a 20% test split (482 - 2,000 records per pair), so small pairs have wide uncertainty.
* The deployed model is refit on all data with the same recipe; the reported metrics describe the train-only version.
* The Streamlit UI was smoke-tested with a stand-in for streamlit (logic runs, checksum/version stop works) but not rendered in a browser here; a Docker image was not built.
