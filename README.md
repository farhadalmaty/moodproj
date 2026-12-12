# MoOD Endterm — Group 1: Multi-criteria adaptive model selection (lightweight route)

Team: Amanbayev Farhad, Aitbaeva Darina, Bekturgan Leila, Ardak Aruzhan (KBTU, 2026)

## Idea
A controller watches the **missing-feature rate** of each incoming batch (no labels).
If the rate is below `tau` it uses the fast new model (**MLPClassifier**); if it is at or above `tau`
it switches to the model that is most robust to missing values (**SVM**). The choice comes from the
multi-criteria score `S(m) = a*F1 + b*R + c*E` (all parts min-max normalised), with `a, b, c` and `tau`
fixed on validation data only.

## Data
- NASA MDP JM1, file `data/JM1.arff` (7,782 modules, 21 metrics, 21.5% defective)
- Source: https://github.com/klainfo/DefectData — `inst/extdata/terapromise/mccabe/JM1.arff`,
  commit `e65993d4bf3de34960a80cf1cc98c07224608789`, MIT license
- SHA-256: `d3afc565c5157d4f43249dc4e23d1e79ba77e11008c7ebe55c3846ea0ee890e0`
- Splits (stratified, seed 42): train 60% / validation-A 10% / validation-B 10% / test 20%

## How to run
```bash
pip install -r requirements.txt
python adaptive_selection.py      # experiment -> outputs/results.json, outputs/adaptation_log.jsonl
python make_figures.py            # figures -> outputs/*.png
python -m pytest -q test_checks.py  # 11 model tests
jupyter notebook endterm_group1.ipynb  # everything with outputs
```
Runtime: about 1 minute on a 2-core CPU. All settings are in `CONFIG` at the top of `adaptive_selection.py`.
Tested with the versions in `environment_versions.txt` (Python 3.13, scikit-learn 1.9.1).

## Files
| File | What it does |
| --- | --- |
| `adaptive_selection.py` | data loading, quality/leakage checks, splits, models, degradation, score table, weight/threshold selection, `AdaptiveController` (MAPE-K), replay experiments |
| `test_checks.py` | functional validity, inference performance, data quality, reproducibility |
| `make_figures.py` | Figure 1 (acceptance replay), Figure 2 (robustness on validation), Figure 3 (extended replay) |
| `endterm_group1.ipynb` | executed notebook (all results) |
| `code_walkthrough.ipynb` | step-by-step explanation of the code and main methods |
| `outputs/results.json` | all numbers used in the report |
| `outputs/adaptation_log.jsonl` | adaptation events: trigger, previous state, action, new state, outcome |

## Main result (acceptance stream clean, clean, 10%, 10%, clean, clean; 10 seeds)
| Policy | Macro F1 on 10% batches | ms per batch |
| --- | --- | --- |
| Fixed SVM | 0.620 | 32.9 |
| MLP alone | 0.575 | 1.2 |
| Adaptive controller | 0.620 | 11.6 |

Rule: test labels are used only for scoring after every choice is frozen.
