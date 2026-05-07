# Early Prediction of Student Dropout in Online Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/ismaildcan/early-dropout-prediction-mooccube)

Reproducibility repository for the master's thesis
**“Early Prediction of Student Dropout in Online Learning Using Behavioural
Engagement Data and Explainable Machine Learning”** by **İsmail Demircan**
(MSc Data Science, University of Europe for Applied Sciences, 2026).

The work studies whether student dropout in MOOCs can be predicted from the
first few weeks of behavioural engagement, and which features drive those
predictions. Models are trained per evaluation window (W1–W4 and WF) on the
public **MOOCCube** subset, and explained with SHAP and counterfactuals.

---

## Headline results

Performance on the W4 (first four weeks) holdout, 5-fold stratified CV,
259,625 (user, course) pairs · 90% dropout / 10% non-dropout:

| Model | AUC | F1 | Balanced Acc. | Cohen's κ |
|-------|-----:|-----:|-----:|-----:|
| Logistic Regression | 0.802 ± 0.005 | 0.925 ± 0.001 | 0.782 ± 0.003 | 0.438 ± 0.003 |
| XGBoost             | **0.855 ± 0.003** | **0.956 ± 0.001** | 0.713 ± 0.005 | **0.490 ± 0.008** |

XGBoost reaches AUC ≥ 0.78 already at **W1** and crosses 0.85 by W4, four
weeks before course end. The final-window (WF) AUC of 0.962 establishes the
upper bound on what behaviour alone explains.

Top SHAP features (W4): `num_sessions`, `avg_session_seconds`,
`total_watch_seconds`, `num_unique_videos`, `active_days_std`. Lower
engagement and more variable activity are the dominant risk signals.

Full numbers in [`tables/`](tables/) and figures in [`figures/`](figures/).

---

## Repository layout

```
.
├── _lib.py                 shared preprocessing + modelling helpers
├── notebooks/              one notebook per analysis step
│   ├── 00_preprocessing.ipynb       raw JSON → cached parquet (run once)
│   ├── 01_RQ1_early_prediction.ipynb     RQ1: per-window LR + XGB performance
│   ├── 02_RQ2_shap_importance.ipynb      RQ2: SHAP global feature importance
│   ├── 03_RQ3_lr_vs_xgboost.ipynb        RQ3: linear vs. tree-based comparison
│   ├── 04_RQ4_earliest_reliable.ipynb    RQ4: earliest window meeting AUC/F1 thresholds
│   ├── 05_RQ5_global_individual_shap.ipynb RQ5: global vs. per-student explanations
│   ├── 06_RQ6_imputation.ipynb           RQ6: robustness to missing data
│   └── 07_RQ7_counterfactuals.ipynb      RQ7: actionable counterfactuals
├── scripts/
│   └── download_data.py    fetch Kaggle companion dataset into cache/
├── cache/                  parquet feature cache (committed); .pkl model
│                           artefacts published as GitHub Release assets
├── figures/                14 publication-ready PDFs used in the thesis
├── tables/                 11 result CSVs used in the thesis
├── requirements.txt
├── LICENSE                 MIT
└── README.md               this file
```

---

## Reproducing the results

### 1. Get the data

There are two paths depending on what you want to reproduce.

**Path A — Modelling only (recommended, fastest).** The companion Kaggle
dataset already contains the curated MOOCCube subset *and* the engineered
parquet cache (~2.1 GB total, but the parquet alone is only ~57 MB):

```bash
python scripts/download_data.py
```

This calls [`kagglehub`](https://github.com/Kaggle/kagglehub) to fetch
[`ismaildcan/early-dropout-prediction-mooccube`](https://www.kaggle.com/datasets/ismaildcan/early-dropout-prediction-mooccube)
and copies the four parquet files into `cache/`. You can then run any
RQ notebook directly without rebuilding from raw JSON.

**Path B — Rebuild from raw MOOCCube.** If you want to verify or modify
the preprocessing, get the original ~4 GB MOOCCube corpus:

> MOOCCube: <https://github.com/thukg/MOOCCube> (license: CC0-1.0)

This thesis uses a five-file subset of MOOCCube: `user_video_act.json`
(1.6 GB), `user.json`, `course.json`, `user-course.json`, `video.json`.
Place them under a folder named `MOOCCube_subset/` next to this repo, or
edit `DATA_DIR` in `_lib.py`. Then run `notebooks/00_preprocessing.ipynb`
to rebuild `cache/`. The same five-file subset is also bundled in the
Kaggle dataset above.

### 2. Install dependencies

```bash
git clone https://github.com/<your-username>/early-dropout-prediction-thesis.git
cd early-dropout-prediction-thesis
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.10 on macOS (M-series, 16 GB RAM).

### 3. Run

Open the notebooks in order:

```bash
jupyter lab notebooks/
```

* `00_preprocessing.ipynb` — only needed if you want to rebuild the cache
  from raw JSON (≈10–20 min). Otherwise skip.
* `01_…` to `07_…` — each is **standalone** and reads from `cache/`. They
  write figures to `figures/` and tables to `tables/`.

If `cache/` is empty, an RQ notebook will rebuild it automatically by
calling `lib.build_or_load_features()` — which in turn requires the raw
data from step 1.

---

## Methodology in one paragraph

The 1.6 GB activity log is streamed line-by-line and deduplicated by
`(user_id, core_course_id, video_id)`, keeping the earliest start time per
triple. Events are assigned a course-relative week using each student's
enrolment time, aggregated to one row per `(user, core, week)`, and rolled
into five evaluation windows (**W1–W4**, plus the full-course **WF**). The
sample is restricted to courses spanning ≥ 4 active weeks so W4 is
meaningful. The dropout label is **`completion_ratio < 0.5`**, where
`completion_ratio = (videos with ≥50% progress) / course videos`. Models
are evaluated with stratified 5-fold cross-validation; because the class
distribution is ~90/10, headline metrics include **balanced accuracy** and
**Cohen's κ** alongside AUC and F1.

---

## Design choices (locked in)

| Choice         | Value                              | Rationale                                             |
|----------------|------------------------------------|-------------------------------------------------------|
| Dropout label  | `completion_ratio < 0.5`           | No explicit completion signal in MOOCCube             |
| Sample filter  | core must span ≥ 4 active weeks    | Required for W4 to be meaningful                      |
| Sampling       | All eligible (user, course) pairs  | Full statistical power; preprocessing is one-off      |
| Dedup key      | `(user_id, core_id, video_id)`     | Per the MOOCCube documentation                        |
| CV             | 5-fold stratified                  | Class imbalance ≈ 90/10                               |

---

## Citation

If you use this code or the derived feature cache, please cite the thesis:

```bibtex
@mastersthesis{demircan2026dropout,
  author  = {Demircan, {\.I}smail},
  title   = {Early Prediction of Student Dropout in Online Learning Using
             Behavioural Engagement Data and Explainable Machine Learning},
  school  = {University of Europe for Applied Sciences},
  year    = {2026},
  type    = {{MSc} thesis, Data Science}
}
```

The companion Kaggle dataset (curated subset + engineered features):

```bibtex
@misc{demircan2026mooccubedataset,
  author       = {Demircan, {\.I}smail},
  title        = {Early Dropout Prediction: {MOOCC}ube Subset (Kaggle dataset)},
  year         = {2026},
  publisher    = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/datasets/ismaildcan/early-dropout-prediction-mooccube}}
}
```

The underlying source corpus:

```bibtex
@inproceedings{yu2020mooccube,
  title     = {{MOOCC}ube: A Large-scale Data Repository for {NLP} Applications in {MOOC}s},
  author    = {Yu, Jifan and Luo, Gan and Xiao, Tong and Zhong, Qingyang and
               Wang, Yuquan and Feng, Wenzheng and Luo, Junyi and Wang, Chenyu and
               Hou, Lei and Li, Juanzi and Liu, Zhiyuan and Tang, Jie},
  booktitle = {Proceedings of the 58th Annual Meeting of the Association for
               Computational Linguistics},
  year      = {2020}
}
```

---

## License

- **Code and result artefacts in this repository**: [MIT License](LICENSE).
- **Companion Kaggle dataset** (`early-dropout-prediction-mooccube`):
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — see the
  `LICENSE` file inside the Kaggle dataset.
- **Original MOOCCube corpus**: [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/),
  released by the MOOCCube authors at <https://github.com/thukg/MOOCCube>.
