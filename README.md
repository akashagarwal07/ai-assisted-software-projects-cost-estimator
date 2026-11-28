# Cost Estimation for Software Projects that Use AI and ML Tools

A machine-learning estimator of software development **effort and cost** for projects that use generative-AI (GenAI) tools, with a 95% prediction interval, plus the full research analysis behind it. COCOMO II is used throughout as the traditional reference model (comparator, cost-driver taxonomy, updating baseline and phase split), but it is not part of the estimator.

This repository holds the source code for the B.Tech project report. Everything runs in **Google Colab** as a sequence of notebooks.

## What is in the repository

```
ai-cost-estimator/
├── notebooks/                 # the analysis, run in order 00 → 10
│   ├── 00_setup.ipynb                 unzip data, checksums, library-version lock
│   ├── 01_ingest_harmonise.ipynb      clean sprint/project tables, derived effort, 8 public datasets
│   ├── 02_data_audit.ipynb            data checks, clustering (ICC), group composition, power
│   ├── 03_cocomo.ipynb                COCOMO 81 verification, local COCOMO II calibration, H1
│   ├── 04_drivers.ipynb               mixed models, Bayesian AI-effect multiplier, H3 (P1)
│   ├── 05_models.ipynb                13 algorithms, leave-one-project-out, 8 input-pattern models,
│   │                                  conformal intervals, SHAP, saved models (P2, P3, H2)
│   ├── 06_continuous_learning.ipynb   rolling-origin updating strategies vs COCOMO recalibration (P4)
│   ├── 07_benchmark.ipynb             13 algorithms on 8 datasets; FPA comparison (S2, S1)
│   ├── 08_phase_impact.ipynb          COCOMO phase split and phase-linked outcomes (S4)
│   ├── 09_report.ipynb                results summary, table/figure index, clean data package (S3)
│   └── 10_estimator_app.ipynb         Gradio app, tests, Colab share link, Hugging Face Space files
├── app/                       # the estimator as a stand-alone Gradio app (Hugging Face Space)
│   ├── app.py
│   ├── requirements.txt
│   └── README.md              # Space settings
├── data/README.md             # where the data goes and where it comes from (data not included)
├── env/versions_lock.json     # library versions of the reported run
└── requirements.txt
```

## Objectives covered

| ID | Objective | Notebook |
|---|---|---|
| P1 | Key cost drivers for AI-assisted projects | 04, 05 |
| P2 | Predictive cost model (estimator tool) | 05, 10 |
| P3 | Validation on real projects (leave-one-project-out) | 05 |
| P4 | Continuous learning and model updating | 06 |
| S1 | Comparison with COCOMO and Function Point Analysis | 03, 05, 07 |
| S2 | Most effective ML algorithms across 8 datasets | 07 |
| S3 | Clean, documented data package (publication deferred) | 09 |
| S4 | Impact of AI tools across SDLC phases | 08 |

Confirmatory hypotheses: **H1** pre-GenAI COCOMO overestimates GenAI projects (notebook 03); **H2** the ML estimator beats locally calibrated COCOMO (05); **H3** higher AI usage lowers effort per story point (04).

## How to run (Google Colab)

1. In Google Drive create `MyDrive/AI_Cost_Estimator/data/raw/` and put `Datasets.zip` in it (see [data/README.md](data/README.md)).
2. Open each notebook in Colab (File → Upload notebook, or open it from GitHub) and run it with **Runtime → Run all**, in order from `00_setup` to `10_estimator_app`. Every notebook mounts Drive and reads only what earlier notebooks wrote to `AI_Cost_Estimator/`.
3. Outputs go to `AI_Cost_Estimator/outputs/` on Drive: `tables/`, `figures/`, `models/`, `report/`, `release/`.

Most notebooks finish in a few minutes. The longest are `07_benchmark` (about 2–2.5 hours; it saves progress and resumes if the session drops), `08_phase_impact` (about 10–20 minutes, Bayesian sampling) and `04_drivers` (about 10 minutes).

**Reproducibility.** One global seed (`20261101`) is set in every notebook. `00_setup` records a SHA-256 checksum of every raw file and the library versions; later runs warn if either changes. The versions of the reported run are in `env/versions_lock.json`.

## The estimator tool

`10_estimator_app.ipynb` builds the Gradio app from the models saved by `05_models`, tests it and runs it from Colab with a share link (valid up to 72 hours). The same code is in `app/app.py` for a permanent Hugging Face Space:

1. Copy the trained model files into `app/models/` (the folder `outputs/hf_space/models/` written by notebook 10).
2. Create a Gradio Space and upload the contents of `app/` (notebook 10's last cell can do this for you).

Inputs: planned size (story points), team size, complexity (1–5) and planned AI usage level are required; domain, methodology and AI maturity are optional, and a separate model is used for each combination that is given. Outputs: effort with a 95% prediction interval, duration in sprints, cost (if a rate is given) split into development effort, AI licences and API cost, quality indicators (information only), the COCOMO II estimate for comparison, the main drivers of the estimate and out-of-range warnings.

## Data availability

The proprietary GenAI project data and the models trained on it are **not** included. The eight public benchmark datasets are not redistributed here; [data/README.md](data/README.md) lists them and the expected folder layout.

## Citation

> Akash Agarwal, "Cost Estimation for Software Projects that Utilize AI and ML Tools Across the Entire Life Cycle," B.Tech Project Report, Department of Computer Science and Engineering, Shiv Nadar University, Nov, 2026.
