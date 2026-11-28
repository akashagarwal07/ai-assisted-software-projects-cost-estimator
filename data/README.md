# Data

No data is stored in this repository. The notebooks expect one zip file on Google Drive:

```
MyDrive/AI_Cost_Estimator/data/raw/Datasets.zip
```

`00_setup` unzips it to `data/raw/Datasets/` and checks that these files exist:

```
Datasets/
├── real_anonymized_genai_sdlc_productivity_pre_projects_variable_sprints.csv    (proprietary, 10 projects, 88 sprints)
├── real_anonymized_genai_sdlc_productivity_post_projects_variable_sprints.csv   (proprietary, 10 projects, 110 sprints)
└── traditional SDLCs dataset/
    ├── COCOMO-81.csv
    ├── Desharnais.csv
    ├── UCP_Dataset.csv
    ├── china.arff
    ├── kitchenham.arff
    ├── maxwell.arff
    ├── SiP/Sip-task-info.csv
    └── Project-22/story-info.csv  (with sprint-info.csv, review-info.csv)
```

## Proprietary GenAI SDLC data

Anonymised sprint-level records from one service-based organisation: 20 projects (10 before GenAI tools, 10 with them), 198 sprints. Each row has team size, complexity, domain, methodology, AI maturity, GenAI usage intensity, velocity (story points), defect density, technical-debt ratio, quality ratings and code coverage. There are no recorded hours: effort is derived as developers × sprint days × 8 hours (6 hours as a sensitivity check). This data is not public.

## Public benchmark datasets (pre-GenAI)

| Dataset | Rows | Size measure | Used for |
|---|---|---|---|
| COCOMO-81 (Boehm 1981) | 63 projects | KDSI + 15 cost drivers | COCOMO verification; algorithm ranking |
| Desharnais | 81 projects | Function points | FPA comparison; algorithm ranking |
| China | 499 projects | Adjusted function points | FPA comparison; algorithm ranking |
| Kitchenham | 145 projects | Adjusted function points | FPA comparison; algorithm ranking |
| Maxwell | 62 projects | Function points | FPA comparison; algorithm ranking |
| UCP (use case points) | 71 projects | Use case points | Algorithm ranking |
| SiP (Jones and Cullum 2019) | 12,299 tasks | Hours estimate | Algorithm ranking (1,000-task sample) |
| Project-22 | 626 stories | Story points | Story-point-to-hours check |

These datasets are widely used in effort-estimation research and are available from their original publications and public research repositories. Use your own copies and respect each dataset's terms.
