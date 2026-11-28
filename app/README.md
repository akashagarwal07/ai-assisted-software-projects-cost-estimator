---
title: AI-era Cost Estimator
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
python_version: "3.13"
app_file: app.py
pinned: false
---

Effort and cost estimator for software projects that use GenAI tools. It loads the Ridge models
trained in notebook 05 (one per input pattern) and never retrains. See the research plan for methods.

## Running

Put the trained model files in `models/` next to `app.py` (copy `outputs/hf_space/models/` written by notebook 10: `estimator/`, `quality/`, `estimator_metadata.json`, `cocomo_calibration.json`, `app_extras.json`). Then:

```bash
pip install -r requirements.txt
python app.py
```

The model files are not stored in this repository because they are trained on proprietary data. Create the Hugging Face Space as private unless the data owner agrees to a public one.
