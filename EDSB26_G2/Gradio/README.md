---
title: Telco Customer Churn
emoji: 📉
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12.12"
app_file: app.py
pinned: false
---

# Telco Customer Churn: who should we contact first?

Enterprise Data Science Bootcamp 2026, Group 2 (`EDSB26_G2`).

- `model.py`: pipeline from the project notebook (feature engineering, candidates, calibrated gradient boosting)
- `app.py`: Gradio interface
- `data/telco_churn.csv`: the five source tables merged, existing customers only (6,589 rows)

The model is trained when the app starts (no pickle file to keep in sync).

Run locally (Python 3.12 or later):

    pip install -r requirements.txt
    python app.py
