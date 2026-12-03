# Heart Disease Prediction — Step-by-Step ML Project

This project keeps the workflow, outputs, reports and graphical representations in separate files and folders.

## Folder structure

```text
Heart_Disease_Project/
├── app.py                         # CardioLens interactive Streamlit dashboard
├── assets/heart_hero.png           # Original project hero illustration
├── 01_data_cleaning.py             # Step 1: clean source CSV
├── 02_visualizations.py            # Step 2: exploratory charts, each saved separately
├── 03_train_models.py              # Step 3: train and compare ML models
├── 04_run_all_steps.py             # Run steps 1–3 in order
├── requirements.txt
├── data/
│   ├── heart_raw.csv
│   └── heart_cleaned.csv
├── models/
│   └── heart_disease_model.joblib
├── reports/
│   ├── data_cleaning_report.txt
│   ├── model_comparison.csv
│   ├── confusion_matrix.csv
│   ├── classification_report.txt
│   └── training_summary.json
└── visualizations/
    ├── 01_target_distribution.png
    ├── 02_age_distribution.png
    ├── 03_cholesterol_distribution.png
    ├── 04_max_heart_rate_distribution.png
    ├── 05_correlation_heatmap.png
    ├── 06_mean_measurements_by_class.png
    ├── 07_model_comparison_*.png
    └── 12_confusion_matrix.png
```

## Windows / VS Code instructions

1. Open this folder in VS Code.
2. Open Terminal → New Terminal.
3. Create and activate an environment:

   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

4. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Run the cleaning, chart generation and training steps:

   ```powershell
   python 04_run_all_steps.py
   ```

6. Launch the dashboard:

   ```powershell
   python -m streamlit run app.py
   ```

## Run each step separately

```powershell
python 01_data_cleaning.py
python 02_visualizations.py
python 03_train_models.py
python -m streamlit run app.py
```

The dashboard includes a custom medical-tech hero illustration, branded navigation, KPI cards, interactive Plotly charts, a chart gallery, model evaluation tabs and a prediction studio.

The trained pipeline includes preprocessing. The models are evaluated on a stratified 20% hold-out test split with random_state=42. The selected model is chosen by highest recall, then ROC-AUC. Metrics are evaluation results on this dataset split and are not evidence of clinical performance.

**Important:** Educational project only. Not intended for diagnosis, treatment, or clinical decisions.
