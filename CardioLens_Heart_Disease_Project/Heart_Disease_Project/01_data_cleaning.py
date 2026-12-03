"""Step 1: clean the heart disease dataset."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'heart_raw.csv'
CLEAN = ROOT / 'data' / 'heart_cleaned.csv'
REPORT = ROOT / 'reports' / 'data_cleaning_report.txt'
FEATURES = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
REQUIRED = FEATURES + ['target']

def main():
    if not RAW.exists():
        raise FileNotFoundError(f'Missing input dataset: {RAW}')
    df = pd.read_csv(RAW)
    df.columns = df.columns.str.strip().str.lower()
    missing_cols = sorted(set(REQUIRED) - set(df.columns))
    if missing_cols:
        raise ValueError(f'Dataset is missing columns: {missing_cols}')
    df = df[REQUIRED].copy()
    for col in REQUIRED:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    before = len(df)
    missing_before = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    if not set(df['target'].astype(int).unique()).issubset({0, 1}):
        raise ValueError('Target must contain only 0 and 1.')
    if df['target'].nunique() != 2:
        raise ValueError('Both target classes (0 and 1) must be present.')
    df[REQUIRED] = df[REQUIRED].astype({'age':'int64','sex':'int64','cp':'int64','trestbps':'int64','chol':'int64','fbs':'int64','restecg':'int64','thalach':'int64','exang':'int64','oldpeak':'float64','slope':'int64','ca':'int64','thal':'int64','target':'int64'})
    df.to_csv(CLEAN, index=False)
    report = [
        'HEART DISEASE DATA CLEANING REPORT', '='*38,
        f'Input rows: {before}', f'Rows after cleaning: {len(df)}',
        f'Duplicate rows removed: {duplicate_count}',
        f'Missing cells before cleaning: {missing_before}',
        f'Missing cells after cleaning: {int(df.isna().sum().sum())}',
        f'Columns retained: {len(REQUIRED)}',
        f'Target counts: {df.target.value_counts().sort_index().to_dict()}',
        f'Cleaned file: {CLEAN.relative_to(ROOT)}',
        '', 'Note: this script removes rows with missing values and exact duplicate rows.'
    ]
    REPORT.write_text('\n'.join(report), encoding='utf-8')
    print('\n'.join(report))

if __name__ == '__main__':
    main()
