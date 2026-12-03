"""Step 2: create each exploratory chart as a separate image file."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'heart_cleaned.csv'
OUT = ROOT / 'visualizations'


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    # 1. Target distribution
    counts = df['target'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(['Class 0', 'Class 1'], [counts.get(0, 0), counts.get(1, 0)])
    ax.set_title('Target Class Distribution'); ax.set_ylabel('Number of records')
    ax.bar_label(bars, padding=3); save(fig, '01_target_distribution.png')
    # 2. Age distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, group in df.groupby('target'):
        ax.hist(group['age'], bins=16, alpha=.6, label=f'Class {label}')
    ax.set_title('Age Distribution by Target Class'); ax.set_xlabel('Age (years)'); ax.set_ylabel('Frequency'); ax.legend()
    save(fig, '02_age_distribution.png')
    # 3. Cholesterol distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df['chol'], bins=20, edgecolor='black', alpha=.8)
    ax.set_title('Cholesterol Distribution'); ax.set_xlabel('Cholesterol (mg/dl)'); ax.set_ylabel('Frequency')
    save(fig, '03_cholesterol_distribution.png')
    # 4. Maximum heart rate distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df['thalach'], bins=20, edgecolor='black', alpha=.8)
    ax.set_title('Maximum Heart Rate Distribution'); ax.set_xlabel('Maximum heart rate'); ax.set_ylabel('Frequency')
    save(fig, '04_max_heart_rate_distribution.png')
    # 5. Correlation heatmap without seaborn dependency
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 8))
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(corr.columns)), corr.columns)
    ax.set_title('Feature Correlation Heatmap')
    fig.colorbar(im, ax=ax, label='Correlation')
    save(fig, '05_correlation_heatmap.png')
    # 6. Mean feature values by target
    means = df.groupby('target')[['age','trestbps','chol','thalach','oldpeak']].mean().T
    fig, ax = plt.subplots(figsize=(9, 5))
    means.plot(kind='bar', ax=ax)
    ax.set_title('Mean Clinical Measurements by Target Class'); ax.set_ylabel('Mean value'); ax.set_xlabel('Feature'); ax.legend(title='Target')
    save(fig, '06_mean_measurements_by_class.png')
    print(f'Created {len(list(OUT.glob("*.png")))} separate chart files in {OUT}')

if __name__ == '__main__':
    main()
