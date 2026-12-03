"""Step 3: train and compare Logistic Regression, Random Forest and SVM."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'heart_cleaned.csv'
MODELS = ROOT / 'models'; REPORTS = ROOT / 'reports'; VIZ = ROOT / 'visualizations'
FEATURES = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
CAT = ['sex','cp','fbs','restecg','exang','slope','ca','thal']
NUM = [c for c in FEATURES if c not in CAT]

def build_preprocessor():
    return ColumnTransformer([
        ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), NUM),
        ('categorical', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), CAT)
    ])

def main():
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True); VIZ.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df['target'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, random_state=42, stratify=y)
    candidates = {
        'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight='balanced', random_state=42),
        'Support Vector Machine': SVC(C=1.0, kernel='rbf', probability=True, class_weight='balanced', random_state=42)
    }
    fitted, rows = {}, []
    for name, estimator in candidates.items():
        pipe = Pipeline([('preprocess', build_preprocessor()), ('model', estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test); prob = pipe.predict_proba(X_test)[:, 1]
        rows.append({'Model': name, 'Accuracy': accuracy_score(y_test, pred), 'Precision': precision_score(y_test, pred, zero_division=0), 'Recall': recall_score(y_test, pred, zero_division=0), 'F1': f1_score(y_test, pred, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, prob)})
        fitted[name] = (pipe, pred, prob)
    comparison = pd.DataFrame(rows).sort_values(['Recall','ROC-AUC'], ascending=False).reset_index(drop=True)
    best_name = comparison.iloc[0]['Model']; best_model, best_pred, best_prob = fitted[best_name]
    joblib.dump(best_model, MODELS / 'heart_disease_model.joblib')
    comparison.to_csv(REPORTS / 'model_comparison.csv', index=False)
    cm = confusion_matrix(y_test, best_pred, labels=[0,1])
    pd.DataFrame(cm, index=['Actual 0','Actual 1'], columns=['Predicted 0','Predicted 1']).to_csv(REPORTS / 'confusion_matrix.csv')
    (REPORTS / 'classification_report.txt').write_text(classification_report(y_test, best_pred, zero_division=0), encoding='utf-8')
    summary = {'selected_model': best_name, 'rows_used': int(len(df)), 'train_rows': int(len(X_train)), 'test_rows': int(len(X_test)), 'random_state': 42, 'selection_rule': 'Highest recall, then ROC-AUC', 'confusion_matrix': cm.tolist()}
    (REPORTS / 'training_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    # Separate model comparison charts
    import matplotlib.pyplot as plt
    for metric in ['Accuracy','Precision','Recall','F1','ROC-AUC']:
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(comparison['Model'], comparison[metric])
        ax.set_ylim(0, 1); ax.set_ylabel(metric); ax.set_title(f'Model Comparison - {metric}')
        ax.tick_params(axis='x', rotation=15); ax.bar_label(bars, fmt='%.3f', padding=3)
        fig.tight_layout(); fig.savefig(VIZ / f'07_model_comparison_{metric.lower().replace("-", "_")}.png', dpi=180, bbox_inches='tight'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0,1], ['Predicted 0','Predicted 1']); ax.set_yticks([0,1], ['Actual 0','Actual 1'])
    ax.set_title(f'Confusion Matrix - {best_name}')
    for (i,j), val in np.ndenumerate(cm): ax.text(j, i, str(val), ha='center', va='center', fontsize=15)
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(VIZ / '12_confusion_matrix.png', dpi=180, bbox_inches='tight'); plt.close(fig)
    print('MODEL RESULTS'); print(comparison.to_string(index=False)); print(f'\nSelected model: {best_name}')

if __name__ == '__main__':
    main()
