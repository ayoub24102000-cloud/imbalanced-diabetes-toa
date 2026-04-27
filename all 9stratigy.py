# run_all_9_strategies.py
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score
from imblearn.over_sampling import RandomOverSampler, SMOTE, BorderlineSMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler, TomekLinks, EditedNearestNeighbours, NearMiss
import warnings
warnings.filterwarnings('ignore')

def load_and_impute(filepath):
    df = pd.read_csv(r"C:\Users\ayoub\Downloads\archive\diabetes.csv")
    means = {}
    for outcome in [0, 1]:
        class_data = df[df['Outcome'] == outcome]
        means[outcome] = class_data.mean(numeric_only=True).astype(float)
    df_imputed = df.copy()
    for col in df.columns[:-1]:
        for outcome in [0, 1]:
            mask = (df['Outcome'] == outcome) & (df[col].isna())
            if mask.any():
                df_imputed.loc[mask, col] = means[outcome][col]
    return df_imputed

def get_models():
    return {
        'LR': LogisticRegression(max_iter=1000, random_state=42),
        'RF': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGB': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss'),
        'SVM': SVC(kernel='rbf', random_state=42)
    }

def evaluate_model(model, X_train, y_train, X_test, y_test):
    model_clone = model.__class__(**model.get_params())
    model_clone.fit(X_train, y_train)
    y_pred = model_clone.predict(X_test)
    return {
        'Recall': recall_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'F1': f1_score(y_test, y_pred),
        'Accuracy': accuracy_score(y_test, y_pred)
    }

def balance_all_data(X, y, method):
    """Balance entire dataset using specified method."""
    if method == 'baseline':
        return X, y
    elif method == 'ros':
        sampler = RandomOverSampler(random_state=42)
    elif method == 'rus':
        sampler = RandomUnderSampler(random_state=42)
    elif method == 'smote':
        sampler = SMOTE(random_state=42)
    elif method == 'borderline_smote':
        sampler = BorderlineSMOTE(random_state=42)
    elif method == 'adasyn':
        sampler = ADASYN(random_state=42)
    elif method == 'tomek':
        sampler = TomekLinks()
    elif method == 'enn':
        sampler = EditedNearestNeighbours()
    elif method == 'nearmiss':
        sampler = NearMiss(version=1)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    X_res, y_res = sampler.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res)

def evaluate_method_cv(X, y, method, n_folds=5):
    X_bal, y_bal = balance_all_data(X, y, method)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    models = get_models()
    results = {name: {'Recall': [], 'Precision': [], 'F1': [], 'Accuracy': []} for name in models}
    for train_idx, test_idx in skf.split(X_bal, y_bal):
        X_train = X_bal.iloc[train_idx]
        y_train = y_bal.iloc[train_idx]
        X_test = X_bal.iloc[test_idx]
        y_test = y_bal.iloc[test_idx]
        for name, model in models.items():
            metrics = evaluate_model(model, X_train, y_train, X_test, y_test)
            for m in ['Recall', 'Precision', 'F1', 'Accuracy']:
                results[name][m].append(metrics[m])
    summary = {}
    for name in models:
        summary[name] = {
            'Recall': np.mean(results[name]['Recall']),
            'Precision': np.mean(results[name]['Precision']),
            'F1': np.mean(results[name]['F1']),
            'Accuracy': np.mean(results[name]['Accuracy'])
        }
    return summary

def main():
    filepath = r"C:\Users\ayoub\Downloads\archive\diabetes.csv"  # Adjust path
    df = load_and_impute(filepath)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # List of methods to evaluate (9 methods)
    methods = [
        'baseline',
        'ros',
        'rus',
        'smote',
        'borderline_smote',
        'adasyn',
        'tomek',
        'enn',
        'nearmiss'
    ]
    
    all_results = {}
    for method in methods:
        print(f"\n=== Evaluating {method.upper()} (balance_all + 5-fold CV) ===")
        res = evaluate_method_cv(X, y, method)
        all_results[method] = res
        df_res = pd.DataFrame(res).T
        print(df_res)
        df_res.to_csv(f'{method}_balance_all_cv_results.csv')
    
    # Combine all into one CSV
    combined = {}
    for method, res in all_results.items():
        for model, metrics in res.items():
            key = f"{method}_{model}"
            combined[key] = metrics
    df_combined = pd.DataFrame(combined).T
    df_combined.to_csv('all_9_methods_balance_all_cv.csv')
    print("\nAll results saved to 'all_9_methods_balance_all_cv.csv'")

if __name__ == "__main__":
    main()