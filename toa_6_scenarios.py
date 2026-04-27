# run_toa_6_scenarios.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score
from toa_library import toa_generate_synthetic
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. Load and impute data (class‑specific means)
# ============================================
def load_and_impute(filepath):
    df = pd.read_csv(r"C:\Users\ayoub\Downloads\archive\diabetes.csv")
    means = {}
    for outcome in [0, 1]:
        class_data = df[df['Outcome'] == outcome]
        means[outcome] = class_data.mean()
    df_imputed = df.copy()
    for col in df.columns[:-1]:
        for outcome in [0, 1]:
            mask = (df['Outcome'] == outcome) & (df[col].isna())
            df_imputed.loc[mask, col] = means[outcome][col]
    return df_imputed

# ============================================
# 2. Models (LR, RF, XGB, SVM)
# ============================================
def get_models():
    return {
        'LR': LogisticRegression(max_iter=1000, random_state=42),
        'RF': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGB': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss'),
        'SVM': SVC(kernel='rbf', random_state=42)
    }

# ============================================
# 3. Helper: evaluate a single model on test set
# ============================================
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

# ============================================
# 4. TOA balancing (using the library)
# ============================================
def balance_with_toa(X, y, target_means=None, bounds_min=None, bounds_max=None,
                     pop_size=20, max_iter=50, fitness_func='mae'):
    """
    Balance dataset X,y using TOA.
    If target_means, bounds_min, bounds_max are not provided, they are computed from X_minority.
    """
    X_minority = X[y == 1].values
    n_minority = len(X_minority)
    n_majority = len(y[y == 0])
    if n_minority >= n_majority:
        return X, y  # already balanced
    n_to_generate = n_majority - n_minority
    if target_means is None:
        target_means = np.mean(X_minority, axis=0)
    if bounds_min is None:
        bounds_min = X_minority.min(axis=0)
    if bounds_max is None:
        bounds_max = X_minority.max(axis=0)
    synthetic, _ = toa_generate_synthetic(
        X_minority, target_means, n_to_generate,
        bounds_min, bounds_max,
        pop_size=pop_size,
        max_iter=max_iter,
        fitness_func=fitness_func,
        verbose=False
    )
    X_synthetic = pd.DataFrame(synthetic, columns=X.columns)
    y_synthetic = pd.Series([1] * len(X_synthetic))
    X_balanced = pd.concat([X, X_synthetic], ignore_index=True)
    y_balanced = pd.concat([y, y_synthetic], ignore_index=True)
    return X_balanced, y_balanced

# ============================================
# 5. Scenario 1: split70 only
# ============================================
def scenario_split70(X, y, models, balance_mode, toa_params):
    """
    balance_mode: 'balance_all' or 'balance_train_only'
    """
    if balance_mode == 'balance_all':
        X_bal, y_bal = balance_with_toa(X, y, **toa_params)
        X_train, X_test, y_train, y_test = train_test_split(
            X_bal, y_bal, test_size=0.3, random_state=42, stratify=y_bal
        )
    else:  # balance_train_only
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_train, y_train = balance_with_toa(X_train, y_train, **toa_params)
    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_train, y_train, X_test, y_test)
    return results

# ============================================
# 6. Scenario 2: 5‑fold CV only (no separate test set)
# ============================================
def scenario_cv5(X, y, models, balance_mode, toa_params):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    if balance_mode == 'balance_all':
        X_bal, y_bal = balance_with_toa(X, y, **toa_params)
        data_X, data_y = X_bal, y_bal
    else:
        data_X, data_y = X, y
    # Prepare containers
    results = {name: {'Recall': [], 'Precision': [], 'F1': [], 'Accuracy': []} for name in models}
    for train_idx, val_idx in skf.split(data_X, data_y):
        X_train_fold = data_X.iloc[train_idx]
        y_train_fold = data_y.iloc[train_idx]
        X_val_fold = data_X.iloc[val_idx]
        y_val_fold = data_y.iloc[val_idx]
        if balance_mode == 'balance_train_only':
            X_train_fold, y_train_fold = balance_with_toa(X_train_fold, y_train_fold, **toa_params)
        for name, model in models.items():
            metrics = evaluate_model(model, X_train_fold, y_train_fold, X_val_fold, y_val_fold)
            for m in ['Recall', 'Precision', 'F1', 'Accuracy']:
                results[name][m].append(metrics[m])
    # Average over folds
    summary = {}
    for name in models:
        summary[name] = {
            'Recall': np.mean(results[name]['Recall']),
            'Precision': np.mean(results[name]['Precision']),
            'F1': np.mean(results[name]['F1']),
            'Accuracy': np.mean(results[name]['Accuracy'])
        }
    return summary

# ============================================
# 7. Scenario 3: split70 + CV on training (evaluate all models on final test set)
# ============================================
def scenario_split70_cv(X, y, models, balance_mode, toa_params):
    # First split
    if balance_mode == 'balance_all':
        X_bal, y_bal = balance_with_toa(X, y, **toa_params)
        X_train, X_test, y_train, y_test = train_test_split(
            X_bal, y_bal, test_size=0.3, random_state=42, stratify=y_bal
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_train, y_train = balance_with_toa(X_train, y_train, **toa_params)
    # No further CV for selection – just evaluate all models on the test set
    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_train, y_train, X_test, y_test)
    return results

# ============================================
# 8. Main: run all 6 scenarios with best TOA params
# ============================================
def main():
    filepath = r"C:\Users\ayoub\Desktop\master them\diabetes_cleaned_normalized.csv"
    df = load_and_impute(filepath)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    models = get_models()

    # Best TOA configuration from previous experiments
    toa_params = {
        'pop_size': 20,
        'max_iter': 50,
        'fitness_func': 'mae'
    }

    # Define all 6 scenarios
    balance_modes = ['balance_all', 'balance_train_only']
    experiments = [
        ('split70', scenario_split70),
        ('cv5', scenario_cv5),
        ('split70_cv', scenario_split70_cv)
    ]

    all_results = []

    for balance in balance_modes:
        for exp_name, exp_func in experiments:
            print(f"Running: balance={balance}, experiment={exp_name}")
            res = exp_func(X, y, models, balance, toa_params)
            for model_name, metrics in res.items():
                all_results.append({
                    'BalanceMode': balance,
                    'Experiment': exp_name,
                    'Model': model_name,
                    'Recall': metrics['Recall'],
                    'Precision': metrics['Precision'],
                    'F1': metrics['F1'],
                    'Accuracy': metrics['Accuracy'],
                    'PopSize': toa_params['pop_size'],
                    'MaxIter': toa_params['max_iter'],
                    'FitnessFunc': toa_params['fitness_func']
                })

    # Save to CSV
    df_results = pd.DataFrame(all_results)
    df_results.to_csv('toa_6_scenarios_results.csv', index=False)
    print("\n=== TOA 6 scenarios completed ===")
    print("Results saved to toa_6_scenarios_results.csv")
    print(df_results.head(10))

if __name__ == "__main__":
    main()