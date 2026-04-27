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
    df = pd.read_csv(filepath)   # استخدم المسار المُمرر
    means = {}
    for outcome in [0, 1]:
        class_data = df[df['Outcome'] == outcome]
        means[outcome] = class_data.mean()
    df_imputed = df.copy()
    for col in df.columns[:-1]:
        for outcome in [0, 1]:
            mask = (df['Outcome'] == outcome) & (df[col].isna())
            df_imputed.loc[mask, col] = means[outcome][col]
    return df_imputed, means[1]

# ============================================
# 2. Models
# ============================================
def get_models():
    return {
        'LR': LogisticRegression(max_iter=1000, random_state=42),
        'RF': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGB': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss'),
        'SVM': SVC(kernel='rbf', random_state=42)
    }

# ============================================
# 3. Evaluate single model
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
# 4. Balance a dataset using TOA
# ============================================
def balance_with_toa(X, y, toa_params):
    X_minority = X[y == 1].values
    n_minority = len(X_minority)
    n_majority = len(y[y == 0])
    if n_minority >= n_majority:
        return X, y
    n_to_generate = n_majority - n_minority
    target_means = np.mean(X_minority, axis=0)
    bounds_min = X_minority.min(axis=0)
    bounds_max = X_minority.max(axis=0)
    synthetic, _ = toa_generate_synthetic(
        X_minority, target_means, n_to_generate,
        bounds_min, bounds_max,
        pop_size=toa_params['pop_size'],
        max_iter=toa_params['max_iter'],
        fitness_func=toa_params['fitness_func'],
        verbose=False
    )
    X_synthetic = pd.DataFrame(synthetic, columns=X.columns)
    y_synthetic = pd.Series([1] * len(X_synthetic))
    X_balanced = pd.concat([X, X_synthetic], ignore_index=True)
    y_balanced = pd.concat([y, y_synthetic], ignore_index=True)
    return X_balanced, y_balanced

# ============================================
# 5.1 Split 70-30 only (all models)
# ============================================
def exp_split70(X, y, models, toa_params, balance_all_data):
    if balance_all_data:
        X_bal, y_bal = balance_with_toa(X, y, toa_params)
        X_train, X_test, y_train, y_test = train_test_split(
            X_bal, y_bal, test_size=0.3, random_state=42, stratify=y_bal
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_train, y_train = balance_with_toa(X_train, y_train, toa_params)
    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_train, y_train, X_test, y_test)
    return results

# ============================================
# 5.2 5-Fold CV only (all models, average over folds)
# ============================================
def exp_cv5(X, y, models, toa_params, balance_all_data):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    if balance_all_data:
        X_bal, y_bal = balance_with_toa(X, y, toa_params)
        data_X, data_y = X_bal, y_bal
    else:
        data_X, data_y = X, y
    results = {name: {'Recall': [], 'Precision': [], 'F1': [], 'Accuracy': []} for name in models}
    for train_idx, val_idx in skf.split(data_X, data_y):
        X_train_fold = data_X.iloc[train_idx]
        y_train_fold = data_y.iloc[train_idx]
        X_val_fold = data_X.iloc[val_idx]
        y_val_fold = data_y.iloc[val_idx]
        if not balance_all_data:
            X_train_fold, y_train_fold = balance_with_toa(X_train_fold, y_train_fold, toa_params)
        for name, model in models.items():
            metrics = evaluate_model(model, X_train_fold, y_train_fold, X_val_fold, y_val_fold)
            for m in ['Recall', 'Precision', 'F1', 'Accuracy']:
                results[name][m].append(metrics[m])
    summary = {}
    for name in models:
        summary[name] = {}
        for m in ['Recall', 'Precision', 'F1', 'Accuracy']:
            summary[name][m] = np.mean(results[name][m])
    return summary

# ============================================
# 5.3 Split 70-30 + CV on training (all models evaluated on final test set)
# ============================================
def exp_split70_cv(X, y, models, toa_params, balance_all_data):
    # Initial split
    if balance_all_data:
        X_bal, y_bal = balance_with_toa(X, y, toa_params)
        X_train, X_test, y_train, y_test = train_test_split(
            X_bal, y_bal, test_size=0.3, random_state=42, stratify=y_bal
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_train, y_train = balance_with_toa(X_train, y_train, toa_params)
    # Train each model on the same balanced training set and evaluate on test set
    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_train, y_train, X_test, y_test)
    return results

# ============================================
# 6. Main loop (both RMSE and MAE)
# ============================================
def main():
    # *** غيّر هذا المسار إلى الموقع الصحيح لملف CSV لديك ***
    # مثال: r"C:\Users\ayoub\Downloads\archive\diabetes.csv"
    filepath = r"C:\Users\ayoub\Downloads\archive\diabetes.csv"
    
    df, _ = load_and_impute(filepath)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    models = get_models()

    pop_sizes = [20, 30, 40, 50]
    max_iters = [50, 100, 150]
    fitness_funcs = ['rmse', 'mae']

    setups = [
        ('balance_all', 'split70', exp_split70),
        ('balance_all', 'cv5', exp_cv5),
        ('balance_all', 'split70_cv', exp_split70_cv),
        ('balance_train_only', 'split70', exp_split70),
        ('balance_train_only', 'cv5', exp_cv5),
        ('balance_train_only', 'split70_cv', exp_split70_cv)
    ]

    all_results = []

    for fitness_func in fitness_funcs:
        for balance_mode, exp_name, exp_func in setups:
            for pop in pop_sizes:
                for it in max_iters:
                    toa_params = {'pop_size': pop, 'max_iter': it, 'fitness_func': fitness_func}
                    print(f"Running: fitness={fitness_func} | {balance_mode} | {exp_name} | pop={pop} | iter={it}")
                    res = exp_func(X, y, models, toa_params, balance_all_data=(balance_mode=='balance_all'))
                    for model_name, metrics in res.items():
                        all_results.append({
                            'FitnessFunc': fitness_func,
                            'BalanceMode': balance_mode,
                            'Experiment': exp_name,
                            'PopSize': pop,
                            'MaxIter': it,
                            'Model': model_name,
                            'Recall': metrics['Recall'],
                            'Precision': metrics['Precision'],
                            'F1': metrics['F1'],
                            'Accuracy': metrics['Accuracy']
                        })

    df_results = pd.DataFrame(all_results)
    df_results.to_csv('all_6_experiments_both_fitness.csv', index=False)
    print("Results saved to all_6_experiments_both_fitness.csv")
    print("\n=== Sample of results (first 20 rows) ===")
    print(df_results.head(20).to_string(index=False))

if __name__ == "__main__":
    main()