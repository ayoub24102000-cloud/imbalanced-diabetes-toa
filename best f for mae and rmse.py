import numpy as np
import pandas as pd
from toa_library import toa_generate_synthetic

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

def balance_all_with_toa_and_get_fitness(X, y, pop_size, max_iter, fitness_func):
    X_minority = X[y == 1].values
    n_minority = len(X_minority)
    n_majority = len(y[y == 0])
    if n_minority >= n_majority:
        return 0
    n_to_generate = n_majority - n_minority
    target_means = np.mean(X_minority, axis=0)
    bounds_min = X_minority.min(axis=0)
    bounds_max = X_minority.max(axis=0)
    synthetic, _ = toa_generate_synthetic(
        X_minority, target_means, n_to_generate,
        bounds_min, bounds_max,
        pop_size=pop_size, max_iter=max_iter,
        fitness_func=fitness_func, verbose=False
    )
    if fitness_func == 'rmse':
        per_sample = np.sqrt(np.mean((synthetic - target_means)**2, axis=1))
    else:
        per_sample = np.mean(np.abs(synthetic - target_means), axis=1)
    return np.mean(per_sample)

def main():
    filepath = r"C:\Users\ayoub\Downloads\archive\diabetes.csv"  # Adjust path if needed
    df = load_and_impute(filepath)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    pop_sizes = [20, 30, 40, 50]
    max_iters = [50, 100, 150]
    
    best_mae = {'fitness': np.inf, 'pop': None, 'iter': None}
    best_rmse = {'fitness': np.inf, 'pop': None, 'iter': None}
    
    print("=== Evaluating MAE ===")
    for pop in pop_sizes:
        for it in max_iters:
            fitness = balance_all_with_toa_and_get_fitness(X, y, pop, it, 'mae')
            print(f"pop={pop}, iter={it}, fitness_mae={fitness:.4f}")
            if fitness < best_mae['fitness']:
                best_mae = {'fitness': fitness, 'pop': pop, 'iter': it}
    
    print("\n=== Evaluating RMSE ===")
    for pop in pop_sizes:
        for it in max_iters:
            fitness = balance_all_with_toa_and_get_fitness(X, y, pop, it, 'rmse')
            print(f"pop={pop}, iter={it}, fitness_rmse={fitness:.4f}")
            if fitness < best_rmse['fitness']:
                best_rmse = {'fitness': fitness, 'pop': pop, 'iter': it}
    
    print("\n" + "="*50)
    print("BEST RESULTS:")
    print(f"MAE: pop={best_mae['pop']}, iter={best_mae['iter']}, fitness={best_mae['fitness']:.4f}")
    print(f"RMSE: pop={best_rmse['pop']}, iter={best_rmse['iter']}, fitness={best_rmse['fitness']:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()