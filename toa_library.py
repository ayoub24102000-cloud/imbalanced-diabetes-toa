# toa_library.py
import numpy as np

def toa_generate_synthetic(
    X_minority,          # numpy array (n_minority, n_features)
    target_means,        # numpy array (n_features,)
    n_to_generate,       # int
    bounds_min,          # numpy array (n_features,)
    bounds_max,          # numpy array (n_features,)
    pop_size=20,
    max_iter=50,
    fitness_func='mae',
    verbose=False
):
    """
    Generate synthetic minority samples using the Treble Opposite Algorithm (TOA)
    with correct formulas (factor 2 in phases 1 and 2).
    """
    n_features = X_minority.shape[1]

    # Fitness functions (per-sample then average)
    if fitness_func == 'rmse':
        def fitness_fn(agent):
            agent = np.asarray(agent)
            rmse_per_sample = np.sqrt(np.mean((agent - target_means)**2, axis=1))
            return np.mean(rmse_per_sample)
    else:
        def fitness_fn(agent):
            agent = np.asarray(agent)
            mae_per_sample = np.mean(np.abs(agent - target_means), axis=1)
            return np.mean(mae_per_sample)

    # Initialize population
    population = []
    for _ in range(pop_size):
        agent = np.random.uniform(bounds_min, bounds_max, size=(n_to_generate, n_features))
        population.append(agent)

    fitness = [fitness_fn(agent) for agent in population]
    best_idx = np.argmin(fitness)
    best_agent = population[best_idx].copy()
    best_fitness = fitness[best_idx]

    for t in range(max_iter):
        new_population = []
        for i, agent in enumerate(population):
            # ----- Phase 1 (Eq. 4-6) -----
            r1 = np.random.uniform(0, 1, size=agent.shape)
            cand1 = agent + r1 * (best_agent - 2 * agent)
            r2 = np.random.uniform(0, 1, size=agent.shape)
            cand2 = agent + r2 * (agent - 2 * best_agent)
            fit1, fit2 = fitness_fn(cand1), fitness_fn(cand2)
            if fit1 < fit2:
                candidate, fit_cand = cand1, fit1
            else:
                candidate, fit_cand = cand2, fit2
            if fit_cand < fitness[i]:
                agent = candidate
                fitness[i] = fit_cand

            # ----- Phase 2 (Eq. 7-11) -----
            idx1, idx2 = np.random.choice(pop_size, 2, replace=False)
            midpoint = (population[idx1] + population[idx2]) / 2
            r3 = np.random.uniform(0, 1, size=agent.shape)
            cand1 = agent + r3 * (midpoint - 2 * agent)
            r4 = np.random.uniform(0, 1, size=agent.shape)
            cand2 = agent + r4 * (agent - 2 * midpoint)
            fit1, fit2 = fitness_fn(cand1), fitness_fn(cand2)
            if fit1 < fit2:
                candidate, fit_cand = cand1, fit1
            else:
                candidate, fit_cand = cand2, fit2
            if fit_cand < fitness[i]:
                agent = candidate
                fitness[i] = fit_cand

            # ----- Phase 3 (Eq. 12-14) -----
            decay = 1 - t / max_iter
            step_narrow = 0.1 * decay * (bounds_max - bounds_min)
            step_wide = 1.0 * decay * (bounds_max - bounds_min)
            r5 = np.random.uniform(-1, 1, size=agent.shape)
            cand1 = agent + r5 * step_narrow
            r6 = np.random.uniform(-1, 1, size=agent.shape)
            cand2 = agent + r6 * step_wide
            cand1 = np.clip(cand1, bounds_min, bounds_max)
            cand2 = np.clip(cand2, bounds_min, bounds_max)
            fit1, fit2 = fitness_fn(cand1), fitness_fn(cand2)
            if fit1 < fit2:
                candidate, fit_cand = cand1, fit1
            else:
                candidate, fit_cand = cand2, fit2
            if fit_cand < fitness[i]:
                agent = candidate
                fitness[i] = fit_cand

            new_population.append(agent)

        population = new_population
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < best_fitness:
            best_fitness = fitness[current_best_idx]
            best_agent = population[current_best_idx].copy()

        if verbose and (t+1) % 10 == 0:
            print(f"  Iter {t+1}/{max_iter} | best_fitness = {best_fitness:.4f}")

    return best_agent, best_fitness