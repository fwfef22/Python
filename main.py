import numpy as np
import matplotlib.pyplot as plt


def generate_knapsack_data(n, scale=2000):
    weights = np.random.randint(1, scale // 10, n)
    values = np.random.randint(1, scale // 10, n)
    capacity = int(np.sum(weights) * 0.5)
    return weights, values, capacity

def solve_knapsack_dp(weights, values, capacity):
    n = len(weights)
    dp = np.zeros((n + 1, capacity + 1), dtype=int)

    for i in range(1, n + 1):
        for w in range(capacity + 1):
            if weights[i - 1] <= w:
                dp[i, w] = max(dp[i - 1, w], dp[i - 1, w - weights[i - 1]] + values[i - 1])
            else:
                dp[i, w] = dp[i - 1, w]

    res_value = dp[n, capacity]
    res_bits = np.zeros(n, dtype=int)
    w = capacity
    for i in range(n, 0, -1):
        if res_value <= 0: break
        if res_value != dp[i - 1, w]:
            res_bits[i - 1] = 1
            res_value -= values[i - 1]
            w -= weights[i - 1]

    return dp[n, capacity], res_bits

class GeneticAlgorithm:
    def __init__(self, n, fitness_func, fitness_args,
                 pop_size=1000, p_cross=0.9, p_mut=0.001):
        self.current_best_ever = None
        self.n = n
        self.fitness_func = fitness_func
        self.fitness_args = fitness_args
        self.pop_size = pop_size
        self.p_cross = p_cross
        self.p_mut = p_mut
        self.population = np.random.randint(2, size=(pop_size, n))
        self.history = []
        self.best_history = []

    def run(self, iterations=100, selection_type='roulette', crossover_type='one_point', fitness=None):

        fitness = np.array([self.fitness_func(ind, *self.fitness_args) for ind in self.population])
        self.current_best_ever = np.max(fitness)

        for _ in range(iterations):

            fitness = np.array([self.fitness_func(ind, *self.fitness_args) for ind in self.population])

            max_in_generation = np.max(fitness)

            if max_in_generation > self.current_best_ever:
                self.current_best_ever = max_in_generation

            self.history.append(np.mean(fitness))
            self.best_history.append(np.max(self.current_best_ever))

            if selection_type == 'roulette':
                f_min = np.min(fitness)
                adj_fitness = fitness - f_min + 1e-6   #aby uniknąć błędu dzielenia przez zero
                probs = adj_fitness / np.sum(adj_fitness)
            elif selection_type == 'ranking':
                ranks = np.argsort(np.argsort(fitness))
                probs = (ranks + 1) / np.sum(ranks + 1)

            indices = np.random.choice(self.pop_size, size=self.pop_size, p=probs)
            parents = self.population[indices]

            next_gen = []
            for i in range(0, self.pop_size, 2):
                p1, p2 = parents[i], parents[i + 1]
                if np.random.rand() < self.p_cross:
                    if crossover_type == 'one_point':
                        cp = np.random.randint(1, self.n)
                        c1 = np.concatenate([p1[:cp], p2[cp:]])
                        c2 = np.concatenate([p2[:cp], p1[cp:]])
                    elif crossover_type == 'two_point':
                        cp1, cp2 = sorted(np.random.choice(self.n, 2, replace=False))
                        c1 = np.concatenate([p1[:cp1], p2[cp1:cp2], p1[cp2:]])
                        c2 = np.concatenate([p2[:cp1], p1[cp1:cp2], p2[cp2:]])
                else:
                    c1, c2 = p1.copy(), p2.copy()
                next_gen.extend([c1, c2])

            self.population = np.array(next_gen)

            mask = np.random.rand(*self.population.shape) < self.p_mut
            self.population = np.bitwise_xor(self.population, mask.astype(int))

        final_fitness = np.array([self.fitness_func(ind, *self.fitness_args) for ind in self.population])
        best_idx = np.argmax(final_fitness)
        return self.population[best_idx], final_fitness[best_idx]

def fitness_hard_penalty(ind, weights, values, capacity):
    total_w = np.sum(ind * weights)
    if total_w > capacity:
        return 0  # Drastyczna kara
    return np.sum(ind * values)

def fitness_soft_penalty(ind, weights, values, capacity):
    total_w = np.sum(ind * weights)
    total_v = np.sum(ind * values)
    if total_w > capacity:
        return max(0, total_v - (total_w - capacity) * 5)
    return total_v


def run_experiment(n=100):
    weights, values, capacity = generate_knapsack_data(n, scale=2000)
    val_dp, bits_dp = solve_knapsack_dp(weights, values, capacity)

    ag_hard = GeneticAlgorithm(n, fitness_hard_penalty, (weights, values, capacity),
                               pop_size=1000, p_mut=0.001)
    bits_hard, _ = ag_hard.run(iterations=100, selection_type='roulette', crossover_type='one_point')

    ag_soft = GeneticAlgorithm(n, fitness_soft_penalty, (weights, values, capacity),
                               pop_size=1000, p_mut=0.001)
    bits_soft, _ = ag_soft.run(iterations=100, selection_type='ranking', crossover_type='two_point')

    def evaluate(bits):
        w = np.sum(bits * weights)
        return np.sum(bits * values) if w <= capacity else 0

    val_hard = evaluate(bits_hard)
    val_soft = evaluate(bits_soft)

    print(f"{'Metoda':<20} | {'Wartość':<10} | {'Stosunek AG/DP':<15} | {'Zgodność bitowa'}")
    print("-" * 70)
    print(f"{'DP (Dokładne)':<20} | {val_dp:<10} | {'100%':<15} | {'100%'}")
    print(
        f"{'AG (Hard Penalty)':<20} | {val_hard:<10} | {val_hard / val_dp * 100:>13.2f}% | {np.mean(bits_hard == bits_dp) * 100:>13.2f}%")
    print(
        f"{'AG (Soft Penalty)':<20} | {val_soft:<10} | {val_soft / val_dp * 100:>13.2f}% | {np.mean(bits_soft == bits_dp) * 100:>13.2f}%")

    plt.figure(figsize=(10, 6))
    plt.plot(ag_hard.history, label='Hard Penalty (Podstawowy)')
    plt.plot(ag_soft.history, label='Soft Penalty (Rozszerzony)')

    plt.plot(ag_hard.best_history, label='Hard Penalty (Podstawowy-best)')
    plt.plot(ag_soft.best_history, label='Soft Penalty (Rozszerzony-best)')


    plt.title("Porównanie zbieżności algorytmów genetycznych")
    plt.xlabel("Iteracja")
    plt.ylabel("Średnie i Najlepsze Przystosowanie")
    plt.legend()
    plt.grid(True)

    plt.figure(figsize=(10, 5))
    plt.plot(ag_hard.best_history, label='Hard Penalty (Najlepszy)', color='darkblue', linewidth=2)
    plt.plot(ag_soft.best_history, label='Soft Penalty (Najlepszy)', color='darkorange', linewidth=2)


    plt.axhline(y=val_dp, color='red', linestyle='--', label='Rozwiązanie Optymalne (DP)')

    plt.title("Historia najlepszego wyniku w czasie (Best of History)")
    plt.xlabel("Iteracja")
    plt.ylabel("Wartość Przystosowania")
    plt.legend()
    plt.grid(True)

    plt.show()

if __name__ == "__main__":
    run_experiment(n=100)