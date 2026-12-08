"""Algoritma Genetika (GA) untuk seleksi fitur, diimplementasi dari nol (NumPy).

Representasi : kromosom biner, panjang = jumlah fitur. 1 = fitur dipakai.
Seleksi      : tournament selection
Crossover    : uniform crossover
Mutasi       : bit-flip
Elitisme     : individu terbaik langsung dibawa ke generasi berikutnya
"""
import numpy as np
import pandas as pd


class GeneticFeatureSelector:
    def __init__(self, fitness_fn, n_features, pop_size=30, n_generations=30,
                 crossover_rate=0.8, mutation_rate=None, tournament_size=3,
                 elite_size=2, init_prob=0.5, random_state=None):
        self.fitness_fn = fitness_fn
        self.n = n_features
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.pc = crossover_rate
        self.pm = mutation_rate if mutation_rate is not None else 1.0 / n_features
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.init_prob = init_prob
        self.rng = np.random.default_rng(random_state)
        self._cache = {}

    # ---- utilitas -------------------------------------------------------
    def _repair(self, ind):
        """Kromosom kosong (tanpa fitur) tidak valid -> nyalakan 1 bit acak."""
        if ind.sum() == 0:
            ind[self.rng.integers(self.n)] = 1
        return ind

    def _fitness(self, ind):
        key = tuple(ind)
        if key not in self._cache:          # cache: kromosom sama tidak dihitung ulang
            self._cache[key] = self.fitness_fn(ind)
        return self._cache[key]

    # ---- operator GA ----------------------------------------------------
    def _init_population(self):
        pop = (self.rng.random((self.pop_size, self.n)) < self.init_prob).astype(int)
        return np.array([self._repair(p) for p in pop])

    def _tournament(self, pop, fit):
        idx = self.rng.choice(len(pop), self.tournament_size, replace=False)
        return pop[idx[np.argmax(fit[idx])]].copy()

    def _crossover(self, a, b):
        if self.rng.random() < self.pc:
            m = self.rng.random(self.n) < 0.5
            return np.where(m, a, b), np.where(m, b, a)
        return a.copy(), b.copy()

    def _mutate(self, ind):
        flip = self.rng.random(self.n) < self.pm
        ind[flip] = 1 - ind[flip]
        return self._repair(ind)

    # ---- loop utama -----------------------------------------------------
    def run(self):
        pop = self._init_population()
        history = []
        best_ind, best_fit = None, -np.inf

        for gen in range(self.n_generations + 1):
            fit = np.array([self._fitness(p) for p in pop])
            order = np.argsort(-fit)
            if fit[order[0]] > best_fit:
                best_fit, best_ind = fit[order[0]], pop[order[0]].copy()
            history.append({"generation": gen, "best_fitness": fit.max(),
                            "mean_fitness": fit.mean(),
                            "n_features_best": int(pop[order[0]].sum())})
            if gen == self.n_generations:
                break

            new_pop = [pop[i].copy() for i in order[:self.elite_size]]   # elitisme
            while len(new_pop) < self.pop_size:
                c1, c2 = self._crossover(self._tournament(pop, fit),
                                         self._tournament(pop, fit))
                new_pop.append(self._mutate(c1))
                if len(new_pop) < self.pop_size:
                    new_pop.append(self._mutate(c2))
            pop = np.array(new_pop)

        self.best_mask_, self.best_fitness_ = best_ind, best_fit
        self.history_ = pd.DataFrame(history)
        self.n_evaluations_ = len(self._cache)
        return self
