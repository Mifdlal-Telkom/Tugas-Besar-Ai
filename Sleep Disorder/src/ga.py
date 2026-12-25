from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_score

from .config import (
    GA_CROSSOVER_RATE, GA_ELITISM, GA_K_VALUES, GA_MUTATION_RATE,
    GA_POPULATION_SIZE, GA_GENERATIONS, RANDOM_STATE,
)
from .models import build_knn_pipeline


@dataclass
class GAResult:
    selected_features: list[str]
    best_k: int
    best_cv_macro_f1: float
    best_fitness: float
    history: list[dict]


class GeneticFeatureKOptimizer:
    """Algoritma Genetika untuk memilih fitur mentah dan nilai K secara bersamaan.

    Kromosom = [gen biner untuk fitur..., gen pilihan nilai K].
    Fitness = rata-rata Macro-F1 dari validasi silang berstrata dikurangi
    penalti kecil berdasarkan jumlah fitur yang dipilih.
    Seluruh preprocessing berada di dalam pipeline validasi silang.
    """

    def __init__(
        self,
        population_size: int = GA_POPULATION_SIZE,
        generations: int = GA_GENERATIONS,
        k_values: Sequence[int] = GA_K_VALUES,
        cv_splits: int = 3,
        crossover_rate: float = GA_CROSSOVER_RATE,
        mutation_rate: float = GA_MUTATION_RATE,
        elitism: int = GA_ELITISM,
        random_state: int = RANDOM_STATE,
    ):
        if population_size < 4:
            raise ValueError("Ukuran populasi minimal 4.")
        if generations < 1:
            raise ValueError("Jumlah generasi minimal 1.")
        if not k_values:
            raise ValueError("Daftar kandidat nilai K tidak boleh kosong.")
        self.population_size = population_size
        self.generations = generations
        self.k_values = list(k_values)
        self.cv_splits = cv_splits
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism = elitism
        self.random_state = random_state
        self.cache = {}

    def _repair(self, chromosome: np.ndarray, n_features: int) -> np.ndarray:
        chromosome = chromosome.astype(int).copy()
        if chromosome[:n_features].sum() == 0:
            chromosome[random.randrange(n_features)] = 1
        chromosome[-1] = int(np.clip(chromosome[-1], 0, len(self.k_values) - 1))
        return chromosome

    def _score(self, chromosome, X, y, cv, groups=None):
        chromosome = self._repair(chromosome, X.shape[1])
        selected_idx = np.flatnonzero(chromosome[:-1])
        selected = tuple(X.columns[selected_idx].tolist())
        k = self.k_values[int(chromosome[-1])]
        cache_key = (selected, k)
        if cache_key in self.cache:
            return self.cache[cache_key]

        X_subset = X.loc[:, list(selected)]
        pipeline = build_knn_pipeline(X_subset, k=k)
        scores = cross_val_score(
            pipeline, X_subset, y,
            scoring="f1_macro",
            cv=cv,
            groups=groups,
            n_jobs=1,
            error_score="raise",
        )
        cv_f1 = float(np.mean(scores))
        # Penalti kompleksitas kecil mendorong pemilihan fitur lebih sedikit ketika skor CV sama.
        penalty = 0.005 * (len(selected) / X.shape[1])
        fitness = cv_f1 - penalty
        result = (fitness, cv_f1, list(selected), k)
        self.cache[cache_key] = result
        return result

    def _tournament(self, population, fitness_values, rng, size=3):
        candidates = rng.choice(len(population), size=min(size, len(population)), replace=False)
        winner = max(candidates, key=lambda i: fitness_values[i])
        return population[winner].copy()

    def _crossover(self, parent_a, parent_b, rng):
        if rng.random() >= self.crossover_rate:
            return parent_a.copy(), parent_b.copy()
        mask = rng.random(len(parent_a)) < 0.5
        child_a = np.where(mask, parent_a, parent_b)
        child_b = np.where(mask, parent_b, parent_a)
        return child_a, child_b

    def _mutate(self, chromosome, rng, n_features):
        child = chromosome.copy()
        for i in range(n_features):
            if rng.random() < self.mutation_rate:
                child[i] = 1 - child[i]
        if rng.random() < self.mutation_rate:
            child[-1] = int(rng.integers(0, len(self.k_values)))
        return self._repair(child, n_features)

    def fit(self, X: pd.DataFrame, y: pd.Series, groups=None) -> GAResult:
        if X.shape[1] < 2:
            raise ValueError("Algoritma Genetika memerlukan minimal dua fitur.")
        min_class = int(y.value_counts().min())
        n_splits = min(self.cv_splits, min_class)
        if n_splits < 2:
            raise ValueError("Jumlah data pada kelas terkecil tidak mencukupi untuk validasi silang.")

        self.cache = {}
        rng = np.random.default_rng(self.random_state)
        random.seed(self.random_state)
        n_features = X.shape[1]
        population = []
        for _ in range(self.population_size):
            bits = rng.integers(0, 2, size=n_features)
            k_gene = rng.integers(0, len(self.k_values))
            population.append(self._repair(np.append(bits, k_gene), n_features))

        if groups is None:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        else:
            if pd.Series(groups).nunique() < n_splits:
                raise ValueError("Jumlah kelompok unik lebih sedikit daripada jumlah lipatan validasi GA.")
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        history = []
        best_overall = None

        for generation in range(self.generations):
            scored = [self._score(ch, X, y, cv, groups=groups) for ch in population]
            fitness_values = [item[0] for item in scored]
            best_idx = int(np.argmax(fitness_values))
            gen_best = scored[best_idx]

            if best_overall is None or gen_best[0] > best_overall[0]:
                best_overall = gen_best

            history.append({
                "generation": generation + 1,
                "best_fitness": float(gen_best[0]),
                "best_cv_macro_f1": float(gen_best[1]),
                "mean_fitness": float(np.mean(fitness_values)),
                "selected_feature_count": int(len(gen_best[2])),
                "best_k": int(gen_best[3]),
            })

            ranked = sorted(range(len(population)), key=lambda i: fitness_values[i], reverse=True)
            next_population = [population[i].copy() for i in ranked[:self.elitism]]

            while len(next_population) < self.population_size:
                parent_a = self._tournament(population, fitness_values, rng)
                parent_b = self._tournament(population, fitness_values, rng)
                child_a, child_b = self._crossover(parent_a, parent_b, rng)
                child_a = self._mutate(child_a, rng, n_features)
                child_b = self._mutate(child_b, rng, n_features)
                next_population.append(child_a)
                if len(next_population) < self.population_size:
                    next_population.append(child_b)

            population = next_population

        assert best_overall is not None
        return GAResult(
            selected_features=best_overall[2],
            best_k=int(best_overall[3]),
            best_cv_macro_f1=float(best_overall[1]),
            best_fitness=float(best_overall[0]),
            history=history,
        )
