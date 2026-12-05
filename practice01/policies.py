"""Стратегии практики 1: жадная, ε-жадная и UCB1 (алгоритмы 1–3 лекции 1).

Общий интерфейс рассчитан на R параллельных прогонов сразу — так эксперимент
считается за секунды, а не за минуты:

    actions = policy.choose(t, counts, sums, rng)     # np.ndarray формы (R,)

где

    t       — номер шага, t = 1, 2, ..., T;
    counts  — (R, K) сколько раз каждая рука выбиралась в каждом прогоне;
    sums    — (R, K) сумма наград, полученных от каждой руки;
    rng     — np.random.Generator (тот же, что у среды).

Правило для неисследованных рук общее у всех трёх алгоритмов: у руки с
``counts == 0`` оценка ``+inf``, поэтому первые K шагов каждая рука выбирается
по одному разу — ровно как в алгоритмах лекции.
"""

from __future__ import annotations

import numpy as np


def _estimates(counts, sums):
    """Выборочные средние μ̂_a = sums / counts; для counts == 0 — +inf."""
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.inf)


class Greedy:
    """Алгоритм 1 лекции: A_t ∈ argmax_a μ̂_a(t−1)."""

    def choose(self, t, counts, sums, rng):
        """Задание 2. Верните массив (R,) индексов рук с максимальной оценкой."""
        raise NotImplementedError("задание 2: реализуйте Greedy.choose")


class EpsilonGreedy:
    """Алгоритм 2 лекции: с вероятностью ε — случайная рука, иначе жадная."""

    def __init__(self, eps: float):
        if not 0.0 <= eps <= 1.0:
            raise ValueError("eps должен лежать в [0, 1]")
        self.eps = float(eps)

    def choose(self, t, counts, sums, rng):
        """Задание 3. С вероятностью ``self.eps`` рука равновероятно случайна,
        иначе — как у жадной стратегии. Случайность берите из ``rng``."""
        raise NotImplementedError("задание 3: реализуйте EpsilonGreedy.choose")


class UCB1:
    """Алгоритм 3 лекции: A_t ∈ argmax_a ( μ̂_a(t−1) + sqrt(2 ln(t−1) / N_a(t−1)) )."""

    def choose(self, t, counts, sums, rng):
        """Задание 4. Верните массив (R,) индексов рук с максимальным индексом
        μ̂_a + бонус. У невыбранных рук индекс ``+inf``.

        Подсказка: ``np.log(max(t - 1, 1))`` и ``np.maximum(counts, 1)`` —
        чтобы не ловить деления на ноль и логарифм нуля.
        """
        raise NotImplementedError("задание 4: реализуйте UCB1.choose")
