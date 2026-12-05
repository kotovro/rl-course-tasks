"""Среда практики 1: K-рукий бандит с наградами Бернулли.

Студенту нужно реализовать `BernoulliBandit.pull` — единственное место, где среда
отдаёт награду (задание 1). Всё остальное здесь зафиксировано, потому что на это
опираются `experiment.py` и `check.py`: интерфейс, детерминированность по seed,
форма ответа.
"""

from __future__ import annotations

import numpy as np


class BernoulliBandit:
    """Бандит: рука ``a`` даёт награду 1 с вероятностью ``means[a]`` и 0 иначе.

    Параметры
    ---------
    means : array-like, форма (K,)
        Средние наград рук, каждое строго между 0 и 1.
    seed : int
        Сид генератора. Один и тот же сид даёт одну и ту же последовательность
        наград — на этом держится воспроизводимость экспериментов.

    Атрибуты
    --------
    means : np.ndarray, форма (K,)
    K : int
        Число рук.
    mu_star : float
        ``max(means)`` — среднее лучшей руки.
    rng : np.random.Generator
    """

    def __init__(self, means, seed: int = 0):
        self.means = np.asarray(means, dtype=float)
        if self.means.ndim != 1 or self.means.size < 2:
            raise ValueError("means должен быть одномерным массивом длины K >= 2")
        if np.any((self.means <= 0.0) | (self.means >= 1.0)):
            raise ValueError("все средние должны лежать строго в (0, 1)")
        self.K = int(self.means.size)
        self.mu_star = float(self.means.max())
        self.rng = np.random.default_rng(seed)

    def pull(self, actions):
        """Вернуть награды за действия ``actions``.

        Параметры
        ---------
        actions : int или np.ndarray формы (R,)
            Индексы выбранных рук (R — число параллельных прогонов).

        Возврат
        -------
        np.ndarray формы (R,) из 0.0 и 1.0.

        Задание 1. Награда руки ``a`` равна 1 с вероятностью ``means[a]``.
        Требования, которые проверит ``check.py``:

        * значения только 0.0 и 1.0, форма совпадает с ``actions``;
        * средние по многим выборам сходятся к ``means[a]``;
        * используется именно ``self.rng`` (а не ``np.random``) — иначе
          эксперимент перестанет быть воспроизводимым.
        """
        raise NotImplementedError("задание 1: реализуйте BernoulliBandit.pull")
