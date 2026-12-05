"""Самопроверка практики 1.

Запуск из папки practice01:

    python check.py

Код выхода 0 — все проверки прошли, 1 — что-то не сделано или сделано неверно.
Проверки не заменяют эксперимент: они следят за интерфейсом и за тем, чтобы
стратегии вели себя так, как описано в лекции.
"""

from __future__ import annotations

import sys

import numpy as np

from bandit import BernoulliBandit
from experiment import simulate
from policies import EpsilonGreedy, Greedy, UCB1

failures: list[str] = []


def check(name, fn):
    try:
        fn()
    except NotImplementedError:
        failures.append(name)
        print(f"[TODO] {name}: не реализовано")
    except AssertionError as exc:  # noqa: PERF203
        failures.append(name)
        print(f"[FAIL] {name}: {exc}")
    except Exception as exc:  # noqa: BLE001
        failures.append(name)
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    else:
        print(f"[OK]   {name}")


# --------------------------------------------------------------------------- #
# Задание 1: среда
# --------------------------------------------------------------------------- #
def check_pull_shape_and_values():
    b = BernoulliBandit([0.2, 0.8], seed=1)
    rewards = np.asarray(b.pull(np.array([0, 1, 0, 1])))
    assert rewards.shape == (4,), f"форма {rewards.shape}, ожидалась (4,)"
    assert set(np.unique(rewards)) <= {0.0, 1.0}, f"награды не из {{0, 1}}: {np.unique(rewards)}"


def check_pull_means():
    means = np.array([0.25, 0.5, 0.75])
    b = BernoulliBandit(means, seed=7)
    for a in range(3):
        rewards = np.asarray(b.pull(np.full(40_000, a)))
        got = rewards.mean()
        assert abs(got - means[a]) < 0.03, (
            f"рука {a}: выборочное среднее {got:.3f} вместо {means[a]:.2f}"
        )


def check_pull_reproducible():
    a = BernoulliBandit([0.3, 0.7], seed=42).pull(np.array([0, 1] * 500))
    b = BernoulliBandit([0.3, 0.7], seed=42).pull(np.array([0, 1] * 500))
    c = BernoulliBandit([0.3, 0.7], seed=43).pull(np.array([0, 1] * 500))
    assert np.array_equal(a, b), "один и тот же seed дал разные награды"
    assert not np.array_equal(a, c), "разные seed дали одинаковые награды"


# --------------------------------------------------------------------------- #
# Задания 2–4: стратегии
# --------------------------------------------------------------------------- #
def one_step(policy, counts, sums, t=10, runs=None):
    counts = np.atleast_2d(np.asarray(counts, dtype=float))
    sums = np.atleast_2d(np.asarray(sums, dtype=float))
    if runs is not None and runs != counts.shape[0]:
        counts = np.broadcast_to(counts, (runs, counts.shape[1])).copy()
        sums = np.broadcast_to(sums, (runs, sums.shape[1])).copy()
    rng = np.random.default_rng(0)
    return np.asarray(policy.choose(t, counts, sums, rng))


def check_greedy_picks_best():
    # оценки: 0.2, 0.6, 0.4 — жадная обязана взять руку 1
    actions = one_step(Greedy(), counts=[5, 5, 5], sums=[1, 3, 2], runs=4)
    assert actions.shape == (4,), f"форма {actions.shape}, ожидалась (4,)"
    assert np.all(actions == 1), f"жадная выбрала {actions}, ожидалось [1, 1, 1, 1]"


def check_unvisited_first():
    counts = [[0, 3, 3]]
    sums = [[0.0, 3.0, 3.0]]
    for policy in (Greedy(), EpsilonGreedy(0.1), UCB1()):
        actions = one_step(policy, counts, sums, runs=1)
        assert np.all(actions == 0), (
            f"{type(policy).__name__} не выбрала неисследованную руку: {actions}"
        )


def check_eps_zero_equals_greedy():
    rng = np.random.default_rng(3)
    counts = rng.integers(0, 6, size=(200, 4)).astype(float)
    sums = rng.random((200, 4)) * counts
    greedy = one_step(Greedy(), counts, sums, runs=200)
    eps0 = one_step(EpsilonGreedy(0.0), counts, sums, runs=200)
    assert np.array_equal(greedy, eps0), "ε=0 должна совпадать с жадной стратегией"


def check_eps_one_uniform():
    K, runs = 5, 40_000
    counts = np.zeros((runs, K))
    sums = np.zeros((runs, K))
    actions = np.asarray(EpsilonGreedy(1.0).choose(1, counts, sums, np.random.default_rng(11)))
    freq = np.bincount(actions, minlength=K) / runs
    assert np.all(np.abs(freq - 1 / K) < 0.02), f"ε=1 не равномерна: {np.round(freq, 3)}"


def check_ucb1_learns():
    regret, counts = simulate(UCB1(), means=[0.9, 0.5], T=2_000, runs=50, return_counts=True)
    share = counts[:, 0].sum() / counts.sum()
    assert share > 0.8, f"UCB1 выбрала лучшую руку только в {share:.0%} шагов"
    assert regret[-1] < 200, f"regret UCB1 за 2000 шагов слишком большой: {regret[-1]:.0f}"


def check_experiment_sane():
    short = dict(T=1_000, runs=30)
    ucb = simulate(UCB1(), **short)
    eps03 = simulate(EpsilonGreedy(0.3), **short)
    assert np.all(np.diff(ucb) >= 0), "regret должен быть неубывающим"
    assert ucb[-1] < eps03[-1], (
        f"на горизонте 1000 UCB1 ({ucb[-1]:.0f}) должна быть лучше ε=0.3 ({eps03[-1]:.0f})"
    )


CHECKS = [
    ("среда: форма и значения наград", check_pull_shape_and_values),
    ("среда: средние сходятся к means", check_pull_means),
    ("среда: воспроизводимость по seed", check_pull_reproducible),
    ("жадная: берёт лучшую оценку", check_greedy_picks_best),
    ("все стратегии: неисследованные руки первыми", check_unvisited_first),
    ("ε=0 совпадает с жадной", check_eps_zero_equals_greedy),
    ("ε=1 равномерна", check_eps_one_uniform),
    ("UCB1: находит лучшую руку", check_ucb1_learns),
    ("эксперимент: UCB1 лучше ε=0.3", check_experiment_sane),
]


def main() -> int:
    print("Самопроверка практики 1")
    print("-" * 40)
    for name, fn in CHECKS:
        check(name, fn)
    print("-" * 40)
    if failures:
        print(f"НЕ ГОТОВО: {len(failures)} из {len(CHECKS)} проверок не прошли")
        return 1
    print(f"ГОТОВО: все {len(CHECKS)} проверок прошли")
    return 0


if __name__ == "__main__":
    sys.exit(main())
