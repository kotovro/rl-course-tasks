"""Эксперимент практики 1: прогнать стратегии на одном бандите и посчитать regret.

Этот файл менять не нужно — он одинаковый для всех и повторяет рисунок лекции 1
(``fig:regret``): 5 рук со средними 0.90, 0.60, 0.45, 0.30, 0.15, горизонт
T = 10 000 шагов, 300 прогонов, один сид на все стратегии, чтобы кривые были
сравнимы.

Запуск после заданий 1–4:

    python experiment.py          # печатает regret на горизонте и пишет график
    python check.py               # самопроверка заданий

График сохраняется в ``runs/practice01/regret.png`` (папка ``runs/`` в .gitignore,
её и сдавайте).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bandit import BernoulliBandit

# --- настройки лекционного эксперимента (fig:regret) ------------------------
MEANS = np.array([0.90, 0.60, 0.45, 0.30, 0.15])
T = 10_000
RUNS = 300
SEED = 20261013
CHECKPOINTS = np.arange(25, T + 1, 25)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "practice01"


def simulate(policy, means=MEANS, T=T, runs=RUNS, seed=SEED, return_counts=False):
    """Прогнать ``policy`` на бандите ``means`` и вернуть накопленный regret.

    Возврат
    -------
    regret : np.ndarray формы (T + 1,)
        ``regret[t]`` — средний по прогонам накопленный regret после ``t`` шагов,
        то есть ``(1/R) * sum_r sum_{s<=t} (μ* - μ_{A_s})``.
    counts : np.ndarray формы (runs, K) — только если ``return_counts=True``.
    """
    bandit = BernoulliBandit(means, seed)
    K = bandit.K
    counts = np.zeros((runs, K))
    sums = np.zeros((runs, K))
    rows = np.arange(runs)
    regret = np.zeros(T + 1)

    for t in range(1, T + 1):
        actions = np.asarray(policy.choose(t, counts, sums, bandit.rng))
        if actions.shape != (runs,):
            raise ValueError(
                f"на шаге {t} стратегия вернула форму {actions.shape}, ожидалась ({runs},)"
            )
        if not np.issubdtype(actions.dtype, np.integer):
            raise ValueError(f"на шаге {t} стратегия вернула dtype {actions.dtype}, нужен целый")
        if actions.min() < 0 or actions.max() >= K:
            raise ValueError(f"на шаге {t} стратегия вернула руку вне [0, {K})")

        rewards = np.asarray(bandit.pull(actions), dtype=float)
        if rewards.shape != (runs,):
            raise ValueError(
                f"BernoulliBandit.pull вернул форму {rewards.shape}, ожидалась ({runs},)"
            )
        counts[rows, actions] += 1
        sums[rows, actions] += rewards
        regret[t] = regret[t - 1] + np.mean(bandit.mu_star - bandit.means[actions])

    return (regret, counts) if return_counts else regret


def run_all(verbose=True):
    """Прогнать четыре стратегии лекции и вернуть {имя: regret[T+1]}."""
    from policies import EpsilonGreedy, Greedy, UCB1

    policies = {
        "жадная": Greedy(),
        "ε=0.3": EpsilonGreedy(0.3),
        "ε=0.05": EpsilonGreedy(0.05),
        "UCB1": UCB1(),
    }
    curves = {}
    for name, policy in policies.items():
        curves[name] = simulate(policy)
        if verbose:
            print(f"{name:>8}: regret при T={T} — {curves[name][-1]:7.1f}")
    return curves


def plot(curves, path=OUT / "regret.png"):
    """Нарисовать кривые regret и сохранить PNG. Нужен matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ts = np.arange(curves[next(iter(curves))].size)
    for name, regret in curves.items():
        ax.plot(ts, regret, label=name, linewidth=1.6)
    ax.set_xlabel("шаг t")
    ax.set_ylabel("накопленный regret  $\\mathrm{Reg}_t$")
    ax.set_title("Практика 1: regret стратегий на бандите лекции 1")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    curves = run_all()
    print(f"график: {plot(curves)}")
