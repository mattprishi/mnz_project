from itertools import combinations
from math import exp

import numpy as np


PRICES = np.array([100, 90, 80, 67])
T = 6
LIMIT = 2
COST = 40
WASTE = 5
BETA = 0.8
THRESHOLDS = [round(0.60 + 0.02 * j, 2) for j in reversed(range(64))]


def calendars():
    # Индекс цены растёт при снижении цены. Меньший индекс предпочтителен при равенстве.
    paths = []
    for n in range(LIMIT + 1):
        for times in combinations(range(T), n):
            for levels in combinations(range(1, len(PRICES)), n):
                path = np.zeros(T, dtype=int)
                for t, level in zip(times, levels):
                    path[t:] = level
                paths.append(tuple(path.tolist()))
    return sorted(paths)


CALENDARS = calendars()


def demand_pmf(history, q):
    """Распределение min(D, Q) в каждом интервале и при каждой цене."""
    pmf = np.empty((T, len(PRICES), q + 1))
    for t, base in enumerate(history.T):
        observed = np.bincount(np.minimum(base, q), minlength=q + 1) / len(base)
        for level, price in enumerate(PRICES):
            rate = BETA * base.mean() * (100 - price) / 33
            extra = np.empty(q)
            extra[0] = exp(-rate)
            for x in range(1, q):
                extra[x] = extra[x - 1] * rate / x
            head = np.convolve(observed, extra)[:q]
            pmf[t, level, :q] = head
            pmf[t, level, q] = max(0, 1 - head.sum())
    return pmf


def optimize(history, q):
    """Обратный ход Беллмана и лучшая фиксированная последовательность в той же модели."""
    pmf = demand_pmf(history, q)
    stock = np.arange(q + 1)
    sales = np.minimum(stock[:, None], stock[None, :])
    balance = stock[:, None] - sales
    shape = (q + 1, len(PRICES), LIMIT + 1)
    policy = np.empty((T, *shape), dtype=int)
    terminal = -WASTE * stock
    value = np.broadcast_to(terminal[:, None, None], shape)
    for t in reversed(range(T)):
        current = np.empty(shape)
        for last in range(len(PRICES)):
            for used in range(LIMIT + 1):
                actions = [last] if used == LIMIT else range(last, len(PRICES))
                returns = []
                for action in actions:
                    future = value[balance, action, used + (action > last)]
                    returns.append((PRICES[action] * sales + future) @ pmf[t, action])
                current[:, last, used] = np.max(returns, axis=0)
                policy[t, :, last, used] = last + np.argmax(np.round(returns, 10), axis=0)
        value = current

    scores = []
    for calendar in CALENDARS:
        fixed = terminal
        for t in reversed(range(T)):
            level = calendar[t]
            fixed = (PRICES[level] * sales + fixed[balance]) @ pmf[t, level]
        scores.append(fixed[q])
    best = np.argmax(np.round(scores, 10))
    return policy, CALENDARS[best], value[q, 0, 0] - COST * q, scores[best] - COST * q


def threshold_rule(history, a):
    remaining = history.mean(axis=0)[::-1].cumsum()[::-1]

    def decide(t, stock, last, used):
        cutoffs = a * remaining[t] * np.array([1., 1.25, 1.5])
        target = np.searchsorted(cutoffs, stock, side="left")
        return np.where(used < LIMIT, np.maximum(last, target), last)

    return decide


def dp_rule(policy):
    def decide(t, stock, last, used):
        return policy[t, stock, last, used]

    return decide
