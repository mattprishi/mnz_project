from typing import NamedTuple

import numpy as np

from model import BETA, COST, LIMIT, PRICES, T, WASTE


REPEATS = 128
SEEDS = {"train": 202611, "validation": 202612, "test": 202613}
RETENTION = [i / 10 for i in reversed(range(11))]
SENSITIVITY = [0., 0.4, 1.2]
# Аргументы одного пуассоновского процесса для всех сравниваемых цен и сценариев.
RATES = sorted({round(b * (100 - p) / 33, 12) for p in PRICES
                for b in [BETA * r for r in RETENTION] + SENSITIVITY})


class Paths(NamedTuple):
    base: np.ndarray
    bonus: np.ndarray


class Trace(NamedTuple):
    prices: np.ndarray
    sales: np.ndarray


def generate(observed, means, split, beta=BETA, retention=1., stress="base"):
    """Размерности потока: интервал × дата × повтор. Для добавки сначала идёт индекс цены."""
    rng = np.random.default_rng(SEEDS[split])
    shape = (T, len(observed), REPEATS)
    x = observed.T[:, :, None]
    base = np.broadcast_to(x, shape)
    if stress == "dispersion":
        base = np.where(np.arange(REPEATS) < REPEATS // 2, x // 2, 2 * x - x // 2)

    exposure = x if stress == "local" else means.T[:, :, None]
    levels = np.round(beta * retention * (100 - PRICES) / 33, 12)
    bonus = {}
    total = np.zeros(shape, dtype=int)
    previous = 0.
    for rate in RATES:
        if rate > levels[-1]:
            break
        total += rng.poisson((rate - previous) * exposure, size=shape)
        if rate in levels:
            bonus[rate] = total.copy()
        previous = rate
    return Paths(base, np.stack([bonus[level] for level in levels]))


def delay(paths, calendar, split, fraction=0.25):
    """Переносим только исходные покупки и только на ближайшую объявленную уценку через 15 минут."""
    rng = np.random.default_rng([SEEDS[split], 1])
    moves = rng.binomial(paths.base[:-1], fraction)
    moves *= (np.diff(calendar, axis=1).T > 0)[:, :, None]
    moved = paths.base.copy()
    moved[1:] += moves
    moved[:-1] -= moves
    return Paths(moved, paths.bonus)


def simulate(paths, q, rule):
    stock = np.full(paths.base.shape[1:], q)
    last = np.zeros_like(stock)
    used = np.zeros_like(stock)
    prices = np.empty_like(paths.base)
    sales = np.empty_like(paths.base)
    days = np.arange(stock.shape[0])[:, None]
    draws = np.arange(stock.shape[1])
    for t in range(T):
        level = rule(t, stock, last, used) if callable(rule) else rule[t]
        level = np.where(stock > 0, level, last)
        prices[t] = PRICES[level]
        demand = paths.base[t] + paths.bonus[level, t, days, draws]
        sales[t] = np.minimum(stock, demand)
        stock = stock - sales[t]
        used = used + (level > last)
        last = level
    return Trace(prices, sales)


def profit(trace, q):
    left = q - trace.sales.sum(axis=0)
    return (trace.prices * trace.sales).sum(axis=0) - COST * q - WASTE * left


def metrics(trace, q):
    prices, sales = trace
    sold = sales.sum(axis=0)
    change = np.diff(prices, axis=0, prepend=100)
    cuts = (change < 0).sum(axis=0)
    daily = {
        "profit": profit(trace, q),
        "revenue": (prices * sales).sum(axis=0),
        "waste": q - sold,
        "waste_pct": 100 * (q - sold) / q,
        "early_pct": 100 * (sales[:-1].sum(axis=0) == q),
        "cuts": cuts,
        "full_price_units": (sales * (prices == 100)).sum(axis=0),
    }
    violations = {
        "stock": np.maximum(sold - q, 0),
        "cuts": np.maximum(cuts - LIMIT, 0),
        "raise": np.maximum(change.max(axis=0), 0),
        "grid": np.minimum.reduce([abs(prices - p) for p in PRICES]).max(axis=0),
    }
    stats = {name: values.mean(axis=1) for name, values in daily.items()}
    audits = {}
    for name, values in violations.items():
        audits[name + "_violation_pct"] = (values > 0).mean(axis=1) * 100
        audits[name + "_excess"] = values.max(axis=1)
    return {**stats, **audits}
