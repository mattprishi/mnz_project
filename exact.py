import csv
from collections import defaultdict
from math import exp

import numpy as np

from model import COST, PRICES, WASTE, optimize
from run import group_ids, read, save_csv, training_groups


def sales_pmf(stock, base, rate):
    """Весь хвост распределения Пуассона даёт один исход, исчерпание запаса."""
    p = exp(-rate)
    tail = 1.
    for extra in range(stock - base):
        yield base + extra, p
        tail -= p
        p *= rate / (extra + 1)
    yield stock, max(0., tail)


def expected_profit(x, mu, q, beta, policy, calendar=None):
    states = {(q, 0, 0): 1.}
    revenue = 0.
    for t, base in enumerate(x):
        following = defaultdict(float)
        for (stock, previous, cuts), mass in states.items():
            level = policy[t, stock, previous, cuts] if calendar is None else calendar[t]
            price = PRICES[level]
            rate = beta * mu[t] * (100 - price) / 33
            for sold, p in sales_pmf(stock, base, rate):
                revenue += mass * p * price * sold
                # После исчерпания запаса будущая выручка и списание равны нулю.
                if sold < stock and p > 0:
                    following[stock - sold, level, cuts + int(level > previous)] += mass * p
        states = following
    waste = sum(stock * mass for (stock, _, _), mass in states.items())
    return revenue - COST * q - WASTE * waste


def exact_check(config, out):
    q = config["sizes"][1]
    beta = config["beta"]
    history = training_groups(read("train"), config["prior_cutoff"])
    test = read("test")
    groups = group_ids(test, config["prior_cutoff"])
    exact = {"dp": [], "calendar": []}
    for g, label in enumerate(("low", "high")):
        policy = optimize(history[g], q)[0]
        calendar = config["policies"][str(q)][label]["calendar"]
        mu = history[g].mean(axis=0)
        for x in test.base[groups == g]:
            exact["dp"].append(expected_profit(x, mu, q, beta, policy))
            exact["calendar"].append(expected_profit(x, mu, q, beta, policy, calendar))
    with (out / "metrics.csv").open() as stream:
        mc = {row["method"]: float(row["profit"]) for row in csv.DictReader(stream)
              if row["split"] == "test" and row["scenario"] == "base"
              and int(row["q"]) == q and float(row["beta"]) == beta and float(row["rho"]) == 1}
    exact["dp_minus_calendar"] = np.subtract(exact["dp"], exact["calendar"])
    mc["dp_minus_calendar"] = mc["dp"] - mc["calendar"]
    rows = [dict(split="test", scenario="base", q=q, beta=beta, rho=1., days=len(values),
                 method=name, exact_profit=np.mean(values), mc_profit=mc[name],
                 exact_minus_mc=np.mean(values) - mc[name]) for name, values in exact.items()]
    save_csv(out / "exact_check.csv", rows)
