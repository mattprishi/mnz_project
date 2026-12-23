from functools import lru_cache
from pathlib import Path

from experiment import frozen
from model import LIMIT, PRICES, T, WASTE, demand_pmf, dp_rule, optimize
from prepare_data import prepare
from run import flows, group_ids, read, save_csv, training_groups
from simulator import Paths, simulate


def evening_example():
    """Первый вечер валидации, первый повтор, медианная партия."""
    config = frozen()
    q = config["sizes"][1]
    cutoff = config["prior_cutoff"]
    histories = training_groups(read("train"), cutoff)
    days = read("validation")
    groups = group_ids(days, cutoff)
    paths = flows(days, groups, histories, split="validation")
    first = Paths(paths.base[:, :1, :1], paths.bonus[:, :, :1, :1])
    history = histories[groups[0]]
    trace = simulate(first, q, dp_rule(optimize(history, q)[0]))
    pmf = demand_pmf(history, q)

    @lru_cache(None)
    def value(t, stock, price, budget):
        if t == T:
            return -WASTE * stock
        return max(options(t, stock, price, budget).values())

    def options(t, stock, price, budget):
        scores = {}
        for level, offer in enumerate(PRICES):
            left = budget - int(offer < price)
            if offer > price or left < 0:
                continue
            total = 0.
            for demand, probability in enumerate(pmf[t, level]):
                sold = min(stock, demand)
                total += probability * (offer * sold + value(t + 1, stock - sold, offer, left))
            scores[offer] = total
        return scores

    stock, price, budget = q, PRICES[0], LIMIT
    for t in range(T):
        scores = options(t, stock, price, budget)
        chosen = trace.prices[t, 0, 0]
        sold = trace.sales[t, 0, 0]
        hour, minute = divmod(17 * 60 + 30 + 15 * t, 60)
        yield dict(date=str(days.dates[0]), time=f"{hour:02}:{minute:02}", stock=stock,
                   cuts_left=budget, price=chosen, base=days.base[0, t], sold=sold,
                   remaining=stock - sold, **{f"value_{p}": scores.get(p, "") for p in PRICES})
        stock -= sold
        budget -= int(chosen < price)
        price = chosen


if __name__ == "__main__":
    prepare()
    save_csv(Path("defense/evening.csv"), list(evening_example()))
