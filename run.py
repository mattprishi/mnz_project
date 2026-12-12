import csv
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from model import CALENDARS, PRICES, T, THRESHOLDS, dp_rule, optimize, threshold_rule
from prepare_data import OUTPUT, prepare
from simulator import BETA, REPEATS, RETENTION, SEEDS, SENSITIVITY, Paths, Trace, delay, generate, metrics, profit, simulate


OUT = Path("results/week2")
LOCK = OUT / "settings.json"
FILES = ["prepare_data.py", "model.py", "simulator.py", "run.py", "requirements.txt", "docs/plan.md"]


class Evenings(NamedTuple):
    dates: np.ndarray
    prior: np.ndarray
    base: np.ndarray


def read(split):
    with (OUTPUT / f"{split}.csv").open() as stream:
        rows = list(csv.reader(stream))[1:]
    dates = np.array([row[0] for row in rows], dtype="datetime64[D]")
    numbers = np.array([row[1:] for row in rows], dtype=int)
    return Evenings(dates, numbers[:, 0], numbers[:, 1:])


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def hashes():
    paths = FILES + [OUTPUT / f"{part}.csv" for part in ("train", "validation")]
    return {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


def group_ids(data, cutoff):
    return (data.prior > cutoff).astype(int)


def training_groups(train, cutoff):
    groups = group_ids(train, cutoff)
    return [train.base[groups == g] for g in (0, 1)]


def flows(data, groups, histories, **scenario):
    means = np.array([history.mean(axis=0) for history in histories])
    return generate(data.base, means[groups], **scenario)


def price_string(calendar):
    return " ".join(str(PRICES[i]) for i in calendar)


def tune(validation_paths, groups, histories, q, candidates):
    scores = np.array([profit(simulate(validation_paths, q, calendar), q).mean(axis=1)
                       for calendar in CALENDARS])
    settings = {}
    for g, label in [(None, "pooled"), (0, "low"), (1, "high")]:
        mask = np.ones(len(groups), dtype=bool) if g is None else groups == g
        values = scores[:, mask].mean(axis=1)
        for calendar, value in zip(CALENDARS, values):
            candidates.append(dict(split="validation", q=q, group=label, method="calendar",
                                   parameter=price_string(calendar), days=mask.sum(), profit=value))
        chosen = CALENDARS[np.argmax(np.round(values, 10))]
        if g is None:
            settings[label] = chosen
            continue

        sub = Paths(validation_paths.base[:, mask], validation_paths.bonus[:, :, mask])
        values = []
        for a in THRESHOLDS:
            trace = simulate(sub, q, threshold_rule(histories[g], a))
            values.append(profit(trace, q).mean())
            candidates.append(dict(split="validation", q=q, group=label, method="threshold",
                                   parameter=a, days=mask.sum(), profit=values[-1]))
        _, fixed, dp_profit, fixed_profit = optimize(histories[g], q)
        settings[label] = dict(calendar=chosen, threshold=THRESHOLDS[np.argmax(np.round(values, 10))],
                               open_loop=fixed, dp_model_profit=round(float(dp_profit), 6),
                               open_loop_model_profit=round(float(fixed_profit), 6))
    return settings


def policies(histories, settings, q):
    rules = {"full": [(0,) * T] * 2, "fixed": [(0, 0, 0, 0, 3, 3)] * 2,
             "pooled": [settings["pooled"]] * 2}
    for name in ("calendar", "open_loop"):
        rules[name] = [settings[label][name] for label in ("low", "high")]
    rules["threshold"] = [threshold_rule(x, settings[label]["threshold"])
                          for x, label in zip(histories, ("low", "high"))]
    rules["dp"] = [dp_rule(optimize(x, q)[0]) for x in histories]
    return rules


def evaluate(paths, groups, rules, q, wait_split=None):
    results = {}
    for name, pair in rules.items():
        current = paths
        if wait_split and name not in ("threshold", "dp"):
            current = delay(paths, np.array(pair)[groups], wait_split)
        trace = Trace(np.empty_like(paths.base), np.empty_like(paths.base))
        for g, rule in enumerate(pair):
            mask = groups == g
            subset = Paths(current.base[:, mask], current.bonus[:, :, mask])
            part = simulate(subset, q, rule)
            trace.prices[:, mask] = part.prices
            trace.sales[:, mask] = part.sales
        results[name] = metrics(trace, q)
    return results


def summarize(results, **labels):
    for name, stats in results.items():
        row = dict(**labels, method=name, days=len(stats["profit"]), repeats=REPEATS,
                   profit_sd=stats["profit"].std(ddof=1))
        for key, values in stats.items():
            row[key] = values.max() if key.endswith("_excess") else values.mean()
        yield row


def main():
    prepare()
    train, validation = read("train"), read("validation")
    cutoff = int(np.median(train.prior))
    sizes = np.quantile(train.base.sum(axis=1), [.25, .50, .75]).astype(int).tolist()
    histories = training_groups(train, cutoff)
    groups = {name: group_ids(data, cutoff) for name, data in [("train", train), ("validation", validation)]}
    paths = {name: flows(data, groups[name], histories, split=name)
             for name, data in [("train", train), ("validation", validation)]}
    settings = dict(prior_cutoff=cutoff, sizes=sizes, beta=BETA, repeats=REPEATS, seeds=SEEDS,
                    retention=RETENTION, sensitivity=SENSITIVITY, bootstrap_seed=202614,
                    bootstrap_samples=2000, hashes=hashes(), policies={})
    table, candidates = [], []
    for q in sizes:
        choice = tune(paths["validation"], groups["validation"], histories, q, candidates)
        settings["policies"][str(q)] = choice
        rules = policies(histories, choice, q)
        for split in paths:
            results = evaluate(paths[split], groups[split], rules, q)
            table.extend(summarize(results, split=split, q=q))

    OUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUT / "metrics.csv", table)
    save_csv(OUT / "validation_grid.csv", candidates)
    LOCK.write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
