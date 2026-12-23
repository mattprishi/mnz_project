import hashlib
import json
from pathlib import Path

import numpy as np

from exact import exact_check
from prepare_data import prepare
from run import LOCK, evaluate, flows, group_ids, hashes, policies, read, save_csv, summarize, training_groups


WEEK2_SETTINGS = "60ecb530a677198f7cc359d04d003c0b3dd9800c6f3fddc791f4e21adf8d426a"
OUT = Path("results/week3")
PAIRS = [("dp", base) for base in ("calendar", "open_loop", "full", "fixed", "pooled", "threshold")]
PAIRS.append(("threshold", "calendar"))


def frozen():
    if hashlib.sha256(LOCK.read_bytes()).hexdigest() != WEEK2_SETTINGS:
        raise ValueError("Настройки отличаются от коммита 493de01")
    config = json.loads(LOCK.read_text())
    if hashes() != config["hashes"]:
        raise ValueError("Код, план или входные выборки отличаются от настроек недели 2")
    return config


def bootstrap_weights(dates, config):
    monday = dates - (dates.astype(int) + 3) % 7
    weeks, index = np.unique(monday, return_inverse=True)
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = rng.integers(len(weeks), size=(config["bootstrap_samples"], len(weeks)))
    counts = np.zeros_like(draws)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    weights = counts[:, index]
    return weeks, index, weights / weights.sum(axis=1, keepdims=True)


def paired(results, weights, **labels):
    for method, baseline in PAIRS:
        a, b = results[method], results[baseline]
        delta = a["profit"] - b["profit"]
        # Сначала берём разность в одной и той же дате, затем перевыбираем недели целиком.
        low, high = np.quantile((weights * delta).sum(axis=1), [.025, .975])
        yield dict(**labels, method=method, reference=baseline, days=len(delta),
                   profit_delta=delta.mean(), ci_low=low, ci_high=high,
                   win_pct=100 * np.mean(delta > 0), tie_pct=100 * np.mean(delta == 0),
                   revenue_delta=(a["revenue"] - b["revenue"]).mean(),
                   waste_delta=(a["waste"] - b["waste"]).mean(),
                   early_pp=(a["early_pct"] - b["early_pct"]).mean(),
                   full_price_delta=(a["full_price_units"] - b["full_price_units"]).mean())


def scenarios(data, groups, histories, split, config):
    beta = config["beta"]
    medium = config["sizes"][1]
    normal = flows(data, groups, histories, split=split)
    rules = {q: policies(histories, config["policies"][str(q)], q) for q in config["sizes"]}
    standard = {q: evaluate(normal, groups, rules[q], q) for q in rules}
    for rho in config["retention"]:
        if rho < 1:
            reduced = flows(data, groups, histories, split=split, retention=rho)
        for q in rules:
            results = standard[q].copy()
            if rho < 1:
                adaptive = {name: rules[q][name] for name in ("dp", "threshold")}
                results.update(evaluate(reduced, groups, adaptive, q))
            yield dict(split=split, scenario="base", q=q, beta=beta, rho=rho), results

    for b in config["sensitivity"]:
        paths = flows(data, groups, histories, split=split, beta=b)
        yield dict(split=split, scenario="response", q=medium, beta=b, rho=1.), evaluate(
            paths, groups, rules[medium], medium)
    for stress in ["local", "dispersion", "waiting"]:
        paths = flows(data, groups, histories, split=split, stress=stress)
        wait_split = split if stress == "waiting" else None
        yield dict(split=split, scenario=stress, q=medium, beta=beta, rho=1.), evaluate(
            paths, groups, rules[medium], medium, wait_split=wait_split)


def experiment(split, config, out):
    history = training_groups(read("train"), config["prior_cutoff"])
    data = read(split)
    groups = group_ids(data, config["prior_cutoff"])
    weeks, index, weights = bootstrap_weights(data.dates, config)
    comparisons, summary, weekly = [], [], []
    for labels, results in scenarios(data, groups, history, split, config):
        summary.extend(summarize(results, **labels))
        comparisons.extend(paired(results, weights, **labels))
        if labels["scenario"] == "base" and labels["rho"] == 1:
            delta = results["dp"]["profit"] - results["calendar"]["profit"]
            for j, week in enumerate(weeks):
                weekly.append(dict(split=split, q=labels["q"], monday=str(week),
                                   days=(index == j).sum(), sum_delta=delta[index == j].sum()))

    profile = []
    for g, label in [(0, "low"), (1, "high"), (None, "all")]:
        mask = groups == g if g is not None else np.ones(len(groups), dtype=bool)
        x = data.base[mask]
        profile.append(dict(split=split, group=label, days=len(x), weeks=len(np.unique(index[mask])),
                            mean=x.sum(axis=1).mean(), sd=x.sum(axis=1).std(ddof=1),
                            zero_dates=(x.sum(axis=1) == 0).sum()))
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "metrics.csv", summary)
    save_csv(out / "paired.csv", comparisons)
    save_csv(out / "weekly.csv", weekly)
    save_csv(out / "observed.csv", profile)


if __name__ == "__main__":
    prepare()
    config = frozen()
    experiment("test", config, OUT)
    exact_check(config, OUT)
