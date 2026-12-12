import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from model import PRICES, optimize
from run import LOCK, OUT, read, training_groups


config = json.loads(LOCK.read_text())
q = config["sizes"][1]
hours = ["17:30", "17:45", "18:00", "18:15", "18:30", "18:45"]
ink, teal, ochre = "#172f45", "#006b65", "#b25224"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "axes.titleweight": "bold",
                     "xtick.color": ink, "ytick.color": ink, "axes.titlecolor": ink})
fig, (profile, policy) = plt.subplots(1, 2, figsize=(12.8, 4.9))
fig.subplots_adjust(left=.06, right=.985, top=.79, bottom=.17, wspace=.26)
for ax in (profile, policy):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)

profile.set_title("Продажи по кассе", loc="left", fontsize=16, pad=34)
profile.text(0, 1.046, "В среднем за 15 минут, шт.", transform=profile.transAxes)
for part, color, marker in [("train", teal, "o"), ("validation", ochre, "s")]:
    x = read(part).base
    profile.plot(hours, x.mean(axis=0), marker=marker, lw=2.5, color=color,
                 label=f"{part}  ·  {len(x)} " + ("вечеров" if part == "train" else "вечера"))
profile.set_ylim(0, 4)
profile.set_yticks(range(5))
profile.grid(axis="y", color="#dce4e7")
profile.legend(loc="lower left", frameon=False, ncol=2, fontsize=10)
profile.set_xlabel("Начало интервала", labelpad=12)

history = training_groups(read("train"), config["prior_cutoff"])[0]
levels = optimize(history, q)[0][:, 1:, 0, 0]
policy.set_title("Какую цену выберет ДП", loc="left", fontsize=16, pad=34)
policy.text(0, 1.046, "На train при слабом начале дня и цене 100 до решения", transform=policy.transAxes)
policy.imshow(levels, aspect="auto", interpolation="nearest", vmin=0, vmax=3,
              cmap=ListedColormap(["#e7f2ef", "#aad6cf", "#468982", "#154c53"]))
for t, row in enumerate(levels):
    for level in np.unique(row):
        center = np.where(row == level)[0].mean()
        policy.text(center, t, PRICES[level], ha="center", va="center",
                    color=ink if level < 2 else "white", fontweight="bold")
policy.set_yticks(range(6), hours)
policy.set_xticks(np.arange(0, q, 2), np.arange(1, q + 1, 2))
policy.set_xlabel("Остаток к началу интервала, шт.", labelpad=12)
fig.savefig(OUT / "profile.png", dpi=170)
