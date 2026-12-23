import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from experiment import OUT


with (OUT / "paired.csv").open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["scenario"] == "base" and r["method"] == "dp"]

ink, teal, amber, gray = "#172f45", "#006b65", "#b25224", "#42546a"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "axes.titleweight": "bold",
                     "xtick.color": ink, "ytick.color": ink, "axes.titlecolor": ink,
                     "font.size": 11, "axes.labelpad": 9})


def style(ax, direction):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis=direction, color="#e1e9ed")
    ax.set_axisbelow(True)


fig, ax = plt.subplots(figsize=(11.5, 3.8))
fig.subplots_adjust(left=.272, right=.78, bottom=.22, top=.94)
style(ax, "x")
names = {"pooled": "Общее расписание", "calendar": "Расписание по типу дня",
         "full": "Цена 100", "fixed": "Цена 67 с 18:30",
         "threshold": "Порог по остатку", "open_loop": "Расписание из модели ДП"}
ax.axvline(0, color=gray, lw=1.1)
for row in rows:
    if int(row["q"]) != 17 or float(row["rho"]) != 1:
        continue
    base = row["reference"]
    value, low, high = (float(row[key]) for key in ["profit_delta", "ci_low", "ci_high"])
    color = {"calendar": teal, "open_loop": amber}.get(base, gray)
    y = list(names).index(base)
    ax.plot([low, high], [y, y], color=color, lw=2.3)
    ax.scatter(value, y, s=76, color=color, edgecolor="white", zorder=3)
    label = f"{value:+.1f}   [{low:.1f}   {high:.1f}]".replace(".", ",").replace("   ", "    ", 1)
    ax.text(1.02, y, label, transform=ax.get_yaxis_transform(), va="center", color=color, weight="bold")
ax.set_yticks(range(len(names)), labels=names.values())
ax.set(xlim=(-2, 120), ylim=(len(names) - .55, -.45), xlabel="Прибыль ДП минус прибыль другого правила, усл. ед. за вечер")
fig.savefig(OUT / "comparisons.png", dpi=210)
plt.close(fig)

fig, (main, other) = plt.subplots(1, 2, figsize=(12, 4.9))
fig.subplots_adjust(left=.065, right=.982, top=.79, bottom=.19, wspace=.23)
for ax in (main, other):
    style(ax, "y")
    ax.axhline(0, color=ink, lw=1.2)
    ax.set(xlim=(-1, 101), xticks=range(0, 101, 20), xlabel="Потеря дополнительного спроса")
    ax.xaxis.set_major_formatter(PercentFormatter(100))
for q, color, marker in [(11, amber, "s"), (17, teal, "o"), (24, gray, "^")]:
    sample = [r for r in rows if int(r["q"]) == q and r["reference"] == "calendar"]
    x, y, low, high = np.array([[float(r[key]) for key in ("rho", "profit_delta", "ci_low", "ci_high")]
                               for r in sample]).T
    lost = 100 * (1 - x)
    other.plot(lost, y, marker=marker, lw=2, color=color, label=f"{q} шт.", ms=5)
    if q == 17:
        main.fill_between(lost, low, high, color=teal, alpha=.13, edgecolor="none")
        main.plot(lost, y, marker=marker, lw=2.4, ms=5.5, color=teal)
        for i, offset in [(5, (0, 12)), (6, (5, -17))]:
            main.annotate(f"{y[i]:+.2f}".replace(".", ","), (lost[i], y[i]), xytext=offset,
                          textcoords="offset points", ha="center", color=teal, weight="bold")
main.set_ylim(-95, 70)
other.set_ylim(-115, 170)
main.set_title("Партия из 17 багетов", loc="left", fontsize=15, pad=35)
other.set_title("Три размера партии", loc="left", fontsize=15, pad=35)
main.text(0, 1.05, "Разность прибыли и 95%-й интервал, усл. ед.", transform=main.transAxes)
other.text(0, 1.05, "Средняя разность прибыли за вечер, усл. ед.", transform=other.transAxes)
other.legend(loc="upper right", ncol=3, frameon=False, handlelength=1.2, columnspacing=1.2)
fig.savefig(OUT / "retention.png", dpi=210)
