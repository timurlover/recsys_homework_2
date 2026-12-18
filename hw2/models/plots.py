import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


INK, GRAY, BLUE, TEAL, GOLD = "#172E47", "#8496AD", "#426DAD", "#007D73", "#B45827"
STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlepad": 14,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#C9D4E1",
    "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
    "grid.color": "#E5EBF1", "grid.linewidth": 0.9,
}


def _integer(x, _=None):
    return f"{x:,.0f}".replace(",", " ")


def _format_axes(ax, grid):
    ax.tick_params(which="both", length=0, pad=6)
    ax.grid(axis=grid)
    ax.yaxis.set_major_formatter(FuncFormatter(_integer))


def plot_eda(data):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.8), layout="constrained",
                                 width_ratios=(.85, 1.2, 1.1))
        fig.get_layout_engine().set(wspace=.07)
        for ax in axes:
            _format_axes(ax, "y")

        ax = axes[0]
        counts = data.sizes.loc["После отбора пользователей", ["0", "1"]].to_numpy()
        bars = ax.bar(["0", "1"], counts / 1e6, width=.58, color=[GRAY, TEAL])
        percents = [f"{100*x/counts.sum():.1f} %".replace(".", ",") for x in counts]
        ax.bar_label(bars, labels=percents, padding=4, fontweight="bold")
        ax.set(title="Оценки пользователей", xlabel="Значение оценки", ylabel="Оценки, млн")
        ax.set_ylim(0, counts.max() / 1e6 * 1.18)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

        ax = axes[1]
        lengths = data.lengths
        bins = np.geomspace(lengths.min(), lengths.max(), 32)
        ax.hist(lengths, bins=bins, color=BLUE, rwidth=.91)
        ax.set_xscale("log")
        ticks = lengths.min() * 2 ** np.arange(1 + int(np.log2(lengths.max() / lengths.min())))
        ax.set_xticks(ticks, [_integer(t) for t in ticks])
        median = np.median(lengths)
        ax.axvline(median, color=GOLD, linewidth=2, linestyle="--",
                   label=f"Медиана {_integer(median)}")
        ax.legend(loc="upper right", frameon=False, labelcolor=GOLD, handlelength=1.3)
        ax.set(title="Длина истории", xlabel="Оценки на пользователя (лог. шкала)",
               ylabel="Пользователи")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.13)

        ax = axes[2]
        views = np.sort(data.popularity)[::-1]
        ax.loglog(np.arange(1, len(views) + 1), views, color=TEAL, linewidth=2.3)
        ax.set(title="Популярность статей", xlabel="Ранг статьи (лог. шкала)",
               ylabel="Число оценок (лог. шкала)")
        ax.xaxis.set_major_formatter(FuncFormatter(_integer))
        ax.yaxis.set_major_formatter(FuncFormatter(_integer))
        plt.show()


def plot_final(table):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8), sharey=True, layout="constrained")
        fig.get_layout_engine().set(wspace=.06)
        y = np.arange(len(table))
        for ax, metric in zip(axes, ["NDCG@10", "Recall@10"]):
            _format_axes(ax, "x")
            vals = table[metric].to_numpy()
            bars = ax.barh(y, vals, height=.56, color=[GRAY, "#92B5D9", BLUE, "#43A79D", TEAL])
            ax.set_title(metric)
            upper = max(vals.max(), .0001)
            ax.set_xlim(0, 1.34 * upper)
            digits = max(4, 2 - int(np.floor(np.log10(upper))))
            ax.bar_label(bars, labels=[f"{v:.{digits}f}".replace(".", ",") for v in vals],
                         padding=5, fontweight="bold")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
        axes[0].set_yticks(y, table.index)
        axes[0].invert_yaxis()
        plt.show()
