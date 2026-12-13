import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


COLORS = ("#a25736", "#126e78")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "pdf.fonttype": 42})


def save(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def draw_results(output, results, labels):
    fig, axes = plt.subplots(1, len(results), figsize=(11.2, 4.4), layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, (name, (matrix, _, _, _, _)) in zip(axes, results.items()):
        total = matrix.sum(axis=1, keepdims=True)
        shares = np.divide(matrix, total, out=np.zeros(matrix.shape, dtype=float), where=total > 0)
        colors = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(matrix):
            foreground = "white" if shares[i, j] > 0.53 else "#152c40"
            ax.text(j, i, str(value), ha="center", va="center", color=foreground)
        ax.set_xticks(range(len(labels)), labels, rotation=22, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set(title=name, xlabel="Решение модели", ylabel="Метка в данных")
    fig.colorbar(colors, ax=list(axes), label="Доля в строке", format=PercentFormatter(1))
    save(fig, output, "matrices")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.4), sharex=True, layout="constrained")
    positions = np.arange(len(labels))
    for ax, index, title in zip(axes, (2, 3), ("Точность", "Полнота")):
        for i, (name, result) in enumerate(results.items()):
            values = [float("nan") if v is None else v for v in result[index]]
            ax.barh(positions + (i - 0.5) * 0.28, values, height=0.26,
                    color=COLORS[i % len(COLORS)], label=name)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set(title=title, xlim=(0, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", alpha=0.2)
    axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.13), ncol=2, frameon=False)
    save(fig, output, "by_class")
