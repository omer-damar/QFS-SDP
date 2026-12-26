"""Exploratory data analysis for both data versions. Writes CSV + PNG to results/eda/.

Usage:
    python experiments/eda.py --config config.yaml
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import mutual_info_score  # noqa: E402
from sklearn.preprocessing import KBinsDiscretizer  # noqa: E402

from qfs_sdp.config import load_config  # noqa: E402
from qfs_sdp.data import DATASETS, load_dataset  # noqa: E402

# Colour palette (light mode)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834"]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a99", "#c62f2f"]
)
VERSION_LABEL = {"promise": "PROMISE (orijinal)", "mdp_clean_d2": "MDP temiz (D'')"}


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": "#c3c2b7",
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def quantile_mi(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """MI (nats) between a feature binned into quantiles and a discrete label."""
    x = x[~np.isnan(x)] if np.isnan(x).any() else x
    if np.unique(x).size < 2:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")
        xb = b.fit_transform(x.reshape(-1, 1)).ravel()
    return float(mutual_info_score(xb, y[: len(xb)]))


def summarize(version: str, raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, mi_rows = [], []
    for name in DATASETS:
        X, y = load_dataset(name, version, raw_dir)
        full = X.assign(_y=y)
        dup_mask = X.duplicated(keep=False)
        conflict = full[dup_mask].groupby(list(X.columns), dropna=False)["_y"].nunique()
        corr = X.corr(method="spearman").abs().to_numpy()
        iu = np.triu_indices_from(corr, k=1)
        rows.append(
            {
                "version": version,
                "dataset": name,
                "modules": len(y),
                "features": X.shape[1],
                "defective": int(y.sum()),
                "defect_pct": round(100 * y.mean(), 2),
                "missing_values": int(X.isna().sum().sum()),
                "duplicate_rows": int(full.duplicated().sum()),
                "conflicting_groups": int((conflict > 1).sum()),
                "constant_features": int((X.nunique() <= 1).sum()),
                "pairs_abs_spearman_gt_0.9": int((corr[iu] > 0.9).sum()),
                "total_pairs": len(iu[0]),
                "median_skewness": round(float(X.skew().median()), 2),
            }
        )
        Xi = X.fillna(X.mean())
        for col in X.columns:
            mi_rows.append(
                {
                    "version": version,
                    "dataset": name,
                    "feature": col,
                    "mi_label": quantile_mi(Xi[col].to_numpy(), y),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(mi_rows)


def plot_defect_rate(summary: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    w = 0.38
    x = np.arange(len(DATASETS))
    for i, (ver, sub) in enumerate(summary.groupby("version", sort=False)):
        sub = sub.set_index("dataset").loc[list(DATASETS)]
        bars = ax.bar(
            x + (i - 0.5) * (w + 0.02),
            sub["defect_pct"],
            w,
            color=SERIES[i],
            label=VERSION_LABEL[ver],
            edgecolor=SURFACE,
            linewidth=1,
        )
        ax.bar_label(bars, fmt="%.1f", padding=2, color=INK2, fontsize=8)
    ax.set_xticks(x, DATASETS)
    ax.set_ylabel("Hatalı modül oranı (%)")
    ax.set_title("Sınıf dengesizliği: hatalı modül oranı", loc="left", fontsize=11)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_corr_grid(version: str, raw_dir: Path, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 10.5))
    im = None
    for ax, name in zip(axes.ravel(), DATASETS, strict=True):
        X, _ = load_dataset(name, version, raw_dir)
        c = X.corr(method="spearman").fillna(0)
        im = ax.imshow(c.to_numpy(), cmap=DIV, vmin=-1, vmax=1)
        ax.set_title(f"{name}  ({X.shape[1]} metrik)", loc="left", fontsize=10)
        ticks = np.arange(len(c))
        small = 5 if len(c) > 25 else 6
        ax.set_xticks(ticks, c.columns, rotation=90, fontsize=small)
        ax.set_yticks(ticks, c.columns, fontsize=small)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(
        f"Metrikler arası Spearman korelasyonu — {VERSION_LABEL[version]}",
        x=0.02,
        ha="left",
        fontsize=12,
    )
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("ρ (Spearman)")
    cb.outline.set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_mi_heatmap(mi: pd.DataFrame, version: str, out: Path) -> None:
    sub = mi[mi.version == version].pivot(index="feature", columns="dataset", values="mi_label")
    sub = sub[list(DATASETS)]
    sub = sub.loc[sub.mean(axis=1).sort_values(ascending=False).index]
    h = max(4.0, 0.22 * len(sub) + 1.2)
    fig, ax = plt.subplots(figsize=(5.6, h))
    im = ax.imshow(sub.to_numpy(), cmap=SEQ, aspect="auto", vmin=0)
    ax.set_xticks(range(len(DATASETS)), DATASETS)
    ax.set_yticks(range(len(sub)), sub.index, fontsize=7)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        f"Metrik–etiket karşılıklı bilgisi\n{VERSION_LABEL[version]}, MI, 10 quantile kutu",
        loc="left",
        fontsize=10,
        pad=24,
    )
    missing = np.argwhere(np.isnan(sub.to_numpy()))
    for r, c in missing:
        ax.add_patch(
            plt.Rectangle(
                (c - 0.5, r - 0.5),
                1,
                1,
                facecolor=SURFACE,
                edgecolor=GRID,
                hatch="////",
                linewidth=0,
            )
        )
    if len(missing):
        ax.text(
            0,
            -0.02,
            "Taralı hücre: metrik o veri setinde yok",
            transform=ax.transAxes,
            va="top",
            fontsize=7.5,
            color=INK2,
        )
    cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.03)
    cb.set_label("MI (nat)")
    cb.outline.set_visible(False)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QFS-SDP exploratory data analysis")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    raw = Path(cfg["paths"]["raw"])
    out = Path(cfg["paths"]["results"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)
    _style()

    versions = [cfg["data_versions"]["replication"], cfg["data_versions"]["main"]]
    parts = [summarize(v, raw) for v in versions]
    summary = pd.concat([p[0] for p in parts], ignore_index=True)
    mi = pd.concat([p[1] for p in parts], ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False)
    mi.round(5).to_csv(out / "mi_label.csv", index=False)

    plot_defect_rate(summary, out / "defect_rate.png")
    for v in versions:
        plot_corr_grid(v, raw, out / f"spearman_{v}.png")
        plot_mi_heatmap(mi, v, out / f"mi_label_{v}.png")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
