"""Run the experiment pipeline from a single config file.

Usage:
    python experiments/run_all.py --config config.yaml

Current stages:
    main  -- Track B: data_versions.main, 5x2 stratified CV, configured classifiers.
             Feature-selection methods are added to SELECTORS as they are implemented.
Outputs (results/main/): folds.csv (one row per fold) and summary.csv (mean and std).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qfs_sdp.config import load_config
from qfs_sdp.data import load_dataset
from qfs_sdp.evaluate import METRICS, cross_validate
from qfs_sdp.fs_classic import MISelector, ReliefFSelector, make_rfe
from qfs_sdp.fs_mvfs import MajorityVoteSelector
from qfs_sdp.fs_qfs import QFSSelector
from qfs_sdp.models import build_pipeline, make_classifier

# name -> factory(cfg, seed) returning an unfitted selector, or None for "use all features"
SELECTORS = {
    "all_features": lambda cfg, seed: None,
    "mutual_info": lambda cfg, seed: MISelector(k=cfg["k_features"], n_bins=cfg["qfs"]["n_bins"]),
    "relieff": lambda cfg, seed: ReliefFSelector(
        k=cfg["k_features"], n_neighbors=cfg["mvfs"]["relieff_neighbors"]
    ),
    "rfe": lambda cfg, seed: make_rfe(k=cfg["k_features"], seed=seed),
    "qfs": lambda cfg, seed: QFSSelector(
        k=cfg["k_features"],
        n_bins=cfg["qfs"]["n_bins"],
        redundancy=cfg["qfs"]["redundancy"],
        solver=cfg["qfs"]["solver"],
        num_reads=cfg["qfs"]["sa"]["num_reads"],
        epsilon=cfg["qfs"]["epsilon"],
        seed=seed,
    ),
    "mvfs": lambda cfg, seed: MajorityVoteSelector(
        n_top=cfg["k_features"],
        min_votes=cfg["mvfs"]["min_votes"],
        relieff_neighbors=cfg["mvfs"]["relieff_neighbors"],
    ),
}


def run_main(cfg: dict, permute_labels: bool = False) -> pd.DataFrame:
    """Track B. With ``permute_labels`` the labels are shuffled once per dataset (sanity check:
    every method must then score AUC ≈ 0.5; a clearly higher AUC would reveal leakage)."""
    seed = cfg["seed"]
    version = cfg["data_versions"]["main"]
    prep = cfg["preprocessing"]
    methods = [m for m in cfg["fs_methods"] if m in SELECTORS]
    skipped = [m for m in cfg["fs_methods"] if m not in SELECTORS]
    if skipped:
        print(f"[main] not implemented yet, skipped: {skipped}")
    parts = []
    for ds in cfg["datasets"]:
        X, y = load_dataset(ds, version, cfg["paths"]["raw"])
        if permute_labels:
            y = np.random.default_rng(seed).permutation(y)
        for clf_name in cfg["classifiers"]:
            for fs in methods:

                def factory(clf_name=clf_name, fs=fs):
                    return build_pipeline(
                        make_classifier(clf_name, seed),
                        SELECTORS[fs](cfg, seed),
                        scaler=prep["scaler"],
                        smote=prep["smote"],
                        log1p=prep.get("log1p", False),
                        seed=seed,
                    )

                res = cross_validate(
                    factory, X, y,
                    n_splits=cfg["cv"]["n_splits"], n_repeats=cfg["cv"]["n_repeats"], seed=seed,
                )  # fmt: skip
                res.insert(0, "fs_method", fs)
                res.insert(0, "classifier", clf_name)
                res.insert(0, "dataset", ds)
                parts.append(res)
                print(f"[main] {ds:4s} {clf_name:20s} {fs:14s} AUC={res.auc.mean():.3f}")
    return pd.concat(parts, ignore_index=True)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    cols = list(METRICS) + ["n_features", "fit_time"]
    g = folds.groupby(["dataset", "classifier", "fs_method"], sort=False)[cols]
    mean = g.mean().add_suffix("_mean")
    std = g.std().add_suffix("_std")
    return pd.concat([mean, std], axis=1).round(4).reset_index()


METHOD_LABELS = {
    "all_features": "Tüm özellikler",
    "mutual_info": "MI",
    "relieff": "ReliefF",
    "rfe": "RFE",
    "mvfs": "MVFS",
    "qfs": "QFS",
}
# Categorical palette, fixed slot per method
METHOD_COLORS = {
    "qfs": "#2a78d6",
    "all_features": "#898781",
    "mvfs": "#eb6834",
    "mutual_info": "#1baf7a",
    "relieff": "#e87ba4",
    "rfe": "#6250d6",
}


def run_stats(cfg: dict) -> None:
    """Friedman + Nemenyi + Holm (QFS as control) on per-block means of Track B."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from qfs_sdp.stats import (
        average_ranks,
        friedman,
        holm_vs_control,
        nemenyi_cd,
        nemenyi_pvalues,
        wilcoxon_vs_control,
    )

    res = Path(cfg["paths"]["results"])
    summary = pd.read_csv(res / "main" / "summary.csv")
    out = res / "stats"
    out.mkdir(parents=True, exist_ok=True)
    alpha = cfg.get("stats", {}).get("alpha", 0.05)
    rows = []
    for metric in cfg.get("stats", {}).get("metrics", ["auc", "mcc"]):
        table = summary.pivot_table(
            index=["dataset", "classifier"], columns="fs_method", values=f"{metric}_mean"
        )
        table = table[[m for m in cfg["fs_methods"] if m in table.columns]]
        fr = friedman(table)
        ranks = average_ranks(table)
        cd = nemenyi_cd(fr.n_methods, fr.n_blocks, alpha)
        rows.append({"metric": metric, **fr.__dict__, "nemenyi_cd": cd})
        ranks.rename("avg_rank").to_csv(out / f"ranks_{metric}.csv")
        pvals = nemenyi_pvalues(table)
        pvals.round(4).to_csv(out / f"nemenyi_{metric}.csv")
        control = cfg.get("stats", {}).get("control", "qfs")
        holm_vs_control(table, control, alpha).round(4).to_csv(
            out / f"holm_qfs_{metric}.csv", index=False
        )
        wilcoxon_vs_control(table, control).round(4).to_csv(
            out / f"wilcoxon_qfs_{metric}.csv", index=False
        )

        fig, ax = plt.subplots(figsize=(7.5, 2.6), facecolor="#fcfcfb")
        ax.set_facecolor("#fcfcfb")
        labelled = ranks.rename(index=METHOD_LABELS)
        sig = pvals.rename(index=METHOD_LABELS, columns=METHOD_LABELS)
        colors = {METHOD_LABELS[k]: v for k, v in METHOD_COLORS.items()}
        import scikit_posthocs as sp

        sp.critical_difference_diagram(
            labelled, sig, ax=ax, alpha=alpha, color_palette=colors,
            label_props={"fontsize": 9},
        )  # fmt: skip
        for txt in ax.texts:  # labels in ink colour; the coloured marker carries identity
            txt.set_color("#0b0b0b")
        ax.set_title(
            f"Ortalama sıra ({metric.upper()}, {fr.n_blocks} blok; 1 = en iyi)\n"
            f"Friedman p = {fr.p_value:.3f}, Nemenyi CD = {cd:.2f}. Kalın çizgiyle bağlı "
            "yöntemler arasında anlamlı fark yok.",
            loc="left", fontsize=9, color="#0b0b0b",
        )  # fmt: skip
        fig.savefig(out / f"cd_{metric}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[stats] {metric}: Friedman chi2={fr.statistic:.2f} p={fr.p_value:.4f} CD={cd:.2f}")
        print("        ranks: " + ", ".join(f"{k}={v:.2f}" for k, v in ranks.items()))
    pd.DataFrame(rows).round(5).to_csv(out / "friedman.csv", index=False)


def run_replication_stage(cfg: dict) -> None:
    """Track A: MVFS replication on PROMISE (A1 = paper protocol, A2 = selection in folds)."""
    from qfs_sdp.replication import compare_with_paper, run_replication

    rc = cfg["replication"]
    out = Path(cfg["paths"]["results"]) / "replication"
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for ds in cfg["datasets"]:
        X, y = load_dataset(ds, cfg["data_versions"]["replication"], cfg["paths"]["raw"])
        for protocol in rc.get("protocols", ["A1", "A2"]):
            res = run_replication(
                X, y, protocol, n_folds=rc["cv_folds"], seed=cfg["seed"],
                relieff_neighbors=cfg["mvfs"]["relieff_neighbors"],
            )  # fmt: skip
            res.insert(0, "dataset", ds)
            parts.append(res)
            print(f"[replication] {ds} {protocol} done ({len(res)} rows)")
    folds = pd.concat(parts, ignore_index=True)
    folds.to_csv(out / "folds.csv", index=False)
    keys = ["dataset", "protocol", "method", "n_top", "classifier"]
    summary = folds.groupby(keys, sort=False).agg(
        gm_w=("gm_w", "mean"), gm=("gm", "mean"), auc=("auc", "mean"),
        n_selected=("n_selected", "mean"),
    ).reset_index()  # fmt: skip
    summary.round(4).to_csv(out / "summary.csv", index=False)
    paper = pd.read_csv(rc["paper_reference"])
    cmp = compare_with_paper(summary, paper)
    cmp.round(4).to_csv(out / "comparison.csv", index=False)
    agg = cmp.groupby("protocol")["diff"].agg(["mean", lambda d: d.abs().mean(), "count"])
    print("[replication] ours - paper (gm_w): \n" + agg.round(4).to_string())
    run_replication_report(cfg)


def run_replication_report(cfg: dict) -> None:
    """Figures and tables from results/replication/*.csv (no recomputation)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(cfg["paths"]["results"]) / "replication"
    cmp = pd.read_csv(out / "comparison.csv", dtype={"n_top": str})
    summary = pd.read_csv(out / "summary.csv", dtype={"n_top": str})
    paper = pd.read_csv(cfg["replication"]["paper_reference"], dtype={"n_top": str})

    # 1) agreement table. The paper repeats the "all features" value under each of its five
    # method blocks; count each (dataset, classifier) "all" cell once (48 + 192 = 240 cells).
    is_all = cmp.n_top == "all"
    cmp = pd.concat([
        cmp[~is_all],
        cmp[is_all].drop_duplicates(["protocol", "dataset", "classifier"]),
    ], ignore_index=True)  # fmt: skip
    cmp["abs_diff"] = cmp["diff"].abs()
    agree = (
        cmp.groupby(["protocol", "classifier"])
        .agg(mean_diff=("diff", "mean"), mean_abs_diff=("abs_diff", "mean"),
             within_001=("abs_diff", lambda d: (d <= 0.01).mean()),
             within_002=("abs_diff", lambda d: (d <= 0.02).mean()), cells=("diff", "size"))
        .round(4).reset_index()
    )  # fmt: skip
    agree.to_csv(out / "agreement.csv", index=False)

    # 2) the paper's main claim: MVFS (best rule) vs the mean of the four rankers
    rows = []
    for prot, ss in summary[summary.n_top != "all"].groupby("protocol"):
        for (ds, clf, n), g in ss.groupby(["dataset", "classifier", "n_top"]):
            mv = g[g.method.str.startswith("MVFS")].gm_w.max()
            rk = g[~g.method.str.startswith("MVFS")].gm_w.mean()
            rows.append({"source": prot, "dataset": ds, "classifier": clf, "n_top": n,
                         "mvfs_minus_rankers": mv - rk})  # fmt: skip
    for (ds, clf, n), g in paper[paper.n_top != "all"].groupby(["dataset", "classifier", "n_top"]):
        mv = g[g.method == "MVFS"].gm_paper.iloc[0]
        rows.append({"source": "paper", "dataset": ds, "classifier": clf, "n_top": n,
                     "mvfs_minus_rankers": mv - g[g.method != "MVFS"].gm_paper.mean()})  # fmt: skip
    claim = pd.DataFrame(rows)
    claim.round(4).to_csv(out / "mvfs_vs_rankers_cells.csv", index=False)
    claim.groupby("source").mvfs_minus_rankers.agg(
        mean="mean", share_positive=lambda x: (x > 0).mean(), cells="size"
    ).round(4).to_csv(out / "mvfs_vs_rankers.csv")

    # 3) scatter: paper GM vs our GM (A1), one colour per classifier
    colors = {"NB": "#2a78d6", "IBk": "#eb6834", "J48": "#1baf7a"}
    a1 = cmp[cmp.protocol == "A1"]
    fig, ax = plt.subplots(figsize=(5.6, 5.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    lo, hi = (
        min(a1.gm_paper.min(), a1.gm_ours.min()) - 0.01,
        max(a1.gm_paper.max(), a1.gm_ours.max()) + 0.01,
    )
    ax.plot([lo, hi], [lo, hi], color="#c3c2b7", lw=1, zorder=1)
    for clf, g in a1.groupby("classifier"):
        r = agree[(agree.protocol == "A1") & (agree.classifier == clf)].iloc[0]
        ax.scatter(g.gm_paper, g.gm_ours, s=22, color=colors[clf], edgecolor="#fcfcfb",
                   linewidth=0.8, zorder=2,
                   label=f"{clf}  (ort. |fark| {r.mean_abs_diff:.3f})")  # fmt: skip
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Makaledeki GM (Borandağ ve ark. 2019, Tablo 4–7)", color="#52514e")
    ax.set_ylabel("Bizim GM (A1, aynı protokol)", color="#52514e")
    ax.tick_params(colors="#898781")
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    ax.grid(color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"Replikasyon: {len(a1)} hücre, köşegen = birebir aynı", loc="left",
                 fontsize=10, color="#0b0b0b")  # fmt: skip
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.savefig(out / "paper_vs_ours.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[replication] report written: agreement.csv, mvfs_vs_rankers.csv, paper_vs_ours.png")


def run_solver_study(cfg: dict) -> None:
    """AS2: brute force vs simulated annealing vs QAOA."""
    from qfs_sdp.solver_study import qaoa_study, sa_vs_exact

    q = cfg["qfs"]
    out = Path(cfg["paths"]["results"]) / "solvers"
    out.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(q["qaoa"]["dataset"], cfg["data_versions"]["main"], cfg["paths"]["raw"])
    X = X.fillna(X.mean())
    parts = []
    for n_q in q["qaoa"]["prefilter_k"]:
        d = qaoa_study(
            X.to_numpy(), y, n_q, ks=q["qaoa"]["k_targets"], reps_list=q["qaoa"]["reps"],
            n_bins=q["n_bins"], num_reads=q["sa"]["num_reads"], maxiter=q["qaoa"]["maxiter"],
            shots=q["qaoa"]["shots"], seed=cfg["seed"], n_restarts=q["qaoa"]["n_restarts"],
            feature_names=list(X.columns),
        )  # fmt: skip
        parts.append(d)
        print(f"[solvers] QAOA study {n_q} qubits done")
    qa = pd.concat(parts, ignore_index=True)
    qa.to_csv(out / "qaoa_study.csv", index=False)

    rows = []
    for version in (cfg["data_versions"]["replication"], cfg["data_versions"]["main"]):
        for ds in cfg["datasets"]:
            X, y = load_dataset(ds, version, cfg["paths"]["raw"])
            if X.shape[1] > 22:
                continue  # brute force only up to 2^22
            X = X.fillna(X.mean())
            s = sa_vs_exact(X.to_numpy(), y, ks=q["sa_vs_exact"]["k_targets"],
                            n_bins=q["n_bins"], num_reads=q["sa"]["num_reads"],
                            seed=cfg["seed"])  # fmt: skip
            s.insert(0, "dataset", ds)
            s.insert(0, "version", version)
            rows.append(s)
            print(f"[solvers] SA vs exact {version}/{ds} done")
    pd.concat(rows, ignore_index=True).to_csv(out / "sa_vs_exact.csv", index=False)
    solver_report(cfg)


def solver_report(cfg: dict) -> None:
    """Summary table and figure for AS2 from results/solvers/*.csv."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(cfg["paths"]["results"]) / "solvers"
    qa = pd.read_csv(out / "qaoa_study.csv")
    sa = pd.read_csv(out / "sa_vs_exact.csv")
    qa["solver_label"] = qa.apply(
        lambda r: f"QAOA p={int(r.reps)}" if r.solver == "qaoa" else r.solver, axis=1
    )
    qa["amplification"] = qa.p_opt / qa.p_random
    tab = qa.groupby(["n_qubits", "solver_label"], sort=False).agg(
        optimal_share=("is_optimal", "mean"), mean_gap=("gap", "mean"),
        mean_time_s=("time_s", "mean"), p_opt=("p_opt", "mean"),
        amplification=("amplification", "mean"), approx_ratio=("approx_ratio", "mean"),
    ).round(4).reset_index()  # fmt: skip
    tab.to_csv(out / "summary_qaoa.csv", index=False)
    sa_tab = sa.groupby("version").agg(
        problems=("gap", "size"), same_set=("same_set", "mean"), mean_gap=("gap", "mean"),
        max_gap=("gap", "max"), time_sa_s=("time_sa_s", "mean"), time_bf_s=("time_bf_s", "mean"),
    ).round(5).reset_index()  # fmt: skip
    sa_tab.to_csv(out / "summary_sa_vs_exact.csv", index=False)

    q = qa[qa.solver == "qaoa"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), facecolor="#fcfcfb")
    colors = {10: "#2a78d6", 12: "#eb6834"}
    width = 0.36
    for ax, col, label in (
        (axes[0], "amplification", "P(optimum) / P(rastgele tahmin)"),
        (axes[1], "approx_ratio", "Beklenen enerji / optimum enerji"),
    ):
        ax.set_facecolor("#fcfcfb")
        g = q.groupby(["n_qubits", "reps"])[col].mean().unstack(0)
        x = np.arange(len(g.index))
        for i, nq in enumerate(g.columns):
            bars = ax.bar(x + (i - 0.5) * (width + 0.02), g[nq], width, color=colors[nq],
                          label=f"{nq} kubit", edgecolor="#fcfcfb")  # fmt: skip
            ax.bar_label(bars, fmt="%.2f" if col == "approx_ratio" else "%.0f×",
                         padding=2, fontsize=8, color="#52514e")  # fmt: skip
        ax.set_xticks(x, [f"p = {r}" for r in g.index])
        ax.set_title(label, loc="left", fontsize=10, color="#0b0b0b")
        ax.yaxis.grid(True, color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors="#898781")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("QAOA çözüm kalitesi, devre derinliğine (p) göre (Qiskit Aer, CM1, 5 α)",
                 x=0.02, ha="left", fontsize=11)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "qaoa_quality.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[solvers] report written")
    print(tab.to_string(index=False))
    print(sa_tab.to_string(index=False))


def run_selection_report(cfg: dict) -> None:
    """AS3: selection frequency heatmaps, metric-family shares and selection stability."""
    from qfs_sdp.selection_analysis import (
        FAMILY_ORDER,
        family_share,
        selection_frequency,
        selections,
        stability,
    )

    res = Path(cfg["paths"]["results"])
    out = res / "selection"
    out.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(res / "main" / "folds.csv")
    folds = folds[folds.fs_method != "all_features"]
    version = cfg["data_versions"]["main"]
    feats = {
        ds: list(load_dataset(ds, version, cfg["paths"]["raw"])[0].columns)
        for ds in cfg["datasets"]
    }
    sel = selections(folds)
    freq = selection_frequency(sel, feats)
    freq.round(3).to_csv(out / "frequency.csv", index=False)
    stab = stability(sel)
    stab.round(3).to_csv(out / "stability.csv", index=False)
    fam = family_share(freq).reindex(columns=FAMILY_ORDER, fill_value=0.0)
    fam.round(3).to_csv(out / "family_share.csv")

    # top metrics per method: mean frequency over the datasets where the metric exists
    top = (
        freq.groupby(["fs_method", "feature", "family"]).frequency.mean().reset_index()
        .sort_values(["fs_method", "frequency"], ascending=[True, False])
        .groupby("fs_method").head(8)
    )  # fmt: skip
    top.round(3).to_csv(out / "top_metrics.csv", index=False)

    title = (f"En sık seçilen metrikler ({version}, k = {cfg['k_features']}); "
             "taralı hücre: metrik o veri setinde yok")  # fmt: skip
    _plot_frequency_heatmap(freq, cfg["datasets"], title, out / "frequency_heatmap.png")
    s = stab.groupby("fs_method").jaccard.mean().sort_values(ascending=False)
    _plot_stability(s, out / "stability.png")
    print("[selection] family share:\n" + fam.round(3).to_string())
    print("[selection] stability (mean Jaccard):\n" + s.round(3).to_string())
    print("[selection] QFS top metrics:\n"
          + top[top.fs_method == "qfs"].round(2).to_string(index=False))  # fmt: skip


def _heatmap_rows(freq: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Heatmap row order (metrics grouped by family, by QFS frequency) and each row's family."""
    from qfs_sdp.selection_analysis import FAMILY_ORDER

    q = freq[freq.fs_method == "qfs"].groupby(["family", "feature"]).frequency.mean()
    order = []
    for f in FAMILY_ORDER:
        if f in q.index.get_level_values(0):
            order += list(q.loc[f].sort_values(ascending=False).index)
    fams = [freq.set_index("feature").family.get(f) for f in order]
    fams = [x.iloc[0] if hasattr(x, "iloc") else x for x in fams]
    return order, fams


def _plot_frequency_heatmap(
    freq: pd.DataFrame, datasets: list[str], title: str, path: Path
) -> None:
    """QFS | MVFS | MI heatmaps of selection frequency, rows grouped by metric family."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from qfs_sdp.selection_analysis import FAMILY_ORDER

    seq = LinearSegmentedColormap.from_list(
        "seq_blue", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
    )
    methods = [m for m in ("qfs", "mvfs", "mutual_info") if m in set(freq.fs_method)]
    order, fams = _heatmap_rows(freq)
    size = (3.2 * len(methods) + 2.2, 0.21 * len(order) + 1.6)
    fig, axes = plt.subplots(1, len(methods), figsize=size, sharey=True, facecolor="#fcfcfb")
    im = None
    for ax, m in zip(np.atleast_1d(axes), methods, strict=True):
        piv = freq[freq.fs_method == m].pivot(
            index="feature", columns="dataset", values="frequency"
        )
        piv = piv.reindex(index=order, columns=datasets)
        im = ax.imshow(piv.to_numpy(), cmap=seq, vmin=0, vmax=1, aspect="auto")
        for r, c in np.argwhere(np.isnan(piv.to_numpy())):
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#fcfcfb",
                                       edgecolor="#e1e0d9", hatch="////", lw=0))  # fmt: skip
        ax.set_xticks(range(len(datasets)), datasets, fontsize=8)
        ax.xaxis.tick_top()
        ax.set_title(METHOD_LABELS.get(m, m), fontsize=10, pad=18, color="#0b0b0b")
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.tick_params(colors="#52514e", length=0)
        for i in range(1, len(fams)):  # family separators
            if fams[i] != fams[i - 1]:
                ax.axhline(i - 0.5, color="#0b0b0b", lw=0.8)
    first = np.atleast_1d(axes)[0]
    first.set_yticks(range(len(order)), order, fontsize=7)
    for f in FAMILY_ORDER:
        idx = [i for i, x in enumerate(fams) if x == f]
        if idx:
            first.text(-0.82, np.mean(idx), f, transform=first.get_yaxis_transform(),
                       ha="right", va="center", fontsize=8.5, color="#0b0b0b",
                       fontweight="bold")  # fmt: skip
    cb = fig.colorbar(im, ax=axes, shrink=0.4, pad=0.02)
    cb.set_label("Seçilme sıklığı (10 kat)", color="#52514e")
    cb.outline.set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", fontsize=10.5)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_stability(jaccard: pd.Series, path: Path) -> None:
    """Bar chart of the mean Jaccard similarity of selections across folds, per method."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.0), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    bars = ax.bar([METHOD_LABELS.get(m, m) for m in jaccard.index], jaccard.values,
                  color=[METHOD_COLORS.get(m, "#898781") for m in jaccard.index],
                  width=0.6)  # fmt: skip
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8, color="#52514e")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Ort. Jaccard benzerliği", color="#52514e")
    ax.set_title("Seçim kararlılığı: katlar arasında aynı metrikler mi seçiliyor? (1 = hep aynı)",
                 loc="left", fontsize=9.5)  # fmt: skip
    ax.yaxis.grid(True, color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(colors="#52514e")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_sweep(cfg: dict) -> None:
    """Number of features vs AUC: QFS and MI top-k for k in qfs.k_sweep (Track B protocol).

    For each k, QFS finds its own α by binary search, so this is the α sweep expressed on
    the axis that matters (selected feature count); α*(k) on the full data is reported too.
    """
    out = Path(cfg["paths"]["results"]) / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    prep = cfg["preprocessing"]
    ks = cfg["qfs"]["k_sweep"]
    parts, alphas = [], []
    for ds in cfg["datasets"]:
        X, y = load_dataset(ds, cfg["data_versions"]["main"], cfg["paths"]["raw"])
        for k in ks:
            if k >= X.shape[1]:
                continue
            full = QFSSelector(k=k, n_bins=cfg["qfs"]["n_bins"], seed=seed).fit(
                X.fillna(X.mean()).to_numpy(), y
            )
            alphas.append({"dataset": ds, "k": k, "alpha": full.alpha_})
            for method in ("qfs", "mutual_info"):
                for clf_name in cfg["classifiers"]:

                    def factory(clf_name=clf_name, method=method, k=k):
                        sel = (
                            QFSSelector(k=k, n_bins=cfg["qfs"]["n_bins"],
                                        num_reads=cfg["qfs"]["sa"]["num_reads"], seed=seed)
                            if method == "qfs"
                            else MISelector(k=k, n_bins=cfg["qfs"]["n_bins"])
                        )  # fmt: skip
                        return build_pipeline(
                            make_classifier(clf_name, seed), sel, scaler=prep["scaler"],
                            smote=prep["smote"], log1p=prep.get("log1p", False), seed=seed,
                        )  # fmt: skip

                    r = cross_validate(factory, X, y, n_splits=cfg["cv"]["n_splits"],
                                       n_repeats=cfg["cv"]["n_repeats"], seed=seed)  # fmt: skip
                    r.insert(0, "classifier", clf_name)
                    r.insert(0, "method", method)
                    r.insert(0, "k", k)
                    r.insert(0, "dataset", ds)
                    parts.append(r)
            print(f"[sweep] {ds} k={k} done (alpha*={full.alpha_:.4f})")
    folds = pd.concat(parts, ignore_index=True)
    folds.to_csv(out / "folds.csv", index=False)
    pd.DataFrame(alphas).to_csv(out / "alpha_by_k.csv", index=False)
    sweep_report(cfg)


def sweep_report(cfg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = Path(cfg["paths"]["results"])
    out = res / "sweep"
    folds = pd.read_csv(out / "folds.csv")
    summ = (
        folds.groupby(["dataset", "k", "method"])
        .agg(auc=("auc", "mean"), mcc=("mcc", "mean"))
        .reset_index()
    )  # mean over classifiers and folds
    summ.round(4).to_csv(out / "summary.csv", index=False)
    main = pd.read_csv(res / "main" / "summary.csv")
    base = main[main.fs_method == "all_features"].groupby("dataset").auc_mean.mean()
    nfeat = {ds: len(load_dataset(ds, cfg["data_versions"]["main"], cfg["paths"]["raw"])[0]
                     .columns) for ds in cfg["datasets"]}  # fmt: skip

    fig, axes = plt.subplots(1, len(cfg["datasets"]), figsize=(12, 3.3), facecolor="#fcfcfb")
    for ax, ds in zip(axes, cfg["datasets"], strict=True):
        ax.set_facecolor("#fcfcfb")
        for method, color, label in (("qfs", "#2a78d6", "QFS"),
                                     ("mutual_info", "#1baf7a", "MI ilk k")):  # fmt: skip
            d = summ[(summ.dataset == ds) & (summ.method == method)].sort_values("k")
            ax.plot(d.k, d.auc, color=color, lw=2, marker="o", ms=4, label=label)
        ax.axhline(base[ds], color="#898781", lw=1.2, ls="--", label="Tüm özellikler")
        ax.set_title(f"{ds} (tüm özellikler: {nfeat[ds]})", loc="left", fontsize=10,
                     color="#0b0b0b")  # fmt: skip
        ax.set_xticks(sorted(summ[summ.dataset == ds].k.unique()))
        ax.set_xlabel("Seçilen metrik sayısı k", color="#52514e", fontsize=8.5)
        ax.yaxis.grid(True, color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors="#898781", labelsize=8)
    axes[0].set_ylabel("AUC (3 sınıflandırıcı ort.)", color="#52514e")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Metrik sayısı – AUC: QFS her k için kendi α'sını ikili aramayla buluyor",
                 x=0.02, ha="left", fontsize=11)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "k_vs_auc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    piv = summ.pivot_table(index=["dataset", "k"], columns="method", values="auc")
    piv["qfs_minus_mi"] = piv["qfs"] - piv["mutual_info"]
    print(piv.round(4).to_string())


def run_qml(cfg: dict) -> None:
    """AS4: QFS selects k = n_qubits metrics; VQC vs classical classifiers on the same metrics."""
    from qfs_sdp.qml import VQCClassifier

    qc = cfg["qml"]
    seed = cfg["seed"]
    prep = cfg["preprocessing"]
    out = Path(cfg["paths"]["results"]) / "qml"
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for ds in qc["datasets"]:
        X, y = load_dataset(ds, cfg["data_versions"]["main"], cfg["paths"]["raw"])
        for clf_name in ["vqc", *qc["compare_with"]]:

            def factory(clf_name=clf_name):
                clf = (
                    VQCClassifier(n_layers=qc["n_layers"], epochs=qc["epochs"],
                                  learning_rate=qc["learning_rate"], batch_size=qc["batch_size"],
                                  max_train_samples=qc["max_train_samples"], seed=seed)
                    if clf_name == "vqc" else make_classifier(clf_name, seed)
                )  # fmt: skip
                sel = QFSSelector(k=qc["n_qubits"], n_bins=cfg["qfs"]["n_bins"],
                                  num_reads=cfg["qfs"]["sa"]["num_reads"], seed=seed)  # fmt: skip
                return build_pipeline(clf, sel, scaler=prep["scaler"], smote=prep["smote"],
                                      log1p=prep.get("log1p", False), seed=seed)  # fmt: skip

            r = cross_validate(factory, X, y, n_splits=cfg["cv"]["n_splits"],
                               n_repeats=cfg["cv"]["n_repeats"], seed=seed)  # fmt: skip
            r.insert(0, "classifier", clf_name)
            r.insert(0, "dataset", ds)
            parts.append(r)
            print(f"[qml] {ds} {clf_name}: AUC={r.auc.mean():.3f} fit={r.fit_time.mean():.1f}s")
    pd.concat(parts, ignore_index=True).to_csv(out / "folds.csv", index=False)
    qml_report(cfg)


def qml_report(cfg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(cfg["paths"]["results"]) / "qml"
    folds = pd.read_csv(out / "folds.csv")
    summ = folds.groupby(["dataset", "classifier"], sort=False).agg(
        auc=("auc", "mean"), auc_std=("auc", "std"), mcc=("mcc", "mean"), pd_=("pd", "mean"),
        pf=("pf", "mean"), gm=("gm", "mean"), fit_time_s=("fit_time", "mean"),
    ).round(4).reset_index()  # fmt: skip
    summ.to_csv(out / "summary.csv", index=False)
    labels = {"vqc": "VQC (4 kubit)", "random_forest": "RF", "logistic_regression": "LR",
              "naive_bayes": "NB"}  # fmt: skip
    colors = {"vqc": "#2a78d6", "random_forest": "#eb6834", "logistic_regression": "#1baf7a",
              "naive_bayes": "#eda100"}  # fmt: skip
    datasets = list(dict.fromkeys(folds.dataset))
    clfs = list(dict.fromkeys(folds.classifier))
    fig, ax = plt.subplots(figsize=(8, 3.4), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    w = 0.8 / len(clfs)
    x = np.arange(len(datasets))
    for i, c in enumerate(clfs):
        v = summ[summ.classifier == c].set_index("dataset").reindex(datasets)
        bars = ax.bar(x + (i - (len(clfs) - 1) / 2) * w, v.auc, w * 0.94, color=colors.get(c),
                      label=labels.get(c, c), edgecolor="#fcfcfb")  # fmt: skip
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7, color="#52514e")
    ax.set_xticks(x, datasets)
    ax.set_ylim(0.5, max(0.9, summ.auc.max() + 0.05))
    ax.set_ylabel("AUC (5×2 CV ort.; eksen 0.5 = rastgele)", color="#52514e")
    ax.set_title("Aynı 4 metrik (QFS seçimi): kuantum sınıflandırıcı (VQC) ve klasik modeller",
                 loc="left", fontsize=10)  # fmt: skip
    ax.yaxis.grid(True, color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(colors="#52514e")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    fig.savefig(out / "vqc_vs_classical.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(summ.to_string(index=False))


def run_own_code(cfg: dict) -> None:
    """Measure this project's own code with NASA-style metrics and rank functions by risk."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from qfs_sdp.code_metrics import (
        RISK_FEATURES,
        cross_project_auc,
        file_maintainability,
        measure_tree,
        nasa_training_data,
        score_functions,
    )

    oc = cfg.get("own_code", {})
    paths = oc.get("paths", ["src/qfs_sdp", "experiments", "app"])
    out = Path(cfg["paths"]["results"]) / "own_code"
    out.mkdir(parents=True, exist_ok=True)

    funcs = measure_tree(paths)
    nasa = nasa_training_data(cfg["paths"]["raw"])
    auc = cross_project_auc(nasa, cfg["seed"])
    scored = score_functions(funcs, nasa, cfg["seed"])
    mi = file_maintainability(paths)
    scored.round(4).to_csv(out / "function_metrics.csv", index=False)
    auc.round(4).to_csv(out / "cross_project_auc.csv", index=False)
    mi.round(2).to_csv(out / "file_maintainability.csv", index=False)
    top = scored.head(oc.get("top_n", 10))
    top[["file", "function", "line", *RISK_FEATURES, "cc_rank", "risk"]].round(3).to_csv(
        out / "riskiest_functions.csv", index=False
    )
    ranks = funcs.cc_rank.value_counts().reindex(list("ABCDEF"), fill_value=0)
    summary = pd.DataFrame([
        {"measure": "files", "ours": funcs.file.nunique(), "nasa_promise": np.nan},
        {"measure": "functions / modules", "ours": len(funcs), "nasa_promise": len(nasa)},
        {"measure": "median loc", "ours": funcs["loc"].median(),
         "nasa_promise": nasa["loc"].median()},
        {"measure": "median v(g)", "ours": funcs["v(g)"].median(),
         "nasa_promise": nasa["v(g)"].median()},
        {"measure": "max v(g)", "ours": funcs["v(g)"].max(), "nasa_promise": nasa["v(g)"].max()},
        {"measure": "share with v(g) > 10 (%)", "ours": 100 * (funcs["v(g)"] > 10).mean(),
         "nasa_promise": 100 * (nasa["v(g)"] > 10).mean()},
        {"measure": "mean maintainability index", "ours": mi.maintainability_index.mean(),
         "nasa_promise": np.nan},
        {"measure": "cross-project AUC (min-max)",
         "ours": np.nan, "nasa_promise": f"{auc.auc.min():.2f}-{auc.auc.max():.2f}"},
    ])  # fmt: skip
    summary.to_csv(out / "quality_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.9]},
                             facecolor="#fcfcfb")  # fmt: skip
    ax = axes[0]
    ax.set_facecolor("#fcfcfb")
    bars = ax.bar(ranks.index, ranks.values, color="#2a78d6", width=0.6)
    ax.bar_label(bars, padding=2, fontsize=9, color="#52514e")
    ax.set_title("McCabe karmaşıklık derecesi\n(A: 1–5 · B: 6–10 · C: 11–20 · D: 21–30)",
                 loc="left", fontsize=10)  # fmt: skip
    ax.set_ylabel("Fonksiyon sayısı", color="#52514e")
    ax = axes[1]
    ax.set_facecolor("#fcfcfb")
    labels = [f"{r.function}  ({Path(r.file).name}:{r.line})" for r in top.itertuples()][::-1]
    hb = ax.barh(labels, top.risk.to_numpy()[::-1], color="#2a78d6", height=0.6)
    ax.bar_label(hb, fmt="%.2f", padding=3, fontsize=8, color="#52514e")
    ax.set_xlim(0, 1)
    ax.set_xlabel("NASA modeline göre hata riski (0–1)", color="#52514e")
    ax.set_title(f"En riskli {len(top)} fonksiyon (model: 4 NASA projesi, projeler arası AUC "
                 f"{auc.auc.min():.2f}–{auc.auc.max():.2f})", loc="left", fontsize=10)  # fmt: skip
    ax.tick_params(axis="y", labelsize=8)
    for a in axes:
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
        a.tick_params(colors="#52514e")
    fig.suptitle(f"Kendi kodumuzun ölçümü: {funcs.file.nunique()} dosya, {len(funcs)} fonksiyon "
                 "(radon)", x=0.01, ha="left", fontsize=11.5)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "own_code_quality.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(summary.to_string(index=False))
    print(top[["file", "function", "loc", "v(g)", "risk"]].round(3).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QFS-SDP experiment runner")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config")
    parser.add_argument(
        "--stages",
        default="main,stats,replication,solvers,selection,sweep,qml,own_code",
        help="Comma-separated stages: main, stats, replication, solvers, selection, sweep, qml, "
        "own_code "
        "(report-only: replication_report, solvers_report, sweep_report, qml_report)",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    stages = [s.strip() for s in args.stages.split(",")]

    if "main" in stages:
        out = Path(cfg["paths"]["results"]) / "main"
        out.mkdir(parents=True, exist_ok=True)
        folds = run_main(cfg)
        folds.to_csv(out / "folds.csv", index=False)
        summary = summarize(folds)
        summary.to_csv(out / "summary.csv", index=False)
        print(f"Wrote {out / 'folds.csv'} and {out / 'summary.csv'}")
    if "permutation" in stages:
        out = Path(cfg["paths"]["results"]) / "checks"
        out.mkdir(parents=True, exist_ok=True)
        perm = run_main(cfg, permute_labels=True)
        perm.to_csv(out / "permutation_folds.csv", index=False)
        s = perm.groupby("fs_method").agg(
            auc_mean=("auc", "mean"), auc_std=("auc", "std"), auc_max_block=("auc", "max"),
            mcc_mean=("mcc", "mean"),
        ).round(4)  # fmt: skip
        s.to_csv(out / "permutation_summary.csv")
        print("[permutation] labels shuffled, expected AUC ≈ 0.5:\n" + s.to_string())
    if "stats" in stages:
        run_stats(cfg)
    if "replication" in stages:
        run_replication_stage(cfg)
    elif "replication_report" in stages:
        run_replication_report(cfg)
    if "solvers" in stages:
        run_solver_study(cfg)
    elif "solvers_report" in stages:
        solver_report(cfg)
    if "selection" in stages:
        run_selection_report(cfg)
    if "sweep" in stages:
        run_sweep(cfg)
    elif "sweep_report" in stages:
        sweep_report(cfg)
    if "qml" in stages:
        run_qml(cfg)
    elif "qml_report" in stages:
        qml_report(cfg)
    if "own_code" in stages:
        run_own_code(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
