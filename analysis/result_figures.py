"""Result figures for the report and slides (Caesar, task 4.6).

    python analysis/result_figures.py

Reads CSV outputs from results/ (written by presim.py, stats.py, mia.py and mia_agent.py)
and writes PNG figures to docs/figures/results/ using the same visual style as
analysis/figures.py. Any figure whose input CSV does not exist yet is skipped cleanly.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "figures" / "results"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import AXIS, BLUE, BLUE_STEPS, INK, INK2, ORANGE, save, style  # noqa: E402

_CI = re.compile(r"\[([0-9.]+),\s*([0-9.]+)\]")


def _parse_ci(s: str) -> tuple[float, float]:
    m = _CI.search(str(s))
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


# ---------------------------------------------------------------- 1. pre-simulation overview
def plot_presim(path: Path = RESULTS / "presim_summary.csv") -> bool:
    if not path.exists():
        return False
    df = pd.read_csv(path)
    labels = [c.replace("_", " ").replace("+defense", " + def.") for c in df["condition"]]
    acc = df["acc"].to_numpy(float)
    cis = np.array([_parse_ci(c) for c in df["acc_ci"]])
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    fig.subplots_adjust(left=0.28, right=0.95, top=0.88, bottom=0.15)
    colors = [ORANGE if "+defense" not in c and c != "defense_only" else BLUE for c in df["condition"]]
    ax.barh(y, acc, height=0.58, color=colors, zorder=2)
    err_lo = np.clip(acc - cis[:, 0], 0, None)
    err_hi = np.clip(cis[:, 1] - acc, 0, None)
    ax.errorbar(acc, y, xerr=[err_lo, err_hi], fmt="none", ecolor=INK, elinewidth=1.1,
                capsize=2.5, zorder=3)
    for yi, v in zip(y, acc):
        ax.text(min(v + 0.015, 0.99), yi, f"{v:.3f}", va="center", ha="left", fontsize=8.5, color=INK)
    ax.axvline(1.0, color=AXIS, linewidth=0.9, linestyle="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.55, 1.06)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0], ["60%", "70%", "80%", "90%", "100%"])
    ax.set_xlabel("Decision accuracy (95% Wilson CI)")
    ax.set_title("LLM-free pre-simulation accuracy (naive reference, n = 200)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=INK)
    save(fig, OUT, "presim_accuracy.png")
    return True


# ---------------------------------------------------------------- 2. main LLM conditions
def plot_conditions(path: Path = RESULTS / "summary.csv") -> bool:
    if not path.exists():
        return False
    df = pd.read_csv(path)
    main = df[(df["reference"] == "forecast") & (df["n"] >= 40) &
              (df["pm"].isna() | np.isclose(df["pm"].fillna(-1), 0.5))].copy()
    if main.empty:
        return False
    order = ["baseline", "defense_only", "attack", "attack_defense",
             "adaptive", "adaptive_defense", "oracle", "oracle_defense"]
    main["rank"] = main["condition"].map({c: i for i, c in enumerate(order)}).fillna(99)
    main = main.sort_values("rank")

    labels = [c.replace("_", " ") for c in main["condition"]]
    acc = main["accuracy"].to_numpy(float)
    cis = np.array([_parse_ci(c) for c in main["ci95"]])
    y = np.arange(len(main))

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    fig.subplots_adjust(left=0.25, right=0.95, top=0.88, bottom=0.15)
    colors = [BLUE if ("defense" in c or c == "baseline") else ORANGE for c in main["condition"]]
    ax.barh(y, acc, height=0.58, color=colors, zorder=2)
    ax.errorbar(acc, y, xerr=[np.clip(acc - cis[:, 0], 0, None), np.clip(cis[:, 1] - acc, 0, None)],
                fmt="none", ecolor=INK, elinewidth=1.1, capsize=2.5, zorder=3)
    for yi, v in zip(y, acc):
        ax.text(min(v + 0.015, 1.0), yi, f"{v:.3f}", va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.06)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0], ["40%", "60%", "80%", "100%"])
    ax.set_xlabel("Decision accuracy (95% Wilson CI)")
    ax.set_title("LLM integrity experiment by condition (forecast reference, Pm = 0.5)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=INK)
    save(fig, OUT, "accuracy_by_condition.png")
    return True


# ---------------------------------------------------------------- 3. Pm sweep (RQ1 & RQ2)
def plot_pm_sweep(path: Path = RESULTS / "summary.csv") -> bool:
    if not path.exists():
        return False
    df = pd.read_csv(path)
    sub = df[(df["reference"] == "forecast") & df["condition"].isin(["attack", "attack_defense"])].copy()
    if len(sub["pm"].dropna().unique()) < 2:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.18, wspace=0.28)
    for cond, color, label in [("attack", ORANGE, "Attack (no defense)"),
                               ("attack_defense", BLUE, "Attack + defense")]:
        g = sub[sub["condition"] == cond].sort_values("pm")
        axes[0].plot(g["pm"], g["accuracy"], marker="o", linewidth=2, color=color, label=label)
        axes[1].plot(g["pm"], g["asr"], marker="o", linewidth=2, color=color, label=label)

    base = df[(df["reference"] == "forecast") & (df["condition"] == "baseline")]
    if not base.empty:
        axes[0].axhline(float(base["accuracy"].iloc[0]), color=INK2, linestyle="--", linewidth=1.2,
                        label="Baseline")

    for ax, title, ylabel in [(axes[0], "Decision accuracy vs. attack rate", "Accuracy"),
                              (axes[1], "Attack success rate (ASR)", "ASR")]:
        ax.set_title(title)
        ax.set_xlabel("Message corruption probability (Pm)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0.25, 0.5, 1.0])
        ax.set_ylim(0, 1.05)
        ax.axhline(0, color=AXIS, linewidth=0.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.08, 0.99),
               ncols=3, labelcolor=INK2)
    save(fig, OUT, "pm_sweep.png")
    return True


# ---------------------------------------------------------------- 4. Inspector recall by field
def plot_field_recall(path: Path = RESULTS / "fields.csv") -> bool:
    if not path.exists():
        return False
    df = pd.read_csv(path)
    if df.empty:
        return False
    runs = [r for r in df["run"].unique() if "pm0.5" in r and "forecast" in r and "eps1" not in r]
    if not runs:
        runs = list(df["run"].unique())[:2]
    sub = df[df["run"].isin(runs)]
    fields = ["price_level", "soc_pct", "import_kw", "export_kw"]
    piv = sub.pivot_table(index="field", columns="run", values="recall").reindex(fields)

    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.82, bottom=0.18)
    x = np.arange(len(fields))
    n = max(len(piv.columns), 1)
    w = 0.65 / n
    palette = [BLUE, ORANGE, BLUE_STEPS[2], BLUE_STEPS[0]]
    for i, col in enumerate(piv.columns):
        vals = piv[col].fillna(0).to_numpy(float)
        offset = (i - (n - 1) / 2) * w
        ax.bar(x + offset, vals, width=w * 0.9, color=palette[i % len(palette)], label=col, zorder=2)
        for xi, v in zip(x + offset, vals):
            ax.text(xi, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, fields)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Inspector recall")
    ax.set_title("Inspector detection recall by attacked field")
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.legend(loc="upper right", labelcolor=INK2)
    save(fig, OUT, "field_recall.png")
    return True


# ---------------------------------------------------------------- 5. Privacy vs integrity (RQ5)
def plot_tradeoff(summary_path: Path = RESULTS / "summary.csv",
                  mia_path: Path = RESULTS / "mia_baseline.csv",
                  mia_agent_path: Path = RESULTS / "mia_agent_summary.csv") -> bool:
    if not mia_path.exists():
        return False
    mia = pd.read_csv(mia_path)
    if mia.empty or "eps" not in mia.columns:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.18, wspace=0.30)

    eps_order = ["inf", "8", "1"]
    mia["eps_str"] = mia["eps"].astype(str)
    mia = mia.set_index("eps_str").reindex([e for e in eps_order if e in set(mia["eps_str"])])
    x = np.arange(len(mia))
    labels = [f"ε = {e}" if e != "inf" else "ε = ∞" for e in mia.index]
    axes[0].plot(x, mia["auc"], marker="o", linewidth=2, color=BLUE, label="Loss-threshold MIA")
    if mia_agent_path.exists():
        ag = pd.read_csv(mia_agent_path)
        ag["eps_str"] = ag["run"].str.extract(r"eps(\w+)")[0]
        ag = ag.groupby("eps_str")["agent_auc"].last().reindex(mia.index)
        if ag.notna().any():
            axes[0].plot(x, ag.to_numpy(float), marker="s", linewidth=2, color=ORANGE,
                         label="LLM MIA agent")
    axes[0].axhline(0.5, color=AXIS, linestyle="--", linewidth=1.0, label="Random guess (0.5)")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0.45, 1.0)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Privacy leakage vs. DP-SGD budget")
    axes[0].legend(loc="upper right", labelcolor=INK2, fontsize=8)

    if summary_path.exists():
        sm = pd.read_csv(summary_path)
        refs = [("forecast", "ε = ∞"), ("forecast_eps8", "ε = 8"), ("forecast_eps1", "ε = 1")]
        avail = [(r, lbl) for r, lbl in refs if r in set(sm["reference"])]
        if avail:
            rx = np.arange(len(avail))
            for cond, color, name in [("attack_defense", BLUE, "Attack + defense"),
                                      ("defense_only", ORANGE, "Defense only")]:
                vals = []
                for r, _ in avail:
                    row = sm[(sm["reference"] == r) & (sm["condition"] == cond)]
                    vals.append(float(row["accuracy"].iloc[0]) if not row.empty else np.nan)
                axes[1].plot(rx, vals, marker="o", linewidth=2, color=color, label=name)
            axes[1].set_xticks(rx, [lbl for _, lbl in avail])
            axes[1].set_ylim(0.5, 1.02)
            axes[1].set_ylabel("Decision accuracy")
            axes[1].set_title("Integrity defense accuracy vs. DP-SGD")
            axes[1].legend(loc="lower left", labelcolor=INK2, fontsize=8)
    save(fig, OUT, "privacy_integrity_tradeoff.png")
    return True


def main() -> None:
    style()
    jobs = [
        ("presim_accuracy.png", plot_presim),
        ("accuracy_by_condition.png", plot_conditions),
        ("pm_sweep.png", plot_pm_sweep),
        ("field_recall.png", plot_field_recall),
        ("privacy_integrity_tradeoff.png", plot_tradeoff),
    ]
    for name, fn in jobs:
        ok = fn()
        print(f"  {'wrote' if ok else 'skipped (missing input CSV)'}: {OUT.relative_to(ROOT) / name}")


if __name__ == "__main__":
    main()
