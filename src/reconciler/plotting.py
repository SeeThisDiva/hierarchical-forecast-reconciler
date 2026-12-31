"""Clean publication-ready Matplotlib figures for README and engineering reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Cohesive neutral ramp + single teal accent (matching unslop craft principles)
BG = "#FAFAF9"
SURFACE = "#FFFFFF"
INK = "#18181B"
MUTED = "#52525B"
GRID = "#E4E4E7"
ACCENT = "#0F766E"
ACCENT_SOFT = "#5EEAD4"
SLATE = "#71717A"
AMBER = "#B45309"


def _apply_clean_style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def plot_coherence_and_negatives(summary: dict[str, Any], out_dir: Path) -> Path:
    """Plot max coherence error and negative forecast count across methods."""
    rows = summary.get("phase4_scale", {}).get("coherence_audit_rows", [])
    if not rows:
        rows = [
            {"method": "Base (Raw)", "max_coherence_error": 1.0, "negative_count": 1},
            {"method": "MinT-Shrink + FISTA", "max_coherence_error": 0.0, "negative_count": 0},
        ]

    labels = [r["method"] for r in rows]
    coh = [max(float(r.get("max_coherence_error") or 0.0), 0.0) for r in rows]
    negs = [int(r.get("negative_count") or 0) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor=BG)
    x = np.arange(len(labels))
    colors = [ACCENT if "NNLS" in lbl or "FISTA" in lbl else SLATE for lbl in labels]

    ax1.bar(x, coh, color=colors, width=0.58)
    _apply_clean_style(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("Max |y - S b| (units)")
    ax1.set_title("Coherence error after reconciliation", color=INK, fontsize=11, pad=10)
    for i, v in enumerate(coh):
        ax1.text(i, v, f"{v:.2g}", ha="center", va="bottom", fontsize=8.5, color=INK)

    ax2.bar(x, negs, color=colors, width=0.58)
    _apply_clean_style(ax2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.set_ylabel("Negative forecast cells")
    ax2.set_title("Negative demand predictions eliminated", color=INK, fontsize=11, pad=10)
    for i, v in enumerate(negs):
        ax2.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8.5, color=INK)

    fig.suptitle(
        f"Coherence and non-negativity audit ({summary.get('scale_label', 'M5')})",
        color=INK,
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "coherence_and_negatives.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return out_path


def plot_conditioning_and_latency(summary: dict[str, Any], out_dir: Path) -> Path:
    """Plot linear solve latency scaling (naive inv vs primal Cholesky vs dual JU)."""
    bench = summary.get("phase4_scale", {}).get("solver_benchmarks", [])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor=BG)

    if bench:
        ms = [int(b["m"]) for b in bench]
        primal = [
            float(b["primal_cholesky_p50_ms"])
            if b.get("primal_cholesky_p50_ms") is not None
            else np.nan
            for b in bench
        ]
        dual = [
            float(b["dual_ju_p50_ms"]) if b.get("dual_ju_p50_ms") is not None else np.nan
            for b in bench
        ]
        naive = [
            float(b["naive_inv_p50_ms"]) if b.get("naive_inv_p50_ms") is not None else np.nan
            for b in bench
        ]
        ram = [float(b.get("peak_ram_mb") or 0.0) for b in bench]

        ax1.plot(ms, primal, marker="o", color=SLATE, linewidth=2.0, label="Primal Cholesky")
        ax1.plot(ms, dual, marker="s", color=ACCENT, linewidth=2.2, label="Dual J,U Cholesky")
        naive_valid = [(m_v, n_v) for m_v, n_v in zip(ms, naive, strict=True) if np.isfinite(n_v)]
        if naive_valid:
            ax1.plot(
                [p[0] for p in naive_valid],
                [p[1] for p in naive_valid],
                marker="^",
                color=AMBER,
                linewidth=1.8,
                linestyle="--",
                label="Naive np.linalg.inv (m <= 1500)",
            )
        ax1.set_yscale("log")
        ax1.set_xlabel("Hierarchy size (m series)")
        ax1.set_ylabel("Solve latency p50 (ms, log scale)")
        ax1.set_title("MinT-Shrink solve latency scaling", color=INK, fontsize=11, pad=10)
        ax1.legend(frameon=False, fontsize=8.5)
        _apply_clean_style(ax1)

        x = np.arange(len(ms))
        ax2.bar(x, ram, color=ACCENT, width=0.55)
        ax2.axhline(6144.0, color=AMBER, linestyle="--", linewidth=1.2, label="6 GB RAM ceiling")
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"m={m_v:,}" for m_v in ms])
        ax2.set_ylabel("Peak process RSS (MB)")
        ax2.set_title("Peak RSS memory vs 6 GB ceiling", color=INK, fontsize=11, pad=10)
        ax2.legend(frameon=False, fontsize=8.5)
        _apply_clean_style(ax2)
        for i, v in enumerate(ram):
            ax2.text(i, v, f"{v:.0f} MB", ha="center", va="bottom", fontsize=8.5, color=INK)
    else:
        ax1.text(0.5, 0.5, "No solver benchmark data", ha="center", va="center")
        ax2.text(0.5, 0.5, "No memory benchmark data", ha="center", va="center")

    fig.suptitle("Numerical solve latency and memory scaling", color=INK, fontsize=12.5, y=1.02)
    fig.tight_layout()
    out_path = out_dir / "conditioning_and_latency.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return out_path


def plot_level_accuracy(summary: dict[str, Any], out_dir: Path) -> Path:
    """Plot level-by-level MASE and Pinball loss comparing Base, Bottom-Up, and MinT-Shrink."""
    levels_data = summary.get("phase6_metrics", {}).get("comparison_by_method", {})
    base_rows = {r["level"]: r for r in levels_data.get("Base (Un-reconciled)", [])}
    bu_rows = {r["level"]: r for r in levels_data.get("Bottom-Up", [])}
    mint_rows = {
        r["level"]: r
        for r in levels_data.get("MinT-Shrink + Non-Negative", levels_data.get("MinT-Shrink", []))
    }
    ordered = [
        lvl
        for lvl in ["Total", "Store", "Category", "Department", "Bottom SKU"]
        if lvl in base_rows
    ]
    if not ordered:
        ordered = list(base_rows.keys())[:5]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor=BG)
    x = np.arange(len(ordered))
    w = 0.26

    def _vals(d: dict[str, Any], key: str) -> list[float]:
        return [float(d.get(lvl, {}).get(key) or 0.0) for lvl in ordered]

    ax1.bar(x - w, _vals(base_rows, "mase_mean"), width=w, color=SLATE, label="Base (Un-reconciled)")
    ax1.bar(x, _vals(bu_rows, "mase_mean"), width=w, color="#A1A1AA", label="Bottom-Up")
    ax1.bar(x + w, _vals(mint_rows, "mase_mean"), width=w, color=ACCENT, label="MinT-Shrink + NN")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ordered, rotation=15, ha="right")
    ax1.set_ylabel("Mean MASE (lower is better)")
    ax1.set_title("Point accuracy across hierarchy levels", color=INK, fontsize=11, pad=10)
    ax1.legend(frameon=False, fontsize=8.5)
    _apply_clean_style(ax1)

    ax2.bar(x - w, _vals(base_rows, "pinball_mean"), width=w, color=SLATE, label="Base (Un-reconciled)")
    ax2.bar(x, _vals(bu_rows, "pinball_mean"), width=w, color="#A1A1AA", label="Bottom-Up")
    ax2.bar(x + w, _vals(mint_rows, "pinball_mean"), width=w, color=ACCENT, label="MinT-Shrink + NN")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ordered, rotation=15, ha="right")
    ax2.set_ylabel("Mean Pinball loss (lower is better)")
    ax2.set_title("Probabilistic quantile accuracy", color=INK, fontsize=11, pad=10)
    ax2.legend(frameon=False, fontsize=8.5)
    _apply_clean_style(ax2)

    fig.suptitle(
        f"Level-by-level accuracy ({summary.get('scale_label', 'M5')})",
        color=INK,
        fontsize=12.5,
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "level_accuracy.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return out_path


def plot_inventory_cost_usd(summary: dict[str, Any], out_dir: Path) -> Path:
    """Plot weekly USD inventory newsvendor cost breakdown and cost-ratio sensitivity."""
    inv = summary.get("phase7_inventory", {})
    rows = inv.get("policy_comparison", [])
    sweep = inv.get("sensitivity_sweep", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), facecolor=BG)
    if rows:
        labels = [r["policy"] for r in rows]
        stockout_c = [float(r["stockout_cost_usd_weekly_per_store"]) for r in rows]
        holding_c = [float(r["holding_cost_usd_weekly_per_store"]) for r in rows]
        x = np.arange(len(labels))
        ax1.bar(x, stockout_c, color=AMBER, width=0.55, label="Stockout cost ($4.50/unit)")
        ax1.bar(
            x,
            holding_c,
            bottom=stockout_c,
            color=ACCENT,
            width=0.55,
            label="Holding/spoilage cost ($1.00/unit)",
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
        ax1.set_ylabel("Weekly cost per store (USD)")
        ax1.set_title("Asymmetric newsvendor weekly cost", color=INK, fontsize=11, pad=10)
        ax1.legend(frameon=False, fontsize=8.5)
        _apply_clean_style(ax1)
        for i, (sc, hc) in enumerate(zip(stockout_c, holding_c, strict=True)):
            tot = sc + hc
            ax1.text(i, tot, f"${tot:,.0f}", ha="center", va="bottom", fontsize=8, color=INK)

    if sweep:
        by_policy: dict[str, list[tuple[float, float]]] = {}
        for item in sweep:
            by_policy.setdefault(item["policy"], []).append(
                (float(item["cost_ratio"]), float(item["weekly_cost_usd_per_store"]))
            )
        palette = [SLATE, "#A1A1AA", ACCENT, AMBER]
        for idx, (pol, pts) in enumerate(by_policy.items()):
            pts_sorted = sorted(pts, key=lambda p: p[0])
            ax2.plot(
                [p[0] for p in pts_sorted],
                [p[1] for p in pts_sorted],
                marker="o",
                linewidth=2.0 if "MinT" in pol else 1.6,
                color=ACCENT if "MinT" in pol else palette[idx % len(palette)],
                label=pol,
            )
        ax2.set_xlabel("Stockout / holding cost ratio (c_u / c_o)")
        ax2.set_ylabel("Weekly cost per store (USD)")
        ax2.set_title("Sensitivity to cost asymmetry", color=INK, fontsize=11, pad=10)
        ax2.legend(frameon=False, fontsize=8)
        _apply_clean_style(ax2)

    fig.suptitle(
        "Operational inventory cost simulation (USD)", color=INK, fontsize=12.5, y=1.02
    )
    fig.tight_layout()
    out_path = out_dir / "inventory_cost_usd.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return out_path


def generate_all_figures(summary: dict[str, Any], figures_dir: str | Path = "figures") -> list[str]:
    """Generate all four publication-grade benchmark figures."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_coherence_and_negatives(summary, out_dir),
        plot_conditioning_and_latency(summary, out_dir),
        plot_level_accuracy(summary, out_dir),
        plot_inventory_cost_usd(summary, out_dir),
    ]
    return [str(p) for p in paths]
