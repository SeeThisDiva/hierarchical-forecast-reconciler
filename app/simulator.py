"""Interactive inventory cost and hierarchy coherence explorer (Streamlit)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from reconciler.inventory_sim import NewsvendorConfig, compare_inventory_policies

st.set_page_config(
    page_title="Hierarchical Forecast Reconciler",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal neutral styling adhering to high-contrast editorial design craft
st.markdown(
    """
    <style>
    .stApp { background-color: #FAFAF9; color: #18181B; }
    h1, h2, h3 { color: #18181B; letter-spacing: -0.02em; }
    [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; color: #0F766E; }
    [data-testid="stSidebar"] { background-color: #F4F4F5; border-right: 1px solid #E4E4E7; }
    .subtle-note { color: #52525B; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_summary(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return dict(json.loads(p.read_text(encoding="utf-8")))


@st.cache_data(show_spinner=False)
def load_inventory_arrays(path_str: str) -> dict[str, np.ndarray] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    with np.load(p) as data:
        return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}


def main() -> None:
    st.title("Probabilistic hierarchical forecast reconciler")
    st.markdown(
        '<p class="subtle-note">Coherent MinT-Shrink reconciliation, non-negative projection, '
        "and asymmetric newsvendor inventory cost analysis.</p>",
        unsafe_allow_html=True,
    )

    summary = load_summary("reports/summary_benchmark.json")
    arrays = load_inventory_arrays("reports/app_inventory_arrays.npz")

    if summary is None:
        st.info(
            "Benchmark reports have not been generated yet. Run "
            "`reconciler reproduce` (or `make reproduce`) to populate metrics and figures."
        )
        return

    with st.sidebar:
        st.header("Inventory cost parameters")
        stockout_cost = st.slider(
            "Lost-margin stockout cost (USD / unit)",
            min_value=1.0,
            max_value=15.0,
            value=4.5,
            step=0.5,
        )
        holding_cost = st.slider(
            "Holding and spoilage cost (USD / unit)",
            min_value=0.2,
            max_value=6.0,
            value=1.0,
            step=0.2,
        )
        cfg = NewsvendorConfig(stockout_cost=stockout_cost, holding_cost=holding_cost)
        st.metric("Optimal critical fractile q*", f"{cfg.critical_fractile:.3f}")

        available_levels = ["Total", "Store", "Category", "Department", "Bottom SKU"]
        selected_levels = st.multiselect(
            "Hierarchy levels to display",
            options=available_levels,
            default=available_levels,
        )

    tab_overview, tab_accuracy, tab_scaling, tab_inventory = st.tabs(
        ["Overview", "Level accuracy", "Solver scaling", "Inventory cost simulator"]
    )

    with tab_overview:
        coh_rows = summary.get("phase4_scale", {}).get("coherence_audit_rows", [])
        raw_row = coh_rows[0] if coh_rows else {}
        mint_row = coh_rows[-1] if coh_rows else {}
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw coherence error", f"{float(raw_row.get('max_coherence_error', 0.0)):,.2f}")
        c2.metric("Reconciled error", f"{float(mint_row.get('max_coherence_error', 0.0)):,.2f}")
        c3.metric("Raw negative cells", f"{int(raw_row.get('negative_count', 0)):,}")
        c4.metric("Reconciled negatives", f"{int(mint_row.get('negative_count', 0)):,}")

        if coh_rows:
            st.subheader("Coherence and non-negativity audit")
            st.dataframe(pd.DataFrame(coh_rows), use_container_width=True, hide_index=True)

        nixtla = summary.get("phase3_nixtla_parity", {})
        if nixtla.get("nixtla_parity"):
            st.subheader("Wiki2 parity against Nixtla hierarchicalforecast")
            parity_rows = [
                {
                    "Method": k,
                    "Max absolute diff": f"{v['max_abs_diff']:.3e}",
                    "Within 1e-5": "Pass" if v["passed"] else "Fail",
                }
                for k, v in nixtla["nixtla_parity"].items()
            ]
            st.dataframe(pd.DataFrame(parity_rows), use_container_width=True, hide_index=True)

    with tab_accuracy:
        by_method = summary.get("phase6_metrics", {}).get("comparison_by_method", {})
        if by_method:
            method_pick = st.selectbox("Select method", options=list(by_method.keys()))
            rows = [
                r
                for r in by_method[method_pick]
                if (not selected_levels or any(lv in r["level"] for lv in selected_levels))
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        fig_acc = Path("figures/level_accuracy.png")
        if fig_acc.exists():
            st.image(str(fig_acc), caption="Level-by-level MASE and Pinball loss")

    with tab_scaling:
        bench_rows = summary.get("phase4_scale", {}).get("solver_benchmarks", [])
        if bench_rows:
            st.subheader("Condition number, solve latency, and peak RSS")
            st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)
        fig_lat = Path("figures/conditioning_and_latency.png")
        if fig_lat.exists():
            st.image(str(fig_lat), caption="MinT-Shrink solve latency and memory scaling")

    with tab_inventory:
        if arrays is not None and "y_true_bottom" in arrays:
            policies = {
                "Un-reconciled Independent SKU (P80)": arrays["unrec_p80"],
                "Bottom-Up Non-Neg (P80)": arrays["bu_p80"],
                "Coherent MinT-Shrink + NN (P80)": arrays["mint_p80"],
                "Coherent MinT-Shrink + NN (q*)": arrays["mint_qstar"],
            }
            live_rows = compare_inventory_policies(
                y_true_bottom=arrays["y_true_bottom"],
                policy_orders=policies,
                config=cfg,
                n_stores=1,
                horizon_days=7,
                baseline_name="Un-reconciled Independent SKU (P80)",
            )
            st.subheader("Live weekly cost per store (USD)")
            df_inv = pd.DataFrame(live_rows)
            st.dataframe(
                df_inv[
                    [
                        "policy",
                        "stockout_units_weekly_per_store",
                        "overstock_units_weekly_per_store",
                        "total_cost_usd_weekly_per_store",
                        "delta_usd_weekly_per_store",
                        "delta_pct_vs_baseline",
                        "fill_rate_pct",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
            chart_df = df_inv.set_index("policy")[
                ["stockout_cost_usd_weekly_per_store", "holding_cost_usd_weekly_per_store"]
            ]
            st.bar_chart(chart_df)
        else:
            st.warning("Inventory simulation arrays missing. Run `reconciler reproduce` first.")


if __name__ == "__main__":
    main()
