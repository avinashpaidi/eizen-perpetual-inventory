"""
Module 07: Interactive Perpetual Inventory & Workforce Count Optimisation App
9-Tab Streamlit Decision Cockpit for Store Managers & Retail Operations Leaders.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is on sys.path so `from src...` works under `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.opt.workforce_scheduler import (
    ASSOCIATES,
    evaluate_schedule_realised_pnl,
    optimize_aisle_walk_sequence,
    recompute_expected_value,
    solve_cpsat_7day_schedule,
)

st.set_page_config(
    page_title="Eizen AI | Perpetual Inventory & Workforce Count Cockpit",
    page_icon="📦",
    layout="wide",
)

DATA_DIR = ROOT_DIR / "artifacts" / "data"
STATS_DIR = ROOT_DIR / "artifacts" / "stats"
FC_DIR = ROOT_DIR / "artifacts" / "forecast"
MOD_DIR = ROOT_DIR / "artifacts" / "models"
OPT_DIR = ROOT_DIR / "artifacts" / "opt"


@st.cache_data
def load_all_artifacts():
    sku_master = pd.read_parquet(DATA_DIR / "sku_master.parquet")
    cal = pd.read_parquet(DATA_DIR / "store_calendar.parquet")
    panel = pd.read_parquet(DATA_DIR / "store_panel.parquet")

    fc_lb = pd.read_csv(FC_DIR / "forecast_leaderboard.csv")
    sku_quads = pd.read_parquet(FC_DIR / "sku_quadrants.parquet")

    cat_dist = pd.read_csv(STATS_DIR / "category_count_distributions.csv")
    zero_power = pd.read_csv(STATS_DIR / "zero_streak_power.csv")
    hazards = pd.read_csv(STATS_DIR / "category_survival_hazards.csv")
    with open(STATS_DIR / "stats_summary.json", "r", encoding="utf-8") as f:
        stats_summary = json.load(f)

    gap_lb = pd.read_csv(MOD_DIR / "gap_model_leaderboard.csv")
    feat_imp = pd.read_csv(MOD_DIR / "lgbm_feature_importance.csv")
    plan_7d = pd.read_parquet(MOD_DIR / "gap_predictions_7day.parquet")
    plan_7d = plan_7d.merge(sku_master[["sku_id", "price", "unit_margin", "unit_cost"]], on="sku_id", how="left")

    opt_sched = pd.read_parquet(OPT_DIR / "optimal_7day_schedule.parquet")
    policy_comp = pd.read_csv(OPT_DIR / "policy_comparison.csv")
    cap_curve = pd.read_csv(OPT_DIR / "capacity_curve.csv")
    sens_df = pd.read_csv(OPT_DIR / "sensitivity_analysis.csv")
    with open(OPT_DIR / "solver_metadata.json", "r", encoding="utf-8") as f:
        solver_meta = json.load(f)

    return {
        "sku_master": sku_master,
        "cal": cal,
        "panel": panel,
        "fc_lb": fc_lb,
        "sku_quads": sku_quads,
        "cat_dist": cat_dist,
        "zero_power": zero_power,
        "hazards": hazards,
        "stats_summary": stats_summary,
        "gap_lb": gap_lb,
        "feat_imp": feat_imp,
        "plan_7d": plan_7d,
        "opt_sched": opt_sched,
        "policy_comp": policy_comp,
        "cap_curve": cap_curve,
        "sens_df": sens_df,
        "solver_meta": solver_meta,
    }


def main():
    st.title("Perpetual Inventory Gap Prediction & Workforce Count Optimisation")
    st.caption("STORE_0001 | 1,600 SKUs | 16 Aisles | 3 Associates (240 mins/day) | OR-Tools CP-SAT + Calibrated ML")

    if not (OPT_DIR / "optimal_7day_schedule.parquet").exists():
        st.error("Artifacts not found. Please run the pipeline scripts first (see README.md).")
        st.stop()

    art = load_all_artifacts()
    policy_comp = art["policy_comp"]

    # Top KPI Banner
    cp_row = policy_comp[policy_comp["Policy"].str.contains("CP-SAT")].iloc[0]
    abc_row = policy_comp[policy_comp["Policy"].str.contains("Legacy ABC")].iloc[0]
    greedy_row = policy_comp[policy_comp["Policy"].str.contains("Greedy")].iloc[0]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "7-Day Net Profit (CP-SAT)",
        f"${cp_row['Net Dollar Profit ($)']:,.2f}",
        f"+${cp_row['Net Dollar Profit ($)'] - abc_row['Net Dollar Profit ($)']:,.2f} vs ABC",
    )
    k2.metric(
        "Net Recovery / Labour Hr",
        f"${cp_row['Net Recovery / Labour Hr ($)']:.2f}/hr",
        f"+${cp_row['Net Recovery / Labour Hr ($)'] - greedy_row['Net Recovery / Labour Hr ($)']:.2f} vs Greedy",
    )
    k3.metric(
        "Gap Hit Rate (Precision)",
        f"{cp_row['Precision (Hit Rate %)']:.1f}%",
        f"{int(cp_row['True Gaps Caught'])} gaps caught",
    )
    k4.metric(
        "Aisle Bundling Density",
        f"{cp_row['Items / Aisle']:.2f} SKUs/aisle",
        f"{int(cp_row['Aisle Visits (7d)'])} aisle visits",
    )
    k5.metric(
        "Annualised Store Lift",
        f"${(cp_row['Net Dollar Profit ($)'] - abc_row['Net Dollar Profit ($)']) * 52:,.0f}/yr",
        "240 mins/day budget",
    )

    tabs = st.tabs([
        "1. Executive Overview",
        "2. Simulator & Data Health",
        "3. Statistical Diagnostics",
        "4. Demand Under Censoring",
        "5. Gap Model Leaderboard",
        "6. SKU Trajectory Explorer",
        "7. Live Economic Simulator",
        "8. 7-Day Workforce Schedule",
        "9. Production & Scale",
    ])

    # -----------------------------------------------------------------------
    # TAB 1: Executive Overview & 4-Policy Counterfactual
    # -----------------------------------------------------------------------
    with tabs[0]:
        st.subheader("4-Policy 7-Day Counterfactual Benchmark (Same Demand & Shock Realisations)")
        st.dataframe(policy_comp, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_pnl = px.bar(
                policy_comp,
                x="Policy",
                y=["Gross Dollar Recovery ($)", "Labour Cost ($)", "Net Dollar Profit ($)"],
                barmode="group",
                title="7-Day Gross Recovery, Labour Cost & Net Profit ($)",
            )
            st.plotly_chart(fig_pnl, use_container_width=True)
        with c2:
            fig_eff = px.bar(
                policy_comp[policy_comp["SKUs Counted (7d)"] > 0],
                x="Policy",
                y="Net Recovery / Labour Hr ($)",
                color="Items / Aisle",
                title="Dollar Recovery per Paid Labour Hour & Aisle Bundling Density",
            )
            st.plotly_chart(fig_eff, use_container_width=True)

        st.info(
            "**Why CP-SAT Beats Greedy Top-EV:** Paying a 4-minute setup penalty every time an associate enters an aisle makes "
            "scattered top-1 SKU picks expensive. CP-SAT bundles multiple moderate-to-high value discrepancies within already-open aisles, "
            "raising items counted per aisle visit and boosting net profit per labour hour."
        )

    # -----------------------------------------------------------------------
    # TAB 2: Simulator & Data Health
    # -----------------------------------------------------------------------
    with tabs[1]:
        st.subheader("STORE_0001 Inventory Record Inaccuracy Breakdown by Category")
        panel = art["panel"]
        sku_m = art["sku_master"]
        merged_cat = panel.merge(sku_m[["sku_id", "category"]], on="sku_id")
        merged_cat["inaccurate"] = merged_cat["gap_true_pre_count"].abs() >= 2
        merged_cat["phantom"] = merged_cat["gap_true_pre_count"] >= 2
        merged_cat["ghost"] = merged_cat["gap_true_pre_count"] <= -2

        cat_summary = (
            merged_cat.groupby("category", as_index=False)
            .agg(
                Material_Gap_Rate=("inaccurate", "mean"),
                Phantom_Rate=("phantom", "mean"),
                Ghost_Rate=("ghost", "mean"),
                Mean_Abs_Gap=("gap_true_pre_count", lambda s: s.abs().mean()),
            )
            .sort_values("Material_Gap_Rate", ascending=False)
        )
        cat_summary["Material_Gap_Rate"] = (cat_summary["Material_Gap_Rate"] * 100).round(1)
        cat_summary["Phantom_Rate"] = (cat_summary["Phantom_Rate"] * 100).round(1)
        cat_summary["Ghost_Rate"] = (cat_summary["Ghost_Rate"] * 100).round(1)
        cat_summary["Mean_Abs_Gap"] = cat_summary["Mean_Abs_Gap"].round(2)

        col1, col2 = st.columns([1.1, 1])
        with col1:
            fig_cat = px.bar(
                cat_summary,
                x="category",
                y=["Phantom_Rate", "Ghost_Rate"],
                title="Phantom Inventory (G >= 2) vs. Ghost Shortage (G <= -2) % by Category",
                labels={"value": "% of SKU-Days", "category": "Category"},
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        with col2:
            st.dataframe(cat_summary, use_container_width=True, hide_index=True)

        # Regime shift verification (Day 400 HBA theft wave)
        hba_daily = (
            merged_cat[merged_cat["category"] == "Health & Beauty"]
            .groupby("day_idx", as_index=False)["phantom"]
            .mean()
        )
        hba_daily["Phantom_Pct_7d_MA"] = hba_daily["phantom"].rolling(7, min_periods=1).mean() * 100
        fig_reg = px.line(
            hba_daily,
            x="day_idx",
            y="Phantom_Pct_7d_MA",
            title="Regime Shift Verification: Health & Beauty Phantom Inventory Rate (Day 400 Shrink Surge)",
        )
        fig_reg.add_vline(x=400, line_dash="dash", line_color="red", annotation_text="Day 400 Shrink Wave")
        st.plotly_chart(fig_reg, use_container_width=True)

    # -----------------------------------------------------------------------
    # TAB 3: Statistical Diagnostics (Module 02)
    # -----------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Module 02: Count Likelihoods, Zero-Streak Power & Survival Hazards")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Category Overdispersion & Likelihood Selection**")
            st.dataframe(art["cat_dist"], use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Discrete-Time Survival Hazard & Recommended Recount Interval**")
            st.dataframe(art["hazards"], use_container_width=True, hide_index=True)

        c3, c4 = st.columns(2)
        with c3:
            fig_pow = px.line(
                art["zero_power"],
                x="Zero_Streak_Days",
                y="P_Under_Normal_Demand (Type_I_Error)",
                markers=True,
                title="Zero-Streak False-Alarm Curve for Slow Mover (lambda = 0.3 units/day)",
            )
            fig_pow.add_hline(y=0.05, line_dash="dash", line_color="red", annotation_text="alpha = 0.05 (Day 10)")
            st.plotly_chart(fig_pow, use_container_width=True)
        with c4:
            ss = art["stats_summary"]
            st.markdown("**Sequential Detection & Calibration Summary**")
            st.metric(
                "CUSUM Average Run Length (ARL_0)",
                f"{ss['cusum_arl0_days']} days",
                f"{ss['cusum_wasted_counts_per_week']} wasted counts/wk",
            )
            st.metric(
                "Isotonic Calibration Brier Score",
                f"{ss['brier_score_calibrated']}",
                f"Down from {ss['brier_score_uncalibrated']} uncalibrated",
            )
            st.metric(
                "Top-50 Schedule Jaccard Overlap (Cal vs Uncal)",
                f"{ss['top50_schedule_jaccard_overlap']}",
                "Calibration shifts aisle picks",
            )

    # -----------------------------------------------------------------------
    # TAB 4: Demand Under Censoring (Module 03)
    # -----------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Module 03: Recovering Uncensored Demand from Phantom Stockouts")
        st.dataframe(art["fc_lb"], use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            fig_bias = px.bar(
                art["fc_lb"],
                x="Model",
                y="Mean Bias (Phantom Gap Days)",
                color="Model",
                title="Downward Demand Bias During Phantom Stockout Days (Closer to 0 is Better)",
            )
            st.plotly_chart(fig_bias, use_container_width=True)
        with col2:
            q_counts = pd.DataFrame(
                list(art["stats_summary"]["quadrant_counts"].items()), columns=["Quadrant", "SKU_Count"]
            )
            fig_quad = px.pie(
                q_counts,
                names="Quadrant",
                values="SKU_Count",
                title="Syntetos-Boylan ADI / CV^2 Demand Intermittency Quadrants (1,600 SKUs)",
            )
            st.plotly_chart(fig_quad, use_container_width=True)

    # -----------------------------------------------------------------------
    # TAB 5: Gap Prediction Model Leaderboard (Module 04)
    # -----------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Module 04: Multi-Tier Gap Prediction Leaderboard (Strict Temporal Holdout)")
        st.dataframe(art["gap_lb"], use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_p250 = px.bar(
                art["gap_lb"],
                x="Model",
                y=["PR-AUC (All Test)", "Precision@250 (Daily)", "PR-AUC (Unbiased 90d Slice)"],
                barmode="group",
                title="Ranking Accuracy & Daily Precision@250 Across Model Tiers",
            )
            st.plotly_chart(fig_p250, use_container_width=True)
        with c2:
            fig_imp = px.bar(
                art["feat_imp"].head(12).iloc[::-1],
                x="importance",
                y="feature",
                orientation="h",
                title="Top 12 Predictive Signals (LightGBM Split Importance)",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    # -----------------------------------------------------------------------
    # TAB 6: SKU Trajectory Explorer
    # -----------------------------------------------------------------------
    with tabs[5]:
        st.subheader("SKU-Level Book Stock vs. True Physical Shelf Stock Trajectory")
        sku_list = art["sku_master"]["sku_id"].tolist()
        sel_sku = st.selectbox("Select SKU to inspect:", sku_list, index=0)
        day_range = st.slider("Day Range:", 0, 729, (350, 500))

        sub_p = art["panel"][
            (art["panel"]["sku_id"] == sel_sku)
            & (art["panel"]["day_idx"] >= day_range[0])
            & (art["panel"]["day_idx"] <= day_range[1])
        ].copy()
        sku_info = art["sku_master"][art["sku_master"]["sku_id"] == sel_sku].iloc[0]
        st.caption(
            f"**{sel_sku}** | Category: `{sku_info['category']}` | Aisle: `{sku_info['aisle_id']}` | "
            f"Price: `${sku_info['price']:.2f}` | Margin: `{sku_info['unit_margin']*100:.0f}%` | "
            f"Count Time: `{sku_info['count_time_mins']} mins` | Locked Case: `{sku_info['locked_case']}`"
        )

        fig_traj = go.Figure()
        fig_traj.add_trace(
            go.Scatter(x=sub_p["day_idx"], y=sub_p["book_soh"], name="Book SOH (Computer)", line=dict(color="royalblue", width=2))
        )
        fig_traj.add_trace(
            go.Scatter(x=sub_p["day_idx"], y=sub_p["true_shelf_on_hand"], name="True Shelf Stock", line=dict(color="seagreen", width=2))
        )
        fig_traj.add_trace(
            go.Bar(x=sub_p["day_idx"], y=sub_p["sales_obs"], name="Observed POS Sales", marker_color="lightgray", opacity=0.5)
        )

        counts = sub_p[sub_p["counted_flag"] == 1]
        if len(counts) > 0:
            fig_traj.add_trace(
                go.Scatter(
                    x=counts["day_idx"],
                    y=counts["true_shelf_on_hand"],
                    mode="markers",
                    name="Cycle Count Reset",
                    marker=dict(color="crimson", size=10, symbol="diamond"),
                )
            )
        fig_traj.update_layout(
            title=f"Daily Inventory Ledger vs. Physical Reality ({sel_sku})",
            xaxis_title="Day Index",
            yaxis_title="Units",
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    # -----------------------------------------------------------------------
    # TAB 7: Live Economic Parameter & Capacity Simulator (Module 05)
    # -----------------------------------------------------------------------
    with tabs[6]:
        st.subheader("Module 05: Interactive Economic Parameter & Labour Budget Sensitivity")
        sc1, sc2, sc3, sc4 = st.columns(4)
        s_sub = sc1.slider("In-Store Substitution Rate", 0.15, 0.75, 0.45, 0.05)
        b_aband = sc2.slider("Basket Abandonment Rate", 0.02, 0.20, 0.09, 0.01)
        fp_cost = sc3.slider("False-Alarm Penalty ($)", 0.0, 2.0, 0.25, 0.05)
        live_budget = sc4.slider("Daily Labour Budget (Mins)", 120, 480, 240, 30)

        if st.button("Re-Solve 7-Day CP-SAT Schedule with Custom Parameters"):
            with st.spinner("Solving OR-Tools CP-SAT..."):
                p_custom = art["plan_7d"].copy()
                p_custom["expected_net_value_usd"] = recompute_expected_value(
                    p_custom, s_sub=s_sub, b_aband=b_aband, fp_cost=fp_cost
                )
                s_custom, m_custom = solve_cpsat_7day_schedule(
                    p_custom, daily_budget_mins=live_budget, max_solve_seconds=6.0
                )
                pnl_custom = evaluate_schedule_realised_pnl(art["plan_7d"], s_custom)
                st.success(f"Solved in {m_custom['solve_time_seconds']}s ({m_custom['solver_status']})")
                st.json(pnl_custom)

        c1, c2 = st.columns(2)
        with c1:
            fig_cap = px.line(
                art["cap_curve"],
                x="Daily_Budget_Mins",
                y=["Net Dollar Profit ($)", "Gross Dollar Recovery ($)", "Labour Cost ($)"],
                markers=True,
                title="Labour Capacity Curve: Diminishing Marginal Returns (120 to 480 mins/day)",
            )
            st.plotly_chart(fig_cap, use_container_width=True)
        with c2:
            st.markdown("**Pre-Computed Economic Sensitivity Scenarios**")
            st.dataframe(art["sens_df"], use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # TAB 8: 7-Day Associate Workforce Schedule & Aisle Route (Module 06)
    # -----------------------------------------------------------------------
    with tabs[7]:
        st.subheader("Module 06: Optimal 7-Day Associate Count Schedule & TSP Aisle Walk Order")
        opt_sched = art["opt_sched"]
        sel_day = st.selectbox("Select Planning Day (1–7):", list(range(1, 8)), index=0)
        day_sched = opt_sched[opt_sched["plan_day"] == sel_day].sort_values(
            ["worker_id", "aisle_id", "expected_gross_usd"], ascending=[True, True, False]
        )

        # Associate workload summary for selected day
        w_rows = []
        for w in ASSOCIATES:
            w_sub = day_sched[day_sched["worker_id"] == w["worker_id"]]
            aisles_v = sorted(w_sub["aisle_id"].unique().tolist())
            route, _ = optimize_aisle_walk_sequence(aisles_v)
            used_m = w_sub["count_time_mins"].sum() + len(aisles_v) * 4.0
            w_rows.append(
                {
                    "Associate": f"{w['name']} ({w['worker_id']})",
                    "Locked Key": "Yes" if w["locked_access"] else "No",
                    "Shift Cap (Mins)": w["daily_mins"],
                    "Scheduled Mins": round(used_m, 1),
                    "SKUs Assigned": len(w_sub),
                    "Aisles Visited": len(aisles_v),
                    "Optimal TSP Walk Route": " -> ".join(route) if route else "None",
                }
            )
        st.dataframe(pd.DataFrame(w_rows), use_container_width=True, hide_index=True)
        st.dataframe(day_sched, use_container_width=True, hide_index=True)

        csv_bytes = opt_sched.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Full 7-Day Optimal Count Schedule (CSV)",
            data=csv_bytes,
            file_name="eizen_optimal_7day_count_schedule.csv",
            mime="text/csv",
        )

    # -----------------------------------------------------------------------
    # TAB 9: Production Architecture, Scale & Limitations
    # -----------------------------------------------------------------------
    with tabs[8]:
        st.subheader("Enterprise Deployment at 2,000 Stores & Self-Critique")
        st.markdown(
            """
            * **Nightly Batch Architecture (2,000 Stores x 40,000 SKUs x 14 Horizons = 1.12B Rows):**
              * Weekly teacher training with **Temporal Fusion Transformer (TFT)** on stratified store clusters.
              * Knowledge distillation into **Isotonic-Calibrated LightGBM** student models for nightly 12-minute CPU batch scoring.
              * Parallelised per-store **OR-Tools CP-SAT** scheduling (< 2 minutes wall-clock on a 32-core cluster).
            * **Anti-Feedback-Loop Exploration:** Reserves **5% of daily count minutes (~12 SKUs/day)** for stratified random exploration counts so the model keeps receiving unbiased labels.
            * **Aisle-Clustered A/B Field Test:** 20 matched stores over 8 weeks (randomised at aisle-cluster level to prevent within-aisle substitution contamination) to verify net POS sales lift.
            """
        )
        st.json(art["solver_meta"])


if __name__ == "__main__":
    main()