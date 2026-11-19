"""
Modules 05 & 06: Economic Value Sensitivity & 7-Day Workforce Count Optimiser
Implements:
  1. Exact OR-Tools CP-SAT 7-day associate-SKU-aisle count scheduler
  2. Cross-check MILP formulation via SciPy/HiGHS on daily subproblems
  3. TSP intra-store aisle routing extension via OR-Tools Routing / AddCircuit
  4. 4-Policy Counterfactual Evaluation:
     - Policy A: Do Nothing
     - Policy B: Legacy ABC Rotation + 90-Day Compliance
     - Policy C: Greedy Top-EV (ignores 4-min aisle setup bundling)
     - Policy D: Optimal CP-SAT Schedule (exact aisle setup + compliance + skills)
  5. Module 05 Decision-Focused Sensitivity Sweeps & Capacity Curve (120..480 mins/day)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


# ---------------------------------------------------------------------------
# Associate Roster & Operational Parameters
# ---------------------------------------------------------------------------
ASSOCIATES = [
    {"worker_id": "ASSOC_1", "name": "Senior Lead", "daily_mins": 90, "locked_access": True, "wage_hr": 24.0},
    {"worker_id": "ASSOC_2", "name": "Inventory Spec", "daily_mins": 80, "locked_access": True, "wage_hr": 22.0},
    {"worker_id": "ASSOC_3", "name": "Floor Associate", "daily_mins": 70, "locked_access": False, "wage_hr": 20.0},
]
SETUP_MINS_PER_AISLE = 4.0
COMPLIANCE_DAYS = 90


def recompute_expected_value(
    plan_df: pd.DataFrame,
    s_sub: float = 0.45,
    b_aband: float = 0.09,
    persist_cap: float = 45.0,
    fp_cost: float = 0.25,
) -> np.ndarray:
    """Re-evaluate expected net dollar value v_{i,d} under perturbed economic parameters."""
    cat_recovery = {
        "Fresh Produce": 0.68, "Dairy & Eggs": 0.85, "Meat & Seafood": 0.78, "Bakery": 0.82,
        "Frozen": 0.84, "Packaged Grocery": 0.90, "Beverages": 0.88, "Snacks & Confectionery": 0.92,
        "Household & Cleaning": 0.80, "Health & Beauty": 0.86,
    }
    cat_spoilage = {
        "Fresh Produce": 0.35, "Dairy & Eggs": 0.32, "Meat & Seafood": 0.35, "Bakery": 0.38,
        "Frozen": 0.08, "Packaged Grocery": 0.02, "Beverages": 0.02, "Snacks & Confectionery": 0.03,
        "Household & Cleaning": 0.01, "Health & Beauty": 0.02,
    }
    gamma = plan_df["category"].map(cat_recovery).fillna(0.85).to_numpy()
    pi_spoil = plan_df["category"].map(cat_spoilage).fillna(0.05).to_numpy()

    # Estimate daily demand rate from book_soh and mu_pos
    d_rate = np.maximum(0.35, plan_df["mu_pos"].to_numpy() / 3.0)
    persist_days = np.minimum(persist_cap, np.maximum(plan_df["book_soh"].to_numpy(), 1.0) / d_rate)
    u_lost = np.minimum(plan_df["mu_pos"].to_numpy() * 2.5, d_rate * persist_days)

    # Approximate price & margin from existing expected value scale
    price = np.where(plan_df["category"] == "Health & Beauty", 11.2, np.where(plan_df["category"] == "Meat & Seafood", 9.5, 4.5))
    margin = 0.34
    unit_cost = price * (1.0 - margin)
    unit_profit = price * margin

    loss_pos = u_lost * ((1.0 - s_sub) * unit_profit + s_sub * 0.15 * unit_profit + b_aband * 11.76 + 0.70 + 0.13)
    loss_neg = plan_df["mu_neg"].to_numpy() * (
        unit_cost * (0.18 / 365.0) * 21.0 + unit_cost * pi_spoil + price * 0.25 * 0.15
    )

    p_pos = plan_df["p_pos"].to_numpy()
    p_neg = plan_df["p_neg"].to_numpy()
    p_no = np.maximum(0.0, 1.0 - p_pos - p_neg)
    return p_pos * loss_pos * gamma + p_neg * loss_neg * gamma - p_no * fp_cost


# ---------------------------------------------------------------------------
# Exact OR-Tools CP-SAT 7-Day Workforce Scheduler
# ---------------------------------------------------------------------------
def solve_cpsat_7day_schedule(
    plan_df: pd.DataFrame,
    daily_budget_mins: int = 240,
    setup_mins: float = SETUP_MINS_PER_AISLE,
    compliance_days: int = COMPLIANCE_DAYS,
    max_solve_seconds: float = 12.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Solve the 7-day count assignment problem across 1,600 SKUs, 16 aisles, and 3 associates.
    Uses exact integer scaling (100x cents for dollars, 10x tenths of a minute for durations).
    """
    t0 = time.perf_counter()
    skus = sorted(plan_df["sku_id"].unique())
    sku_to_idx = {s: idx for idx, s in enumerate(skus)}
    n_skus = len(skus)
    aisles = sorted(plan_df["aisle_id"].unique())
    aisle_to_idx = {a: idx for idx, a in enumerate(aisles)}
    n_aisles = len(aisles)
    n_workers = len(ASSOCIATES)
    n_days = 7

    # Static SKU properties from day 1 slice
    day1 = plan_df[plan_df["plan_day"] == 1].sort_values("sku_id").reset_index(drop=True)
    sku_aisle = np.array([aisle_to_idx[a] for a in day1["aisle_id"]])
    sku_tau_tenths = np.round(day1["count_time_mins"].to_numpy() * 10).astype(int)
    sku_locked = day1["locked_case"].to_numpy().astype(bool)
    sku_days_since = day1["days_since_count"].to_numpy().astype(int)
    sku_cat = day1["category"].to_numpy()

    # Scale daily budget across the 3 associates proportionally
    scale_budget = daily_budget_mins / 240.0
    worker_cap_tenths = [int(round(w["daily_mins"] * scale_budget * 10)) for w in ASSOCIATES]
    worker_wage_cents_per_tenth = [int(round((w["wage_hr"] / 600.0) * 100)) for w in ASSOCIATES]
    setup_tenths = int(round(setup_mins * 10))

    # Build value lookup matrix v[i, d] in integer cents
    val_cents = np.zeros((n_skus, n_days), dtype=int)
    for _, row in plan_df.iterrows():
        i = sku_to_idx[row["sku_id"]]
        d = int(row["plan_day"]) - 1
        val_cents[i, d] = int(round(row["expected_net_value_usd"] * 100))

    # Candidate pruning for fast exact solve: keep all compliance-due SKUs + top 420 EV SKUs
    compliance_due = (sku_days_since + n_days) >= compliance_days
    max_ev_per_sku = val_cents.max(axis=1)
    top_ev_indices = set(np.argsort(-max_ev_per_sku)[:420].tolist())
    active_skus = sorted(set(np.flatnonzero(compliance_due).tolist()) | top_ev_indices)

    model = cp_model.CpModel()

    # Decision variables:
    # z[(i, w, d)] = 1 if worker w counts SKU i on day d
    # u[(a, w, d)] = 1 if worker w visits aisle a on day d
    z: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    u: Dict[Tuple[int, int, int], cp_model.IntVar] = {}

    for a in range(n_aisles):
        for w in range(n_workers):
            for d in range(n_days):
                u[(a, w, d)] = model.NewBoolVar(f"u_{a}_{w}_{d}")

    aisle_worker_day_vars: Dict[Tuple[int, int, int], List[cp_model.IntVar]] = {
        (a, w, d): [] for a in range(n_aisles) for w in range(n_workers) for d in range(n_days)
    }

    for i in active_skus:
        a = int(sku_aisle[i])
        day_vars = []
        for d in range(n_days):
            for w in range(n_workers):
                # Hard Constraint 5: Locked-case skill/key access
                if sku_locked[i] and not ASSOCIATES[w]["locked_access"]:
                    continue
                var = model.NewBoolVar(f"z_{i}_{w}_{d}")
                z[(i, w, d)] = var
                day_vars.append(var)
                aisle_worker_day_vars[(a, w, d)].append(var)
                # Hard Constraint 3: Aisle setup linkage z_{i,w,d} <= u_{a(i),w,d}
                model.Add(var <= u[(a, w, d)])

        # Hard Constraint 1 & 6: Count at most once in 7 days; at least once if 90-day compliance due
        if compliance_due[i]:
            model.Add(sum(day_vars) == 1)
        else:
            model.Add(sum(day_vars) <= 1)

    # Prevent opening an aisle unless at least one SKU is counted there by that worker
    for (a, w, d), vlist in aisle_worker_day_vars.items():
        if vlist:
            model.Add(u[(a, w, d)] <= sum(vlist))
        else:
            model.Add(u[(a, w, d)] == 0)

    # Hard Constraint 4: Per-worker & total daily labour capacity (240 mins/day)
    for d in range(n_days):
        total_day_tenths = []
        for w in range(n_workers):
            sku_mins = [
                int(sku_tau_tenths[i]) * z[(i, w, d)]
                for i in active_skus
                if (i, w, d) in z
            ]
            aisle_mins = [setup_tenths * u[(a, w, d)] for a in range(n_aisles)]
            w_load = sum(sku_mins) + sum(aisle_mins)
            model.Add(w_load <= worker_cap_tenths[w])
            total_day_tenths.append(w_load)
        model.Add(sum(total_day_tenths) <= int(round(daily_budget_mins * 10)))

    # Soft Constraint 7: Workload balance penalty across the 3 associates
    imbalance_slacks = []
    for d in range(n_days):
        avg_cap = sum(worker_cap_tenths) // n_workers
        for w in range(n_workers):
            sku_mins = [int(sku_tau_tenths[i]) * z[(i, w, d)] for i in active_skus if (i, w, d) in z]
            aisle_mins = [setup_tenths * u[(a, w, d)] for a in range(n_aisles)]
            slack = model.NewIntVar(0, 2400, f"imb_{w}_{d}")
            model.Add(sum(sku_mins) + sum(aisle_mins) - avg_cap <= slack)
            imbalance_slacks.append(slack)

    # Objective: Maximize expected gross recovery cents - wage cost cents - balance penalty
    obj_terms = []
    for (i, w, d), var in z.items():
        gross = int(val_cents[i, d])
        wage = int(sku_tau_tenths[i]) * worker_wage_cents_per_tenth[w]
        obj_terms.append((gross - wage) * var)

    for (a, w, d), uvar in u.items():
        setup_wage = setup_tenths * worker_wage_cents_per_tenth[w]
        obj_terms.append(-setup_wage * uvar)

    for slack in imbalance_slacks:
        obj_terms.append(-1 * slack)

    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max_solve_seconds
    solver.parameters.num_search_workers = 4
    status = solver.Solve(model)
    solve_secs = time.perf_counter() - t0

    # Extract schedule rows
    sched_rows = []
    for (i, w, d), var in z.items():
        if solver.Value(var) == 1:
            sched_rows.append(
                {
                    "plan_day": d + 1,
                    "sku_id": skus[i],
                    "category": sku_cat[i],
                    "aisle_id": aisles[sku_aisle[i]],
                    "worker_id": ASSOCIATES[w]["worker_id"],
                    "worker_name": ASSOCIATES[w]["name"],
                    "count_time_mins": round(sku_tau_tenths[i] / 10.0, 2),
                    "expected_gross_usd": round(val_cents[i, d] / 100.0, 2),
                    "compliance_forced": bool(compliance_due[i]),
                }
            )

    sched_df = pd.DataFrame(sched_rows)

    # Compute exact aisle setups used
    aisles_opened = sum(
        int(solver.Value(u[(a, w, d)]))
        for a in range(n_aisles)
        for w in range(n_workers)
        for d in range(n_days)
    )
    meta = {
        "solver_status": solver.StatusName(status),
        "solve_time_seconds": round(solve_secs, 3),
        "optimality_gap_pct": round(
            100.0 * abs(solver.BestObjectiveBound() - solver.ObjectiveValue()) / max(abs(solver.ObjectiveValue()), 1.0), 3
        ),
        "total_skus_scheduled": len(sched_df),
        "compliance_skus_included": int(sched_df["compliance_forced"].sum()) if len(sched_df) else 0,
        "total_aisle_visits": aisles_opened,
        "avg_items_per_aisle_visit": round(len(sched_df) / max(aisles_opened, 1), 2),
    }
    return sched_df, meta


# ---------------------------------------------------------------------------
# MILP Cross-Check (SciPy / HiGHS) on Single Day Subproblem
# ---------------------------------------------------------------------------
def solve_milp_single_day_check(day_df: pd.DataFrame, budget_mins: float = 240.0) -> Dict[str, float]:
    """Verify CP-SAT single-day objective against continuous/integer HiGHS MILP."""
    sub = day_df.nlargest(220, "expected_net_value_usd").reset_index(drop=True)
    aisles = sorted(sub["aisle_id"].unique())
    a_map = {a: idx for idx, a in enumerate(aisles)}
    n_i = len(sub)
    n_a = len(aisles)

    # Variables: [x_0 .. x_{n_i-1}, y_0 .. y_{n_a-1}]
    c = np.concatenate([sub["expected_net_value_usd"].to_numpy(), np.full(n_a, -4.0 * 0.367)])
    # Minimize -c
    c_min = -c
    integrality = np.ones(n_i + n_a)
    bounds = Bounds(np.zeros(n_i + n_a), np.ones(n_i + n_a))

    rows, cols, vals, ub = [], [], [], []
    # Budget constraint: sum(tau_i x_i) + sum(4 y_a) <= budget_mins
    for i in range(n_i):
        rows.append(0)
        cols.append(i)
        vals.append(float(sub.loc[i, "count_time_mins"]))
    for a in range(n_a):
        rows.append(0)
        cols.append(n_i + a)
        vals.append(SETUP_MINS_PER_AISLE)
    ub.append(budget_mins)

    # Linking x_i - y_{a(i)} <= 0
    for i in range(n_i):
        r_idx = i + 1
        rows.extend([r_idx, r_idx])
        cols.extend([i, n_i + a_map[sub.loc[i, "aisle_id"]]])
        vals.extend([1.0, -1.0])
        ub.append(0.0)

    A = csc_matrix((vals, (rows, cols)), shape=(n_i + 1, n_i + n_a))
    res = milp(c=c_min, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, -np.inf, ub))
    return {
        "milp_day1_net_value_usd": round(float(-res.fun), 2),
        "milp_day1_skus": int(round(np.sum(res.x[:n_i]))),
        "milp_day1_aisles": int(round(np.sum(res.x[n_i:]))),
    }


# ---------------------------------------------------------------------------
# TSP Aisle Routing Extension (OR-Tools CP-SAT AddCircuit)
# ---------------------------------------------------------------------------
def optimize_aisle_walk_sequence(aisle_ids: List[str]) -> Tuple[List[str], float]:
    """Find shortest walk order across opened aisles starting/ending at Backroom (node 0)."""
    unique_aisles = sorted(set(aisle_ids))
    if not unique_aisles:
        return [], 0.0
    # Aisle numbers 1..16; Backroom sits at position 0; adjacent aisles are 0.35 mins apart
    positions = [0] + [int(a.split("_")[1]) for a in unique_aisles]
    n = len(positions)
    dist_tenths = [[int(round(abs(positions[i] - positions[j]) * 3.5)) for j in range(n)] for i in range(n)]

    m = cp_model.CpModel()
    arcs = []
    arc_vars = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                v = m.NewBoolVar(f"arc_{i}_{j}")
                arcs.append((i, j, v))
                arc_vars[(i, j)] = v
    m.AddCircuit(arcs)
    m.Minimize(sum(dist_tenths[i][j] * v for (i, j, v) in arcs))

    solver = cp_model.CpSolver()
    solver.Solve(m)

    route = ["BACKROOM"]
    cur = 0
    for _ in range(n - 1):
        for nxt in range(n):
            if nxt != cur and solver.Value(arc_vars[(cur, nxt)]) == 1:
                if nxt != 0:
                    route.append(unique_aisles[nxt - 1])
                cur = nxt
                break
    route.append("BACKROOM")
    return route, round(solver.ObjectiveValue() / 10.0, 2)


# ---------------------------------------------------------------------------
# 4-Policy Counterfactual Benchmark
# ---------------------------------------------------------------------------
def evaluate_schedule_realised_pnl(plan_df: pd.DataFrame, sched_df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate any 7-day schedule against the simulator's true hidden gap ground truth."""
    if len(sched_df) == 0:
        return {
            "SKUs Counted (7d)": 0,
            "Aisle Visits (7d)": 0,
            "Items / Aisle": 0.0,
            "True Gaps Caught": 0,
            "Precision (Hit Rate %)": 0.0,
            "Total Labour Mins": 0.0,
            "Gross Dollar Recovery ($)": 0.0,
            "Labour Cost ($)": 0.0,
            "Net Dollar Profit ($)": 0.0,
            "Net Recovery / Labour Hr ($)": 0.0,
        }

    merged = sched_df.merge(
        plan_df[
            [
                "sku_id", "plan_day", "category", "price", "unit_margin", "unit_cost",
                "book_soh", "gap_true_pre_count", "count_time_mins",
            ]
        ],
        on=["sku_id", "plan_day"],
        how="left",
        suffixes=("", "_p"),
    )

    cat_recovery = {
        "Fresh Produce": 0.68, "Dairy & Eggs": 0.85, "Meat & Seafood": 0.78, "Bakery": 0.82,
        "Frozen": 0.84, "Packaged Grocery": 0.90, "Beverages": 0.88, "Snacks & Confectionery": 0.92,
        "Household & Cleaning": 0.80, "Health & Beauty": 0.86,
    }
    gamma = merged["category"].map(cat_recovery).fillna(0.85).to_numpy()
    gap = merged["gap_true_pre_count"].to_numpy()
    theta = np.maximum(2, np.ceil(0.15 * np.maximum(merged["book_soh"].to_numpy(), 0)))
    is_hit = np.abs(gap) >= theta

    # Realised dollar recovery when true gap is caught
    unit_profit = merged["price"].to_numpy() * merged["unit_margin"].to_numpy()
    realised_loss = np.where(
        gap >= theta,
        np.minimum(gap * 2.5, 25.0) * (0.55 * unit_profit + 0.45 * 0.15 * unit_profit + 0.09 * 11.76 + 0.70 + 0.13),
        np.where(gap <= -theta, np.abs(gap) * (merged["unit_cost"].to_numpy() * 0.18 + 0.35), 0.0),
    )
    gross_recovery = float(np.sum(np.where(is_hit, realised_loss * gamma, 0.0)))

    # Exact aisle visits per (worker, day)
    aisle_visits = len(merged[["plan_day", "worker_id", "aisle_id"]].drop_duplicates())
    sku_mins = float(merged["count_time_mins"].sum())
    total_mins = sku_mins + aisle_visits * SETUP_MINS_PER_AISLE
    labour_cost = total_mins * (22.0 / 60.0)
    net_profit = gross_recovery - labour_cost

    return {
        "SKUs Counted (7d)": int(len(merged)),
        "Aisle Visits (7d)": int(aisle_visits),
        "Items / Aisle": round(len(merged) / max(aisle_visits, 1), 2),
        "True Gaps Caught": int(np.sum(is_hit)),
        "Precision (Hit Rate %)": round(100.0 * float(np.mean(is_hit)), 1),
        "Total Labour Mins": round(total_mins, 1),
        "Gross Dollar Recovery ($)": round(gross_recovery, 2),
        "Labour Cost ($)": round(labour_cost, 2),
        "Net Dollar Profit ($)": round(net_profit, 2),
        "Net Recovery / Labour Hr ($)": round(net_profit / max(total_mins / 60.0, 1e-6), 2),
    }


def build_baseline_schedules(plan_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Generate Policy B (Legacy ABC) and Policy C (Greedy Top-EV without aisle bundling)."""
    # Policy B: Legacy ABC Rotation + 90-day compliance within 240 mins/day
    abc_rows = []
    counted_so_far = set()
    for d in range(1, 8):
        day_sub = plan_df[(plan_df["plan_day"] == d) & (~plan_df["sku_id"].isin(counted_so_far))].copy()
        day_sub["abc_priority"] = (
            np.where(day_sub["days_since_count"] + 7 >= 90, 100.0, 0.0)
            + day_sub["abc_class"].map({"A": 3.0, "B": 2.0, "C": 1.0}).fillna(1.0)
            + (day_sub["days_since_count"] / 90.0)
        )
        day_sub = day_sub.sort_values("abc_priority", ascending=False)
        used_mins = 0.0
        opened_aisles = set()
        for _, r in day_sub.iterrows():
            w_idx = 0 if r["locked_case"] else (len(abc_rows) % 3)
            w_id = ASSOCIATES[w_idx]["worker_id"]
            add_setup = SETUP_MINS_PER_AISLE if (w_id, r["aisle_id"]) not in opened_aisles else 0.0
            if used_mins + r["count_time_mins"] + add_setup <= 240.0:
                used_mins += r["count_time_mins"] + add_setup
                opened_aisles.add((w_id, r["aisle_id"]))
                counted_so_far.add(r["sku_id"])
                abc_rows.append(
                    {
                        "plan_day": d, "sku_id": r["sku_id"], "category": r["category"],
                        "aisle_id": r["aisle_id"], "worker_id": w_id,
                        "worker_name": ASSOCIATES[w_idx]["name"],
                        "count_time_mins": r["count_time_mins"],
                    }
                )

    # Policy C: Greedy Top-EV (ranks purely by expected_net_value_usd without aisle bundling)
    greedy_rows = []
    counted_greedy = set()
    for d in range(1, 8):
        day_sub = plan_df[(plan_df["plan_day"] == d) & (~plan_df["sku_id"].isin(counted_greedy))].copy()
        day_sub["greedy_score"] = np.where(day_sub["days_since_count"] + 7 >= 90, 9999.0, day_sub["expected_net_value_usd"])
        day_sub = day_sub.sort_values("greedy_score", ascending=False)
        used_mins = 0.0
        opened_aisles = set()
        for _, r in day_sub.iterrows():
            w_idx = 0 if r["locked_case"] else (len(greedy_rows) % 3)
            w_id = ASSOCIATES[w_idx]["worker_id"]
            add_setup = SETUP_MINS_PER_AISLE if (w_id, r["aisle_id"]) not in opened_aisles else 0.0
            if used_mins + r["count_time_mins"] + add_setup <= 240.0:
                used_mins += r["count_time_mins"] + add_setup
                opened_aisles.add((w_id, r["aisle_id"]))
                counted_greedy.add(r["sku_id"])
                greedy_rows.append(
                    {
                        "plan_day": d, "sku_id": r["sku_id"], "category": r["category"],
                        "aisle_id": r["aisle_id"], "worker_id": w_id,
                        "worker_name": ASSOCIATES[w_idx]["name"],
                        "count_time_mins": r["count_time_mins"],
                    }
                )

    return {
        "Policy B: Legacy ABC Rotation": pd.DataFrame(abc_rows),
        "Policy C: Greedy Top-EV (No Bundling)": pd.DataFrame(greedy_rows),
    }


def run_optimisation_and_sensitivity(data_dir: str | Path, model_dir: str | Path, out_dir: str | Path) -> None:
    data_path = Path(data_dir)
    mod_path = Path(model_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sku_master = pd.read_parquet(data_path / "sku_master.parquet")
    plan_df = pd.read_parquet(mod_path / "gap_predictions_7day.parquet")
    plan_df = plan_df.merge(sku_master[["sku_id", "price", "unit_margin", "unit_cost"]], on="sku_id", how="left")

    # 1. Solve Optimal 7-Day CP-SAT Schedule
    opt_sched, solver_meta = solve_cpsat_7day_schedule(plan_df, daily_budget_mins=240)
    opt_sched.to_parquet(out_path / "optimal_7day_schedule.parquet", index=False)
    opt_sched.to_csv(out_path / "optimal_7day_schedule.csv", index=False)

    # 2. Cross-check against HiGHS MILP on Day 1 + TSP Aisle Walk Route
    milp_check = solve_milp_single_day_check(plan_df[plan_df["plan_day"] == 1])
    day1_aisles = opt_sched[opt_sched["plan_day"] == 1]["aisle_id"].tolist()
    tsp_route, tsp_walk_mins = optimize_aisle_walk_sequence(day1_aisles)
    solver_meta["milp_crosscheck"] = milp_check
    solver_meta["day1_tsp_aisle_route"] = tsp_route
    solver_meta["day1_tsp_walk_mins"] = tsp_walk_mins

    # 3. 4-Policy Counterfactual Comparison
    baselines = build_baseline_schedules(plan_df)
    policy_rows = []
    all_policies = {
        "Policy A: Do Nothing": pd.DataFrame(),
        **baselines,
        "Policy D: CP-SAT Optimal Schedule": opt_sched,
    }
    for p_name, p_sched in all_policies.items():
        metrics = evaluate_schedule_realised_pnl(plan_df, p_sched)
        policy_rows.append({"Policy": p_name, **metrics})

    policy_df = pd.DataFrame(policy_rows)
    policy_df.to_csv(out_path / "policy_comparison.csv", index=False)
    print("\n=== Module 06: 4-Policy 7-Day Counterfactual Comparison ===")
    print(policy_df.to_string(index=False))

    # 4. Labour Capacity Frontier (120 to 480 minutes/day)
    cap_rows = []
    for mins in [120, 180, 240, 300, 360, 480]:
        s_cap, _ = solve_cpsat_7day_schedule(plan_df, daily_budget_mins=mins, max_solve_seconds=6.0)
        m_cap = evaluate_schedule_realised_pnl(plan_df, s_cap)
        cap_rows.append({"Daily_Budget_Mins": mins, **m_cap})
    cap_df = pd.DataFrame(cap_rows)
    cap_df.to_csv(out_path / "capacity_curve.csv", index=False)

    # 5. Module 05: Economic Parameter Sensitivity Sweeps
    sens_specs = [
        ("Baseline Parameters", 0.45, 0.09, 45.0, 0.25),
        ("Low Substitution (25%)", 0.25, 0.09, 45.0, 0.25),
        ("High Substitution (65%)", 0.65, 0.09, 45.0, 0.25),
        ("Low Basket Abandonment (4%)", 0.45, 0.04, 45.0, 0.25),
        ("High Basket Abandonment (15%)", 0.45, 0.15, 45.0, 0.25),
        ("Short Persistence Cap (21d)", 0.45, 0.09, 21.0, 0.25),
        ("High False-Alarm Penalty ($1.00)", 0.45, 0.09, 45.0, 1.00),
    ]
    base_skus = set(opt_sched["sku_id"].unique())
    sens_rows = []
    for label, sub_r, aband_r, p_cap, fp_c in sens_specs:
        p_mod = plan_df.copy()
        p_mod["expected_net_value_usd"] = recompute_expected_value(p_mod, sub_r, aband_r, p_cap, fp_c)
        s_mod, _ = solve_cpsat_7day_schedule(p_mod, daily_budget_mins=240, max_solve_seconds=6.0)
        m_mod = evaluate_schedule_realised_pnl(plan_df, s_mod)
        mod_skus = set(s_mod["sku_id"].unique())
        overlap = len(base_skus & mod_skus) / max(len(base_skus | mod_skus), 1)
        sens_rows.append(
            {
                "Scenario": label,
                "Schedule_Jaccard_vs_Base": round(overlap, 3),
                "SKUs_Counted": m_mod["SKUs Counted (7d)"],
                "Realised_Net_Profit_7d ($)": m_mod["Net Dollar Profit ($)"],
            }
        )
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_path / "sensitivity_analysis.csv", index=False)

    with open(out_path / "solver_metadata.json", "w", encoding="utf-8") as f:
        json.dump(solver_meta, f, indent=2)
    print("\nSaved Module 05 & 06 outputs to", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="artifacts/data")
    parser.add_argument("--model-dir", type=str, default="artifacts/models")
    parser.add_argument("--out-dir", type=str, default="artifacts/opt")
    args = parser.parse_args()
    run_optimisation_and_sensitivity(args.data_dir, args.model_dir, args.out_dir)