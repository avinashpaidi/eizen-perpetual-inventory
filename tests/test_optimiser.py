import pandas as pd
import pytest

from src.opt.workforce_scheduler import (
    ASSOCIATES,
    SETUP_MINS_PER_AISLE,
    build_baseline_schedules,
    evaluate_schedule_realised_pnl,
    solve_cpsat_7day_schedule,
)


def _make_synthetic_plan() -> pd.DataFrame:
    rows = []
    for d in range(1, 8):
        for i in range(1, 41):
            aisle = f"AISLE_{(i % 4) + 1:02d}"
            locked = (i % 10 == 0)
            due = 86 if i <= 3 else 20
            ev = 18.0 if i <= 12 else 2.5
            gap = 6 if i <= 12 else 0
            rows.append(
                {
                    "sku_id": f"SKU_{i:04d}",
                    "category": "Health & Beauty" if locked else "Packaged Grocery",
                    "aisle_id": aisle,
                    "abc_class": "A" if i <= 10 else "C",
                    "locked_case": locked,
                    "count_time_mins": 1.5,
                    "days_since_count": due,
                    "book_soh": 12,
                    "true_shelf_on_hand": 12 - gap,
                    "gap_true_pre_count": gap,
                    "plan_day": d,
                    "day_idx": 719 + d,
                    "p_pos": 0.65 if gap > 0 else 0.05,
                    "p_neg": 0.02,
                    "mu_pos": 5.0,
                    "mu_neg": 2.0,
                    "expected_net_value_usd": ev,
                    "price": 9.0,
                    "unit_margin": 0.35,
                    "unit_cost": 5.85,
                }
            )
    return pd.DataFrame(rows)


def test_cpsat_obeys_daily_budget_and_aisle_setup():
    plan_df = _make_synthetic_plan()
    sched, meta = solve_cpsat_7day_schedule(plan_df, daily_budget_mins=60, max_solve_seconds=4.0)
    assert len(sched) > 0
    for d, grp in sched.groupby("plan_day"):
        aisle_visits = len(grp[["worker_id", "aisle_id"]].drop_duplicates())
        total_mins = grp["count_time_mins"].sum() + aisle_visits * SETUP_MINS_PER_AISLE
        assert total_mins <= 60.0 + 1e-6, f"Day {d} exceeded 60-min budget: {total_mins}"


def test_cpsat_enforces_locked_case_skills():
    plan_df = _make_synthetic_plan()
    sched, _ = solve_cpsat_7day_schedule(plan_df, daily_budget_mins=240, max_solve_seconds=4.0)
    locked_skus = set(plan_df[plan_df["locked_case"]]["sku_id"])
    assigned_locked = sched[sched["sku_id"].isin(locked_skus)]
    unauthorized = {w["worker_id"] for w in ASSOCIATES if not w["locked_access"]}
    assert not any(assigned_locked["worker_id"].isin(unauthorized))


def test_cpsat_enforces_90_day_compliance():
    plan_df = _make_synthetic_plan()
    sched, _ = solve_cpsat_7day_schedule(plan_df, daily_budget_mins=240, max_solve_seconds=4.0)
    due_skus = set(plan_df[plan_df["days_since_count"] + 7 >= 90]["sku_id"])
    scheduled_skus = set(sched["sku_id"])
    assert due_skus.issubset(scheduled_skus)
    # Each SKU counted at most once over the 7-day horizon
    assert sched["sku_id"].value_counts().max() == 1


def test_cpsat_beats_greedy_on_aisle_bundling_and_pnl():
    plan_df = _make_synthetic_plan()
    opt_sched, _ = solve_cpsat_7day_schedule(plan_df, daily_budget_mins=90, max_solve_seconds=4.0)
    greedy_sched = build_baseline_schedules(plan_df)["Policy C: Greedy Top-EV (No Bundling)"]

    opt_pnl = evaluate_schedule_realised_pnl(plan_df, opt_sched)
    greedy_pnl = evaluate_schedule_realised_pnl(plan_df, greedy_sched)
    assert opt_pnl["Net Dollar Profit ($)"] >= greedy_pnl["Net Dollar Profit ($)"]