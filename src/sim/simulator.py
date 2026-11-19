"""
Perpetual Inventory Simulator (Module 01)
Generates a 1,600-SKU x 730-day panel for STORE_0001 across 10 categories,
combining realistic demand (from M5/Favorita or calibrated intermittent generator)
with 8 unobserved inventory discrepancy mechanisms, censored POS sales,
and Missing-Not-At-Random (MNAR) legacy ABC cycle-count labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import yaml


CATEGORY_SPECS = [
    # (name, n_skus, base_price, margin, count_mins, locked, theft_p, misscan_p, recv_p, spoil_p, misplace_p, ret_p, pick_p, dsd_p, intermittent_share)
    ("Fresh Produce", 120, 3.20, 0.42, 1.8, False, 0.002, 0.028, 0.012, 0.045, 0.006, 0.004, 0.010, 0.000, 0.15),
    ("Dairy & Eggs", 90, 4.10, 0.30, 1.2, False, 0.002, 0.004, 0.015, 0.030, 0.005, 0.003, 0.008, 0.005, 0.10),
    ("Meat & Seafood", 110, 9.50, 0.34, 2.5, False, 0.006, 0.018, 0.014, 0.035, 0.005, 0.003, 0.009, 0.000, 0.25),
    ("Bakery", 70, 3.80, 0.45, 1.5, False, 0.002, 0.008, 0.008, 0.040, 0.004, 0.002, 0.006, 0.018, 0.20),
    ("Frozen", 150, 5.40, 0.32, 2.0, False, 0.003, 0.003, 0.012, 0.006, 0.008, 0.003, 0.010, 0.000, 0.45),
    ("Packaged Grocery", 400, 3.60, 0.26, 1.1, False, 0.002, 0.004, 0.014, 0.002, 0.012, 0.005, 0.012, 0.004, 0.65),
    ("Beverages", 180, 4.90, 0.28, 1.4, False, 0.003, 0.005, 0.015, 0.002, 0.010, 0.004, 0.009, 0.032, 0.35),
    ("Snacks & Confectionery", 160, 3.40, 0.35, 1.0, False, 0.012, 0.006, 0.010, 0.003, 0.014, 0.004, 0.008, 0.025, 0.40),
    ("Household & Cleaning", 140, 7.80, 0.29, 2.2, False, 0.004, 0.003, 0.016, 0.001, 0.022, 0.006, 0.011, 0.000, 0.60),
    ("Health & Beauty", 180, 11.20, 0.46, 2.8, True, 0.024, 0.003, 0.010, 0.002, 0.010, 0.007, 0.010, 0.000, 0.55),
]


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_sku_master(rng: np.random.Generator, n_aisles: int = 16) -> pd.DataFrame:
    """Create the 1,600-SKU catalog across all 10 store categories."""
    rows = []
    sku_idx = 1
    for cat_id, spec in enumerate(CATEGORY_SPECS):
        (
            cat_name, n_skus, base_price, margin, base_mins, is_locked,
            theft_p, misscan_p, recv_p, spoil_p, misplace_p, ret_p, pick_p, dsd_p, inter_share
        ) = spec

        # Assign 1-2 dedicated aisles per category
        aisle_pool = [(cat_id * 2) % n_aisles + 1, (cat_id * 2 + 1) % n_aisles + 1]

        for _ in range(n_skus):
            price = np.round(base_price * rng.lognormal(0.0, 0.35), 2)
            price = float(np.clip(price, 0.99, 34.99))
            unit_margin = float(np.clip(margin + rng.normal(0.0, 0.04), 0.18, 0.55))
            facings = int(rng.choice([1, 2, 3, 4], p=[0.45, 0.30, 0.15, 0.10]))
            has_backroom = bool(
                rng.random() < (0.55 if cat_name in {"Household & Cleaning", "Beverages", "Packaged Grocery"} else 0.25)
            )
            count_time = np.round(
                np.clip(base_mins + 0.18 * (facings - 1) + (0.65 if has_backroom else 0.0) + rng.normal(0.0, 0.15), 0.8, 3.5),
                2,
            )
            case_pack = int(rng.choice([6, 8, 12, 24], p=[0.25, 0.25, 0.35, 0.15]))
            is_intermittent = bool(rng.random() < inter_share)
            base_daily_demand = (
                float(rng.gamma(1.2, 0.35)) if is_intermittent else float(rng.gamma(2.5, 2.2))
            )
            # ABC class based on expected daily dollar sales
            dollar_vol = price * base_daily_demand
            abc_class = "A" if dollar_vol >= 25.0 else ("B" if dollar_vol >= 7.0 else "C")

            rows.append(
                {
                    "sku_id": f"SKU_{sku_idx:04d}",
                    "category": cat_name,
                    "aisle_id": f"AISLE_{int(rng.choice(aisle_pool)):02d}",
                    "price": price,
                    "unit_margin": np.round(unit_margin, 4),
                    "unit_cost": np.round(price * (1.0 - unit_margin), 2),
                    "facings": facings,
                    "has_backroom": has_backroom,
                    "count_time_mins": count_time,
                    "locked_case": bool(is_locked and (rng.random() < 0.45)),
                    "weight_based": cat_name in {"Fresh Produce", "Meat & Seafood"},
                    "dsd_flag": dsd_p > 0,
                    "case_pack": case_pack,
                    "abc_class": abc_class,
                    "base_daily_demand": np.round(base_daily_demand, 4),
                    "is_intermittent": is_intermittent,
                    "p_theft": theft_p,
                    "p_misscan": misscan_p,
                    "p_recv": recv_p,
                    "p_spoil": spoil_p,
                    "p_misplace": misplace_p,
                    "p_return": ret_p,
                    "p_pick": pick_p,
                    "p_dsd": dsd_p,
                }
            )
            sku_idx += 1

    return pd.DataFrame(rows)


def generate_demand_and_exogenous(
    sku_df: pd.DataFrame,
    n_days: int,
    rng: np.random.Generator,
    external_demand_path: Optional[str | Path] = None,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Generate true latent demand matrix (n_skus x n_days), daily store exogenous covariates,
    and promo/display indicator matrices.
    """
    n_skus = len(sku_df)
    days = np.arange(n_days)
    dow = days % 7  # 0=Mon .. 5=Sat, 6=Sun

    # Store-level calendar, weather, and staffing context
    dow_mult = np.array([0.88, 0.85, 0.90, 0.95, 1.12, 1.28, 1.15])[dow]
    seasonal_wave = 1.0 + 0.12 * np.sin(2.0 * np.pi * days / 365.0)
    temp_f = 68.0 + 18.0 * np.sin(2.0 * np.pi * (days - 90) / 365.0) + rng.normal(0, 4.5, size=n_days)
    heat_index = np.clip((temp_f - 75.0) / 25.0, 0.0, 1.5)

    store_cal = pd.DataFrame(
        {
            "day_idx": days,
            "date": pd.date_range("2024-01-01", periods=n_days, freq="D"),
            "dow": dow,
            "is_weekend": np.isin(dow, [5, 6]).astype(int),
            "temp_f": np.round(temp_f, 1),
            "heat_index": np.round(heat_index, 3),
            "store_traffic_idx": np.round(dow_mult * seasonal_wave * rng.normal(1.0, 0.04, size=n_days), 3),
        }
    )

    # Promo & display schedules (known future covariates)
    promo_prob = np.where(sku_df["is_intermittent"].values[:, None], 0.04, 0.11)
    promo_flag = (rng.random((n_skus, n_days)) < promo_prob).astype(int)
    display_flag = ((promo_flag == 1) & (rng.random((n_skus, n_days)) < 0.35)).astype(int)

    if external_demand_path and Path(external_demand_path).exists():
        ext = pd.read_csv(external_demand_path).values
        demand = np.zeros((n_skus, n_days), dtype=int)
        rows_to_copy = min(n_skus, ext.shape[0])
        cols_to_copy = min(n_days, ext.shape[1])
        demand[:rows_to_copy, :cols_to_copy] = np.maximum(0, ext[:rows_to_copy, :cols_to_copy].astype(int))
        return demand, store_cal, promo_flag, display_flag

    # Expected rate lambda_{i,t}
    base_mu = sku_df["base_daily_demand"].values[:, None]
    promo_lift = 1.0 + 0.55 * promo_flag + 0.25 * display_flag
    mu = base_mu * dow_mult[None, :] * seasonal_wave[None, :] * promo_lift

    # Overdispersed Negative Binomial counts via Gamma-Poisson mixture
    dispersion = np.where(sku_df["is_intermittent"].values[:, None], 0.65, 2.2)
    gamma_rate = rng.gamma(shape=dispersion, scale=mu / dispersion)
    demand = rng.poisson(gamma_rate)

    # Extra structural zeros for lumpy/intermittent SKUs
    zero_hurdle = np.where(sku_df["is_intermittent"].values[:, None], 0.35, 0.03)
    demand = np.where(rng.random((n_skus, n_days)) < zero_hurdle, 0, demand)

    return demand.astype(int), store_cal, promo_flag, display_flag


def run_simulation(
    cfg: Dict[str, Any],
    external_demand_path: Optional[str | Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Execute full daily perpetual inventory simulation and return tables."""
    rng = np.random.default_rng(cfg["seed"])
    n_days = int(cfg["n_days"])
    mechs = cfg["mechanisms"]
    regimes = cfg["regimes"]

    sku_df = build_sku_master(rng, n_aisles=int(cfg["n_aisles"]))
    n_skus = len(sku_df)
    demand, store_cal, promo_flag, display_flag = generate_demand_and_exogenous(
        sku_df, n_days, rng, external_demand_path
    )
    heat_index = store_cal["heat_index"].values

    # Extract SKU arrays for fast vectorized daily stepping
    case_pack = sku_df["case_pack"].values
    base_mu = sku_df["base_daily_demand"].values
    is_hba = (sku_df["category"] == "Health & Beauty").values
    abc_class = sku_df["abc_class"].values

    p_theft = sku_df["p_theft"].values
    p_misscan = sku_df["p_misscan"].values
    p_recv = sku_df["p_recv"].values
    p_spoil = sku_df["p_spoil"].values
    p_misplace = sku_df["p_misplace"].values
    p_return = sku_df["p_return"].values
    p_pick = sku_df["p_pick"].values
    p_dsd = sku_df["p_dsd"].values

    # Initialize physical shelf stock, misplaced backroom stock, and book stock in sync
    init_stock = np.maximum(case_pack, np.ceil(base_mu * 7.0)).astype(int)
    true_shelf = init_stock.copy()
    misplaced_units = np.zeros(n_skus, dtype=int)  # Physically in store, missing from shelf
    book_soh = init_stock.copy()
    days_since_count = rng.integers(0, 60, size=n_skus)

    # Pre-allocate output arrays
    obs_sales_arr = np.zeros((n_skus, n_days), dtype=int)
    book_soh_arr = np.zeros((n_skus, n_days), dtype=int)
    true_shelf_arr = np.zeros((n_skus, n_days), dtype=int)
    misplaced_arr = np.zeros((n_skus, n_days), dtype=int)
    gap_total_arr = np.zeros((n_skus, n_days), dtype=int)
    receipts_book_arr = np.zeros((n_skus, n_days), dtype=int)
    counted_flag_arr = np.zeros((n_skus, n_days), dtype=int)
    observed_gap_label_arr = np.full((n_skus, n_days), np.nan)
    neg_on_hand_arr = np.zeros((n_skus, n_days), dtype=int)
    zero_balance_walk_arr = np.zeros((n_skus, n_days), dtype=int)

    # Legacy ABC count probabilities per day (A: ~30d, B: ~60d, C: ~90d compliance)
    legacy_daily_p = np.where(abc_class == "A", 0.032, np.where(abc_class == "B", 0.015, 0.005))

    for t in range(n_days):
        # Regime shift multipliers
        theft_mult = regimes["hba_shrink_multiplier"] if t >= regimes["hba_shrink_wave_day"] else 1.0
        recv_mult = regimes["receiving_error_multiplier"] if t >= regimes["receiving_process_change_day"] else 1.0

        # 1. Replenishment trigger based ONLY on Book SOH (not True Shelf!)
        reorder_point = np.maximum(2, np.ceil(base_mu * 3.5)).astype(int)
        order_triggered = (book_soh <= reorder_point) & ((t % 2) == 0)
        receipt_book = np.where(order_triggered, case_pack, 0)
        receipt_true = receipt_book.copy()

        # Mechanism 3: Receiving error (case vs each step change at deliveries)
        if mechs["receiving_error"]:
            recv_err_mask = order_triggered & (rng.random(n_skus) < (p_recv * recv_mult))
            delta_recv = np.where(
                rng.random(n_skus) < 0.6, -np.maximum(1, case_pack // 2), np.maximum(1, case_pack // 2)
            )
            receipt_true = np.maximum(0, receipt_true + np.where(recv_err_mask, delta_recv, 0))

        # Mechanism 8: Vendor DSD off-system receipts (physical stock arrives, book misses it -> G < 0)
        if mechs["dsd_off_system"]:
            dsd_mask = ((t % 3) == 1) & (rng.random(n_skus) < p_dsd)
            dsd_units = np.where(dsd_mask, np.maximum(2, case_pack // 2), 0)
            receipt_true += dsd_units

        true_shelf += receipt_true
        book_soh += receipt_book

        # 2. Consumer demand & Censored POS sales
        d_t = demand[:, t]
        s_obs = np.minimum(d_t, true_shelf)
        true_shelf -= s_obs
        book_soh -= s_obs

        # Mechanism 1: POS mis-scan / wrong PLU (+/- book error without matching physical change)
        if mechs["pos_misscan"]:
            misscan_mask = (s_obs > 0) & (rng.random(n_skus) < p_misscan)
            misscan_sign = np.where(rng.random(n_skus) < 0.55, 1, -1)
            book_soh += np.where(misscan_mask, misscan_sign * np.minimum(s_obs, 2), 0)

        # 3. Unobserved physical shrink & operational errors
        # Mechanism 2: Compound/bursty theft (3-8 units stolen at once -> G > 0)
        if mechs["theft_compound"]:
            eff_theft_p = p_theft * np.where(is_hba, theft_mult, 1.0)
            theft_mask = (true_shelf > 0) & (rng.random(n_skus) < eff_theft_p)
            burst_size = rng.integers(3, 9, size=n_skus)
            stolen = np.where(theft_mask, np.minimum(true_shelf, burst_size), 0)
            true_shelf -= stolen

        # Mechanism 4: Unrecorded spoilage / damage (weather-correlated -> G > 0)
        if mechs["spoilage_unrecorded"]:
            spoil_mask = (true_shelf > 0) & (rng.random(n_skus) < (p_spoil * (1.0 + 0.5 * heat_index[t])))
            spoiled = np.where(spoil_mask, np.minimum(true_shelf, rng.integers(1, 4, size=n_skus)), 0)
            true_shelf -= spoiled

        # Mechanism 5: Misplaced stock (moves from shelf to unlocated backroom; physically in store, shelf empty)
        if mechs["misplaced_stock"]:
            promo_boost = 1.0 + 1.5 * display_flag[:, t]
            misp_mask = (true_shelf > 1) & (rng.random(n_skus) < (p_misplace * promo_boost))
            moved = np.where(misp_mask, np.minimum(true_shelf, rng.integers(1, 5, size=n_skus)), 0)
            true_shelf -= moved
            misplaced_units += moved

        # Mechanism 6: Return processing errors (physical item returned to shelf, book not incremented -> G < 0)
        if mechs["return_error"]:
            ret_mask = rng.random(n_skus) < p_return
            true_shelf += np.where(ret_mask, 1, 0)

        # Mechanism 7: Transfer & e-commerce pick errors (+/-)
        if mechs["transfer_ecom_pick"]:
            pick_mask = (true_shelf > 0) & (rng.random(n_skus) < p_pick)
            pick_err = np.where(rng.random(n_skus) < 0.65, -1, 1)
            true_shelf = np.maximum(0, true_shelf + np.where(pick_mask, pick_err, 0))

        # 4. System exception events visible in observation layer
        neg_on_hand = (book_soh < 0).astype(int)
        book_soh = np.where(book_soh < 0, 0, book_soh)
        zbw = ((true_shelf == 0) & (book_soh > 3) & (rng.random(n_skus) < 0.03)).astype(int)

        # 5. Legacy MNAR cycle-count policy + 90-day compliance floor
        days_since_count += 1
        compliance_due = days_since_count >= int(cfg["compliance_days"])
        legacy_pick = rng.random(n_skus) < legacy_daily_p
        counted_today = compliance_due | legacy_pick

        # When counted, associate discovers gap and recovers 75% of misplaced backroom stock
        recovered_misplaced = np.where(counted_today, np.floor(0.75 * misplaced_units).astype(int), 0)
        true_shelf += recovered_misplaced
        misplaced_units -= recovered_misplaced
        observed_gap = np.where(counted_today, book_soh - true_shelf, np.nan)

        # Reset book SOH to true shelf on counted items
        book_soh = np.where(counted_today, true_shelf, book_soh)
        days_since_count = np.where(counted_today, 0, days_since_count)

        # Record daily step
        obs_sales_arr[:, t] = s_obs
        book_soh_arr[:, t] = book_soh
        true_shelf_arr[:, t] = true_shelf
        misplaced_arr[:, t] = misplaced_units
        gap_total_arr[:, t] = book_soh - true_shelf
        receipts_book_arr[:, t] = receipt_book
        counted_flag_arr[:, t] = counted_today.astype(int)
        observed_gap_label_arr[:, t] = observed_gap
        neg_on_hand_arr[:, t] = neg_on_hand
        zero_balance_walk_arr[:, t] = zbw

    # Flatten into long panel (1,600 * 730 = 1,168,000 rows)
    sku_idx_grid, day_idx_grid = np.meshgrid(np.arange(n_skus), np.arange(n_days), indexing="ij")
    panel = pd.DataFrame(
        {
            "sku_id": sku_df["sku_id"].values[sku_idx_grid.ravel()],
            "day_idx": day_idx_grid.ravel(),
            "demand_true": demand.ravel(),
            "sales_obs": obs_sales_arr.ravel(),
            "book_soh": book_soh_arr.ravel(),
            "true_shelf_on_hand": true_shelf_arr.ravel(),
            "misplaced_units": misplaced_arr.ravel(),
            "gap_true_pre_count": np.where(
                counted_flag_arr.ravel() == 1, observed_gap_label_arr.ravel(), gap_total_arr.ravel()
            ).astype(int),
            "receipts_book": receipts_book_arr.ravel(),
            "promo_flag": promo_flag.ravel(),
            "display_flag": display_flag.ravel(),
            "neg_on_hand_event": neg_on_hand_arr.ravel(),
            "zero_balance_walk": zero_balance_walk_arr.ravel(),
            "counted_flag": counted_flag_arr.ravel(),
            "observed_gap_label": observed_gap_label_arr.ravel(),
        }
    )

    return {"sku_master": sku_df, "store_calendar": store_cal, "panel": panel}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Perpetual Inventory Simulator")
    parser.add_argument("--config", type=str, default="config/sim_config.yaml")
    parser.add_argument("--out-dir", type=str, default="artifacts/data")
    parser.add_argument("--demand-csv", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tables = run_simulation(cfg, external_demand_path=args.demand_csv)

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tables["store_calendar"].attrs.clear()
    tables["sku_master"].to_parquet(out_path / "sku_master.parquet", index=False)
    tables["store_calendar"].to_parquet(out_path / "store_calendar.parquet", index=False)
    tables["panel"].to_parquet(out_path / "store_panel.parquet", index=False)

    inacc_rate = (tables["panel"]["gap_true_pre_count"].abs() >= 1).mean()
    print(f"Saved simulation artifacts to {out_path}. Overall record inaccuracy rate: {inacc_rate:.1%}")


if __name__ == "__main__":
    main()