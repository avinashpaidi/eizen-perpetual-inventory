"""
Module 03: Demand Forecasting Under Censoring
Compares Seasonal Naive, Moving Average / ETS-style smoothing, Croston/SBA,
Naive LightGBM (trained on raw censored sales), and Censoring-Aware LightGBM
(trained on uncensored days with quantile outputs P10, P50, P90).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def compute_adi_cv2(panel: pd.DataFrame, sku_master: pd.DataFrame) -> pd.DataFrame:
    """Classify each SKU into Syntetos-Boylan ADI / CV^2 intermittency quadrants."""
    records = []
    for sku_id, grp in panel.groupby("sku_id", sort=False):
        s = grp["sales_obs"].values
        nz = s[s > 0]
        if len(nz) <= 1:
            adi = float(len(s))
            cv2 = 0.0
        else:
            nz_idx = np.flatnonzero(s > 0)
            intervals = np.diff(nz_idx)
            adi = float(np.mean(intervals))
            cv2 = float((np.std(nz) / max(np.mean(nz), 1e-6)) ** 2)

        if adi < 1.32 and cv2 < 0.49:
            quad = "Smooth"
        elif adi >= 1.32 and cv2 < 0.49:
            quad = "Intermittent"
        elif adi < 1.32 and cv2 >= 0.49:
            quad = "Erratic"
        else:
            quad = "Lumpy"

        records.append({"sku_id": sku_id, "adi": round(adi, 3), "cv2": round(cv2, 3), "quadrant": quad})

    quad_df = pd.DataFrame(records)
    return sku_master.merge(quad_df, on="sku_id", how="left")


def build_leak_free_features(panel: pd.DataFrame, cal: pd.DataFrame, sku_meta: pd.DataFrame) -> pd.DataFrame:
    """
    Construct strictly point-in-time features at end of day t to predict day t+1.
    Audit rule: All rolling windows use shifted series (t, t-1, ...) so target y_{t+1} is never leaked.
    """
    df = panel.merge(cal[["day_idx", "dow", "is_weekend", "temp_f", "store_traffic_idx"]], on="day_idx", how="left")
    df = df.merge(
        sku_meta[["sku_id", "category", "price", "base_daily_demand", "is_intermittent", "quadrant"]],
        on="sku_id",
        how="left",
    )
    df = df.sort_values(["sku_id", "day_idx"]).reset_index(drop=True)

    # Known-future covariates for t+1 (promo and calendar are set ahead of time)
    g = df.groupby("sku_id", sort=False)
    df["promo_next"] = g["promo_flag"].shift(-1).fillna(0)
    df["display_next"] = g["display_flag"].shift(-1).fillna(0)
    df["dow_next"] = (df["day_idx"] + 1) % 7
    df["target_sales_next"] = g["sales_obs"].shift(-1)
    df["target_demand_true_next"] = g["demand_true"].shift(-1)

    # Suspected stockout censoring indicator at day t:
    # Either book_soh == 0, or sales_obs == 0 while book_soh > 0 for >=2 consecutive days
    is_zero = (df["sales_obs"] == 0).astype(int)
    zero_streak = is_zero.groupby(df["sku_id"]).transform(
        lambda s: s * (s.groupby((s != s.shift()).cumsum()).cumcount() + 1)
    )
    df["zero_streak"] = zero_streak
    df["likely_censored_today"] = (
        (df["book_soh"] == 0) | ((df["zero_streak"] >= 2) & (df["base_daily_demand"] > 0.8))
    ).astype(int)
    df["likely_censored_next"] = g["likely_censored_today"].shift(-1).fillna(0)

    # Strictly backward-looking rolling features (up to day t)
    df["sales_lag1"] = df["sales_obs"]
    df["sales_lag7"] = g["sales_obs"].shift(6).fillna(df["sales_obs"])
    df["roll_mean_7"] = g["sales_obs"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["roll_mean_28"] = g["sales_obs"].transform(lambda s: s.rolling(28, min_periods=1).mean())
    df["roll_std_28"] = g["sales_obs"].transform(lambda s: s.rolling(28, min_periods=1).std().fillna(0.0))

    # Censoring-adjusted rolling mean (ignores suspected stockout days)
    uncensored_sales = np.where(df["likely_censored_today"] == 1, np.nan, df["sales_obs"])
    df["uncensored_sales_tmp"] = uncensored_sales
    df["roll_uncensored_28"] = (
        df.groupby("sku_id")["uncensored_sales_tmp"]
        .transform(lambda s: s.rolling(28, min_periods=1).mean())
        .fillna(df["roll_mean_28"])
    )
    df.drop(columns=["uncensored_sales_tmp"], inplace=True)

    df["cat_code"] = df["category"].astype("category").cat.codes
    return df


def croston_sba_forecast(series: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    """Syntetos-Boylan Approximation (SBA) for intermittent demand series."""
    n = len(series)
    preds = np.zeros(n, dtype=float)
    z = max(float(series[0]), 0.1)
    p = 1.0
    q = 1
    for t in range(n):
        preds[t] = (1.0 - alpha / 2.0) * (z / max(p, 1.0))
        if series[t] > 0:
            z = alpha * series[t] + (1.0 - alpha) * z
            p = alpha * q + (1.0 - alpha) * p
            q = 1
        else:
            q += 1
    return preds


def run_demand_forecasting(data_dir: str | Path, out_dir: str | Path) -> None:
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sku_master = pd.read_parquet(data_path / "sku_master.parquet")
    cal = pd.read_parquet(data_path / "store_calendar.parquet")
    panel = pd.read_parquet(data_path / "store_panel.parquet")

    sku_meta = compute_adi_cv2(panel, sku_master)
    sku_meta.to_parquet(out_path / "sku_quadrants.parquet", index=False)

    df = build_leak_free_features(panel, cal, sku_meta)
    # Reset index after dropping last-day NaNs so positional indexing aligns 0..N-1
    valid = df.dropna(subset=["target_sales_next"]).reset_index(drop=True)

    # Rolling-origin split: Train days 28..549, Test days 550..728
    train_mask = (valid["day_idx"] >= 28) & (valid["day_idx"] < 550)
    test_mask = valid["day_idx"] >= 550

    feature_cols = [
        "cat_code", "price", "base_daily_demand", "is_intermittent",
        "dow_next", "is_weekend", "temp_f", "store_traffic_idx",
        "promo_next", "display_next", "book_soh", "zero_streak",
        "sales_lag1", "sales_lag7", "roll_mean_7", "roll_mean_28",
        "roll_std_28", "roll_uncensored_28",
    ]

    # 1. Baselines on Test Set
    test_df = valid[test_mask].copy()
    test_df["pred_seasonal_naive"] = test_df["sales_lag7"]
    test_df["pred_ets_smooth"] = 0.6 * test_df["roll_mean_7"] + 0.4 * test_df["roll_mean_28"]

    # Croston SBA computed per SKU
    sba_preds = np.zeros(len(valid), dtype=float)
    for _, grp in valid.groupby("sku_id", sort=False):
        idx = grp.index.to_numpy()
        sba_preds[idx] = croston_sba_forecast(grp["sales_obs"].values)
    valid["pred_croston_sba"] = sba_preds
    test_df["pred_croston_sba"] = valid.loc[test_mask, "pred_croston_sba"].values

    # 2. Naive LightGBM (trained on all days including stockout-censored zeros)
    X_train_all = valid.loc[train_mask, feature_cols]
    y_train_all = valid.loc[train_mask, "target_sales_next"]
    X_test = test_df[feature_cols]

    lgb_naive = lgb.LGBMRegressor(
        objective="poisson", n_estimators=180, learning_rate=0.06, num_leaves=31, random_state=42, verbose=-1
    )
    lgb_naive.fit(X_train_all, y_train_all)
    test_df["pred_lgb_naive"] = lgb_naive.predict(X_test)

    # 3. Censoring-Aware LightGBM (trained ONLY on uncensored periods, plus quantiles P10/P50/P90)
    uncensored_train_mask = train_mask & (valid["likely_censored_next"] == 0)
    X_train_unc = valid.loc[uncensored_train_mask, feature_cols]
    y_train_unc = valid.loc[uncensored_train_mask, "target_sales_next"]

    lgb_unc_mean = lgb.LGBMRegressor(
        objective="poisson", n_estimators=220, learning_rate=0.06, num_leaves=31, random_state=42, verbose=-1
    )
    lgb_unc_mean.fit(X_train_unc, y_train_unc)
    valid["demand_hat_uncensored"] = lgb_unc_mean.predict(valid[feature_cols])
    test_df["pred_lgb_uncensored"] = valid.loc[test_mask, "demand_hat_uncensored"].values

    for alpha, col_name in [(0.10, "pred_q10"), (0.50, "pred_q50"), (0.90, "pred_q90")]:
        q_model = lgb.LGBMRegressor(
            objective="quantile", alpha=alpha, n_estimators=150, learning_rate=0.06, num_leaves=31, random_state=42, verbose=-1
        )
        q_model.fit(X_train_unc, y_train_unc)
        valid[col_name] = np.maximum(0.0, q_model.predict(valid[feature_cols]))
        test_df[col_name] = valid.loc[test_mask, col_name].values

    # Evaluate against TRUE latent demand (proving censoring bias recovery)
    y_true = test_df["target_demand_true_next"].values
    gap_present = (test_df["gap_true_pre_count"] > 0).values

    leaderboard = []
    models = [
        ("Seasonal Naive (Lag-7)", "pred_seasonal_naive"),
        ("Exponential Moving Avg (ETS)", "pred_ets_smooth"),
        ("Croston SBA", "pred_croston_sba"),
        ("LightGBM (Naive Censored)", "pred_lgb_naive"),
        ("LightGBM (Censoring-Aware)", "pred_lgb_uncensored"),
    ]
    for name, col in models:
        pred = test_df[col].values
        mae_all = float(np.mean(np.abs(y_true - pred)))
        rmse_all = float(np.sqrt(np.mean((y_true - pred) ** 2)))
        bias_all = float(np.mean(pred - y_true))
        bias_during_gap = float(np.mean(pred[gap_present] - y_true[gap_present]))
        leaderboard.append(
            {
                "Model": name,
                "MAE (True Demand)": round(mae_all, 4),
                "RMSE (True Demand)": round(rmse_all, 4),
                "Mean Bias (All Days)": round(bias_all, 4),
                "Mean Bias (Phantom Gap Days)": round(bias_during_gap, 4),
            }
        )

    lb_df = pd.DataFrame(leaderboard)
    lb_df.to_csv(out_path / "forecast_leaderboard.csv", index=False)

    # Save full panel forecast features for Module 02 and Module 04
    keep_cols = [
        "sku_id", "day_idx", "quadrant", "zero_streak", "likely_censored_today",
        "demand_hat_uncensored", "pred_q10", "pred_q50", "pred_q90",
    ]
    valid[keep_cols].to_parquet(out_path / "demand_forecasts.parquet", index=False)
    print("Saved Module 03 demand forecasts and leaderboard:")
    print(lb_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="artifacts/data")
    parser.add_argument("--out-dir", type=str, default="artifacts/forecast")
    args = parser.parse_args()
    run_demand_forecasting(args.data_dir, args.out_dir)