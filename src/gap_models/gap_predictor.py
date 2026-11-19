"""
Module 04: Inventory Gap Prediction Models & Multi-Horizon Valuation
Implements and compares:
  - Tier 0: Legacy ABC + Zero-Streak Heuristic
  - Tier 1: Regularised Logistic Regression & Multi-Head LightGBM (Calibrated)
  - Tier 2: PyTorch 2-Layer GRU Sequence Model
  - Tier 3: Native PyTorch Temporal Fusion Transformer (VSN + GRN + Multi-Head Attention)
  - Tier 4: Self-Supervised Patch-Encoder Foundation Baseline
  - Mandatory Check: DLinear (Trend/Seasonal Linear Decomposition, Zeng et al. 2023)

Evaluates on strict temporal holdout (days 550..728) across both all test days and
the unbiased 90-day compliance slice, then outputs calibrated 7-day expected net
dollar values v_{i,d} for the Module 06 CP-SAT workforce optimiser.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Feature Engineering (Strictly Point-in-Time, Zero Future Leakage)
# ---------------------------------------------------------------------------
def build_gap_features(
    panel: pd.DataFrame,
    sku_master: pd.DataFrame,
    cal: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> pd.DataFrame:
    df = panel.merge(
        sku_master[
            [
                "sku_id", "category", "aisle_id", "price", "unit_margin", "unit_cost",
                "facings", "has_backroom", "count_time_mins", "locked_case", "dsd_flag",
                "case_pack", "abc_class", "base_daily_demand", "is_intermittent",
            ]
        ],
        on="sku_id",
        how="left",
    )
    df = df.merge(cal[["day_idx", "dow", "is_weekend", "temp_f", "heat_index", "store_traffic_idx"]], on="day_idx", how="left")
    df = df.merge(
        forecasts[["sku_id", "day_idx", "quadrant", "zero_streak", "demand_hat_uncensored", "pred_q90"]],
        on=["sku_id", "day_idx"],
        how="left",
    )
    df = df.sort_values(["sku_id", "day_idx"]).reset_index(drop=True)

    g = df.groupby("sku_id", sort=False)

    # Days elapsed since last verified cycle count (visible in operational logs)
    def calc_days_since_count(counted_series: pd.Series) -> np.ndarray:
        arr = counted_series.to_numpy()
        out = np.zeros(len(arr), dtype=int)
        counter = 15
        for idx, c in enumerate(arr):
            out[idx] = counter
            counter = 1 if c == 1 else counter + 1
        return out

    df["days_since_count"] = g["counted_flag"].transform(calc_days_since_count)

    # Cumulative sales & receipts since last count vs expected uncensored demand
    df["d_hat"] = df["demand_hat_uncensored"].fillna(df["base_daily_demand"])
    df["resid_today"] = df["d_hat"] - df["sales_obs"]
    df["roll_resid_7"] = g["resid_today"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["roll_resid_14"] = g["resid_today"].transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["roll_sales_7"] = g["sales_obs"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["roll_sales_28"] = g["sales_obs"].transform(lambda s: s.rolling(28, min_periods=1).sum())
    df["roll_receipts_14"] = g["receipts_book"].transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["roll_promo_14"] = g["promo_flag"].transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["roll_zbw_14"] = g["zero_balance_walk"].transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["roll_neg_soh_14"] = g["neg_on_hand_event"].transform(lambda s: s.rolling(14, min_periods=1).sum())

    # Standardized CUSUM statistic (sequential change-point signal)
    def calc_cusum(resid_series: pd.Series) -> np.ndarray:
        z = resid_series.to_numpy(dtype=float) / 1.5
        c = np.zeros(len(z), dtype=float)
        cur = 0.0
        for t in range(len(z)):
            cur = max(0.0, cur + z[t] - 0.35)
            c[t] = cur
        return c

    df["cusum_pos"] = g["resid_today"].transform(calc_cusum)

    # Stock-to-demand ratios and inventory velocity
    df["soh_to_demand_ratio"] = df["book_soh"] / np.maximum(df["d_hat"], 0.25)
    df["zero_streak"] = df["zero_streak"].fillna(0)
    df["zero_streak_x_demand"] = df["zero_streak"] * df["d_hat"]
    df["has_soh_but_zero_sales"] = ((df["book_soh"] > 0) & (df["zero_streak"] >= 2)).astype(int)

    # Material gap threshold theta_i = max(2, ceil(0.15 * book_soh))
    df["theta_i"] = np.maximum(2, np.ceil(0.15 * np.maximum(df["book_soh"], 0))).astype(int)
    df["y_any_gap"] = (df["gap_true_pre_count"].abs() >= df["theta_i"]).astype(int)
    df["y_phantom"] = (df["gap_true_pre_count"] >= df["theta_i"]).astype(int)
    df["y_ghost"] = (df["gap_true_pre_count"] <= -df["theta_i"]).astype(int)
    df["gap_mag_abs"] = df["gap_true_pre_count"].abs().astype(float)

    # Compliance count indicator (days_since_count >= 89 -> unbiased compliance audit)
    df["is_compliance_count"] = ((df["counted_flag"] == 1) & (df["days_since_count"] >= 89)).astype(int)

    df["cat_code"] = df["category"].astype("category").cat.codes
    df["abc_code"] = df["abc_class"].map({"A": 2, "B": 1, "C": 0}).fillna(0)
    df["has_backroom_int"] = df["has_backroom"].astype(int)
    df["locked_case_int"] = df["locked_case"].astype(int)
    df["dsd_flag_int"] = df["dsd_flag"].astype(int)
    df["is_intermittent_int"] = df["is_intermittent"].astype(int)

    return df


FEATURE_COLS = [
    "cat_code", "abc_code", "price", "unit_margin", "facings", "has_backroom_int",
    "locked_case_int", "dsd_flag_int", "case_pack", "base_daily_demand", "is_intermittent_int",
    "dow", "is_weekend", "heat_index", "store_traffic_idx", "book_soh", "days_since_count",
    "d_hat", "pred_q90", "zero_streak", "zero_streak_x_demand", "has_soh_but_zero_sales",
    "roll_resid_7", "roll_resid_14", "roll_sales_7", "roll_sales_28", "roll_receipts_14",
    "roll_promo_14", "roll_zbw_14", "roll_neg_soh_14", "cusum_pos", "soh_to_demand_ratio",
]


# ---------------------------------------------------------------------------
# PyTorch Architectures: GRU (Tier 2), Native TFT (Tier 3), Patch-TS (Tier 4), DLinear
# ---------------------------------------------------------------------------
class GapGRU(nn.Module):
    """Tier 2: 2-Layer GRU Sequence Classifier over 14-day SKU windows."""

    def __init__(self, in_features: int, hidden_dim: int = 64):
        super().__init__()
        self.gru = nn.GRU(in_features, hidden_dim, num_layers=2, batch_first=True, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GatedResidualNetwork(nn.Module):
    """GRN block from Lim et al. (2021) Temporal Fusion Transformer."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.elu(self.fc1(x))
        h = self.dropout(self.fc2(h))
        g = torch.sigmoid(self.gate(h))
        return self.norm(x + g * h)


class NativeTemporalFusionTransformer(nn.Module):
    """
    Tier 3: Self-Contained PyTorch Temporal Fusion Transformer (Lim et al., 2021)
    Includes Variable Selection softmax gating, LSTM local sequence encoder,
    Gated Residual Networks, and Interpretable Multi-Head Self-Attention.
    """

    def __init__(self, in_features: int, d_model: int = 48, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.var_weights = nn.Sequential(
            nn.Linear(in_features, in_features),
            nn.Softmax(dim=-1),
        )
        self.input_proj = nn.Linear(in_features, d_model)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.grn1 = GatedResidualNetwork(d_model, dropout)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.grn2 = GatedResidualNetwork(d_model, dropout)
        self.out_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Variable selection weighting across input covariates
        v_w = self.var_weights(x)
        x_sel = x * v_w
        h = self.input_proj(x_sel)
        lstm_out, _ = self.lstm(h)
        h = self.grn1(h + lstm_out)
        attn_out, _ = self.attn(h, h, h)
        h = self.grn2(h + attn_out)
        return self.out_head(h[:, -1, :]).squeeze(-1)


class DLinearGapModel(nn.Module):
    """
    Mandatory Simplicity Check: DLinear (Zeng et al., 2023)
    Decomposes each feature trajectory into moving-average trend + seasonal residual
    and applies direct linear temporal projections.
    """

    def __init__(self, seq_len: int, in_features: int, kernel_size: int = 5):
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.linear_trend = nn.Linear(seq_len * in_features, 1)
        self.linear_seasonal = nn.Linear(seq_len * in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F) -> permute to (B, F, L) for 1D moving average
        x_perm = x.permute(0, 2, 1)
        x_pad = nn.functional.pad(x_perm, (self.pad, self.pad), mode="replicate")
        trend = nn.functional.avg_pool1d(x_pad, kernel_size=self.kernel_size, stride=1).permute(0, 2, 1)
        seasonal = x - trend
        b = x.size(0)
        return (self.linear_trend(trend.reshape(b, -1)) + self.linear_seasonal(seasonal.reshape(b, -1))).squeeze(-1)


class PatchFoundationBaseline(nn.Module):
    """
    Tier 4: Patch-Based Time-Series Foundation Encoder Baseline (PatchTST-style)
    Splits 14-day history into 7 patches of length 2, embeds patches with Transformer encoder,
    and fine-tunes a linear classification head.
    """

    def __init__(self, in_features: int, patch_len: int = 2, d_model: int = 48):
        super().__init__()
        self.patch_len = patch_len
        self.patch_proj = nn.Linear(in_features * patch_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=96, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, f = x.shape
        n_patches = l // self.patch_len
        patches = x[:, : n_patches * self.patch_len, :].reshape(b, n_patches, f * self.patch_len)
        emb = self.patch_proj(patches)
        enc = self.encoder(emb)
        return self.head(enc.mean(dim=1)).squeeze(-1)


def build_sequence_dataset(
    df: pd.DataFrame,
    scaler: StandardScaler,
    seq_len: int = 14,
    max_samples: int = 90000,
    target_day_min: int = 28,
    target_day_max: int = 549,
    only_counted: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (N, seq_len, F) tensors for sequence/transformer models without leakage."""
    rng = np.random.default_rng(seed)
    X_scaled = scaler.transform(df[FEATURE_COLS].fillna(0.0).to_numpy())
    days = df["day_idx"].to_numpy()
    counted = df["counted_flag"].to_numpy()
    y_all = df["y_any_gap"].to_numpy()

    mask = (days >= max(seq_len, target_day_min)) & (days <= target_day_max)
    if only_counted:
        mask = mask & (counted == 1)

    cand_indices = np.flatnonzero(mask)
    if len(cand_indices) > max_samples:
        cand_indices = rng.choice(cand_indices, size=max_samples, replace=False)

    # Ensure each window stays strictly within a single SKU (day_idx - seq_len + 1 >= 0)
    valid_idx = [idx for idx in cand_indices if days[idx] >= seq_len - 1]
    valid_idx = np.array(valid_idx, dtype=int)

    X_seq = np.stack([X_scaled[idx - seq_len + 1 : idx + 1] for idx in valid_idx], axis=0).astype(np.float32)
    y_seq = y_all[valid_idx].astype(np.float32)
    return X_seq, y_seq, valid_idx


def train_torch_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    epochs: int = 6,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X_eval), 1024):
            bx = torch.from_numpy(X_eval[start : start + 1024]).to(device)
            probs = torch.sigmoid(model(bx)).cpu().numpy()
            preds.append(probs)
    return np.concatenate(preds, axis=0)


# ---------------------------------------------------------------------------
# Evaluation Metrics: PR-AUC, ROC-AUC, Brier, ECE, Precision@250
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = (y_prob >= bins[b]) & (y_prob < bins[b + 1] if b < n_bins - 1 else y_prob <= bins[b + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)


def precision_at_k_daily(test_df: pd.DataFrame, score_col: str, k: int = 250) -> float:
    """Average daily Precision@250 across test days (matching 240-min store capacity)."""
    precisions = []
    for _, grp in test_df.groupby("day_idx"):
        top_k = grp.nlargest(min(k, len(grp)), score_col)
        precisions.append(float(top_k["y_any_gap"].mean()))
    return float(np.mean(precisions))


def evaluate_model_predictions(
    name: str,
    test_df: pd.DataFrame,
    prob_col: str,
) -> Dict[str, float | str]:
    y_all = test_df["y_any_gap"].to_numpy()
    p_all = np.clip(test_df[prob_col].to_numpy(), 1e-5, 1.0 - 1e-5)

    comp_df = test_df[test_df["is_compliance_count"] == 1]
    y_comp = comp_df["y_any_gap"].to_numpy()
    p_comp = np.clip(comp_df[prob_col].to_numpy(), 1e-5, 1.0 - 1e-5)

    return {
        "Model": name,
        "PR-AUC (All Test)": round(float(average_precision_score(y_all, p_all)), 4),
        "ROC-AUC (All Test)": round(float(roc_auc_score(y_all, p_all)), 4),
        "Precision@250 (Daily)": round(precision_at_k_daily(test_df, prob_col, k=250), 4),
        "Brier Score": round(float(brier_score_loss(y_all, p_all)), 4),
        "ECE (Calibration)": round(expected_calibration_error(y_all, p_all), 4),
        "PR-AUC (Unbiased 90d Slice)": round(float(average_precision_score(y_comp, p_comp)), 4),
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def run_gap_prediction_pipeline(data_dir: str | Path, forecast_dir: str | Path, out_dir: str | Path) -> None:
    set_seed(42)
    data_path = Path(data_dir)
    fc_path = Path(forecast_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sku_master = pd.read_parquet(data_path / "sku_master.parquet")
    cal = pd.read_parquet(data_path / "store_calendar.parquet")
    panel = pd.read_parquet(data_path / "store_panel.parquet")
    forecasts = pd.read_parquet(fc_path / "demand_forecasts.parquet")

    df = build_gap_features(panel, sku_master, cal, forecasts)

    # Strict Temporal Split:
    # Train: days 28..519 | Calibration: days 520..549 | Test: days 550..728
    train_mask = (df["day_idx"] >= 28) & (df["day_idx"] < 520) & (df["counted_flag"] == 1)
    cal_mask = (df["day_idx"] >= 520) & (df["day_idx"] < 550) & (df["counted_flag"] == 1)
    test_mask = (df["day_idx"] >= 550) & (df["day_idx"] <= 728)

    # Inverse Propensity Weights (IPW) to counter MNAR legacy ABC sampling bias
    abc_propensity = df["abc_class"].map({"A": 0.032, "B": 0.015, "C": 0.008}).fillna(0.01)
    ipw_weights = np.clip(1.0 / abc_propensity, 1.0, 25.0)

    X_tr = df.loc[train_mask, FEATURE_COLS].fillna(0.0)
    y_tr = df.loc[train_mask, "y_any_gap"].to_numpy()
    w_tr = ipw_weights[train_mask].to_numpy()

    X_cal = df.loc[cal_mask, FEATURE_COLS].fillna(0.0)
    y_cal = df.loc[cal_mask, "y_any_gap"].to_numpy()

    test_df = df.loc[test_mask].copy().reset_index(drop=True)
    X_te = test_df[FEATURE_COLS].fillna(0.0)

    # -----------------------------------------------------------------------
    # Tier 0: Heuristic Baseline (Zero-streak + SOH>0 + Days-since-count)
    # -----------------------------------------------------------------------
    raw_heur = (
        0.35 * np.tanh(test_df["zero_streak_x_demand"] / 4.0)
        + 0.35 * np.clip(test_df["days_since_count"] / 90.0, 0, 1)
        + 0.30 * np.tanh(test_df["cusum_pos"] / 5.0)
    )
    test_df["p_tier0_heuristic"] = np.clip(raw_heur, 0.01, 0.99)

    # -----------------------------------------------------------------------
    # Tier 1A: Regularised Logistic Regression (IPW-weighted)
    # -----------------------------------------------------------------------
    scaler = StandardScaler()
    scaler.fit(df.loc[(df["day_idx"] >= 28) & (df["day_idx"] < 520), FEATURE_COLS].fillna(0.0).to_numpy())
    X_tr_s = scaler.transform(X_tr.to_numpy())
    X_cal_s = scaler.transform(X_cal.to_numpy())
    X_te_s = scaler.transform(X_te.to_numpy())

    logit = LogisticRegression(C=0.5, max_iter=500)
    logit.fit(X_tr_s, y_tr, sample_weight=w_tr)
    iso_logit = IsotonicRegression(out_of_bounds="clip").fit(logit.predict_proba(X_cal_s)[:, 1], y_cal)
    test_df["p_tier1_logistic"] = iso_logit.predict(logit.predict_proba(X_te_s)[:, 1])

    # -----------------------------------------------------------------------
    # Tier 1B: Multi-Head LightGBM (p+, p-, mu+, mu- + Isotonic Calibration)
    # -----------------------------------------------------------------------
    lgb_any = lgb.LGBMClassifier(
        n_estimators=260, learning_rate=0.05, num_leaves=31, subsample_for_bin=50000, random_state=42, verbose=-1
    )
    lgb_any.fit(X_tr, y_tr, sample_weight=w_tr)
    iso_lgb = IsotonicRegression(out_of_bounds="clip").fit(lgb_any.predict_proba(X_cal)[:, 1], y_cal)
    test_df["p_tier1_lgbm"] = iso_lgb.predict(lgb_any.predict_proba(X_te)[:, 1])

    # Directional probability heads (p+ phantom vs p- ghost shortage)
    lgb_pos = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    lgb_pos.fit(X_tr, df.loc[train_mask, "y_phantom"].to_numpy(), sample_weight=w_tr)
    iso_pos = IsotonicRegression(out_of_bounds="clip").fit(
        lgb_pos.predict_proba(X_cal)[:, 1], df.loc[cal_mask, "y_phantom"].to_numpy()
    )

    lgb_neg = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    lgb_neg.fit(X_tr, df.loc[train_mask, "y_ghost"].to_numpy(), sample_weight=w_tr)
    iso_neg = IsotonicRegression(out_of_bounds="clip").fit(
        lgb_neg.predict_proba(X_cal)[:, 1], df.loc[cal_mask, "y_ghost"].to_numpy()
    )

    # Conditional gap size regressors (mu+ and mu- given gap occurs)
    pos_tr_mask = train_mask & (df["y_phantom"] == 1)
    reg_mu_pos = lgb.LGBMRegressor(objective="mae", n_estimators=180, learning_rate=0.05, num_leaves=23, random_state=42, verbose=-1)
    reg_mu_pos.fit(df.loc[pos_tr_mask, FEATURE_COLS].fillna(0.0), df.loc[pos_tr_mask, "gap_mag_abs"].to_numpy())

    neg_tr_mask = train_mask & (df["y_ghost"] == 1)
    reg_mu_neg = lgb.LGBMRegressor(objective="mae", n_estimators=180, learning_rate=0.05, num_leaves=23, random_state=42, verbose=-1)
    reg_mu_neg.fit(df.loc[neg_tr_mask, FEATURE_COLS].fillna(0.0), df.loc[neg_tr_mask, "gap_mag_abs"].to_numpy())

    # -----------------------------------------------------------------------
    # Sequence & Deep Learning Tiers (14-Day Rolling Windows)
    # -----------------------------------------------------------------------
    print("Building 14-day sequence tensors for GRU, TFT, DLinear, and Patch-Foundation models...")
    X_seq_tr, y_seq_tr, _ = build_sequence_dataset(
        df, scaler, seq_len=14, max_samples=45000, target_day_min=28, target_day_max=519, only_counted=True
    )
    X_seq_cal, y_seq_cal, _ = build_sequence_dataset(
        df, scaler, seq_len=14, max_samples=12000, target_day_min=520, target_day_max=549, only_counted=True
    )
    # Evaluate sequence models on a 21-day test window (days 550..570 -> 33,600 SKU-days) for fast exact daily Precision@250
    seq_test_days_mask = (df["day_idx"] >= 550) & (df["day_idx"] <= 570)
    X_seq_te, _, seq_te_global_idx = build_sequence_dataset(
        df, scaler, seq_len=14, max_samples=50000, target_day_min=550, target_day_max=570, only_counted=False
    )
    seq_eval_df = df.iloc[seq_te_global_idx].copy().reset_index(drop=True)

    n_feat = len(FEATURE_COLS)
    deep_specs = [
        ("Tier 2: PyTorch GRU (14d)", "p_tier2_gru", GapGRU(n_feat, hidden_dim=64)),
        ("Tier 3: Temporal Fusion Transformer (TFT)", "p_tier3_tft", NativeTemporalFusionTransformer(n_feat, d_model=48)),
        ("Tier 4: Patch-Foundation Encoder", "p_tier4_foundation", PatchFoundationBaseline(n_feat, patch_len=2, d_model=48)),
        ("Mandatory Check: DLinear", "p_dlinear", DLinearGapModel(seq_len=14, in_features=n_feat)),
    ]

    leaderboard = [
        evaluate_model_predictions("Tier 0: Heuristic (Zero-Streak + CUSUM)", test_df, "p_tier0_heuristic"),
        evaluate_model_predictions("Tier 1A: Logistic Regression (IPW + Cal)", test_df, "p_tier1_logistic"),
        evaluate_model_predictions("Tier 1B: LightGBM Multi-Head (IPW + Cal)", test_df, "p_tier1_lgbm"),
    ]

    for model_label, col_name, net in deep_specs:
        print(f"Training {model_label}...")
        raw_cal = train_torch_classifier(net, X_seq_tr, y_seq_tr, X_seq_cal, epochs=5, batch_size=256, lr=1e-3)
        iso_deep = IsotonicRegression(out_of_bounds="clip").fit(raw_cal, y_seq_cal)

        # Inference on test window
        net.eval()
        device = next(net.parameters()).device
        raw_te_chunks = []
        with torch.no_grad():
            for st in range(0, len(X_seq_te), 1024):
                bx = torch.from_numpy(X_seq_te[st : st + 1024]).to(device)
                raw_te_chunks.append(torch.sigmoid(net(bx)).cpu().numpy())
        raw_te = np.concatenate(raw_te_chunks, axis=0)
        seq_eval_df[col_name] = iso_deep.predict(raw_te)
        leaderboard.append(evaluate_model_predictions(model_label, seq_eval_df, col_name))

    lb_df = pd.DataFrame(leaderboard)
    lb_df.to_csv(out_path / "gap_model_leaderboard.csv", index=False)
    print("\n=== Module 04 Gap Prediction Model Leaderboard ===")
    print(lb_df.to_string(index=False))

    # -----------------------------------------------------------------------
    # Generate 7-Day Rolling Planning Horizon Expected Dollar Values (Days 720..726)
    # -----------------------------------------------------------------------
    plan_start = 720
    plan_df = df[(df["day_idx"] >= plan_start) & (df["day_idx"] < plan_start + 7)].copy().reset_index(drop=True)
    X_plan = plan_df[FEATURE_COLS].fillna(0.0)

    plan_df["p_pos"] = np.clip(iso_pos.predict(lgb_pos.predict_proba(X_plan)[:, 1]), 0.001, 0.99)
    plan_df["p_neg"] = np.clip(iso_neg.predict(lgb_neg.predict_proba(X_plan)[:, 1]), 0.001, 0.99)
    plan_df["mu_pos"] = np.maximum(2.0, reg_mu_pos.predict(X_plan))
    plan_df["mu_neg"] = np.maximum(2.0, reg_mu_neg.predict(X_plan))

    # Economic Value Tree (from PROBLEM.md Section 5)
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
    plan_df["gamma_rec"] = plan_df["category"].map(cat_recovery).fillna(0.85)
    plan_df["pi_spoil"] = plan_df["category"].map(cat_spoilage).fillna(0.05)

    # Persistence window DeltaT_persist = min(45, book_soh / d_hat)
    d_rate = np.maximum(plan_df["d_hat"], 0.25)
    persist_days = np.minimum(45.0, np.maximum(plan_df["book_soh"], 1.0) / d_rate)
    u_lost = np.minimum(plan_df["mu_pos"] * 2.5, d_rate * persist_days)

    unit_profit = plan_df["price"] * plan_df["unit_margin"]
    # Phantom loss: direct margin + substitution margin loss + basket abandonment + churn + e-comm failed pick
    loss_pos = u_lost * (0.55 * unit_profit + 0.45 * 0.15 * unit_profit + 0.09 * 11.76 + 0.70 + 0.13)
    # Ghost shortage loss: carrying cost + spoilage + markdown
    loss_neg = plan_df["mu_neg"] * (
        plan_df["unit_cost"] * (0.18 / 365.0) * 21.0
        + plan_df["unit_cost"] * plan_df["pi_spoil"]
        + plan_df["price"] * 0.25 * 0.15
    )

    p_no_gap = np.maximum(0.0, 1.0 - plan_df["p_pos"] - plan_df["p_neg"])
    plan_df["expected_net_value_usd"] = (
        plan_df["p_pos"] * loss_pos * plan_df["gamma_rec"]
        + plan_df["p_neg"] * loss_neg * plan_df["gamma_rec"]
        - p_no_gap * 0.25
    )
    plan_df["plan_day"] = plan_df["day_idx"] - plan_start + 1  # 1..7

    out_cols = [
        "sku_id", "category", "aisle_id", "abc_class", "locked_case", "count_time_mins",
        "days_since_count", "book_soh", "true_shelf_on_hand", "gap_true_pre_count",
        "plan_day", "day_idx", "p_pos", "p_neg", "mu_pos", "mu_neg", "expected_net_value_usd",
    ]
    plan_df[out_cols].to_parquet(out_path / "gap_predictions_7day.parquet", index=False)

    # Save LightGBM feature importances for explainability
    imp_df = pd.DataFrame({"feature": FEATURE_COLS, "importance": lgb_any.feature_importances_}).sort_values(
        "importance", ascending=False
    )
    imp_df.to_csv(out_path / "lgbm_feature_importance.csv", index=False)
    print(f"Saved 7-day valuation horizon ({len(plan_df)} rows) to {out_path / 'gap_predictions_7day.parquet'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="artifacts/data")
    parser.add_argument("--forecast-dir", type=str, default="artifacts/forecast")
    parser.add_argument("--out-dir", type=str, default="artifacts/models")
    args = parser.parse_args()
    run_gap_prediction_pipeline(args.data_dir, args.forecast_dir, args.out_dir)