# Perpetual Inventory Challenge - Eizen AI

End-to-end applied science solution for predicting retail perpetual inventory gaps and optimising a rolling 7-day cycle-count schedule for `STORE_0001` (`1,600 SKUs`, `16 aisles`, `3 associates`, `240 mins/day` budget, `4-min` aisle setup penalty, and `90-day` compliance rule).

-------------------

# Quickstart (Setup & Run in Two Commands)

# 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt





1. Install dependencies and generate all simulation, model, and optimisation artifacts:

   ```bash

   pip install -r requirements.txt && python run_pipeline.py

   ```

2. Launch the 9-tab interactive web application:

   ```bash

   streamlit run app/streamlit_app.py

   ```

Verify Tests, Run Full End-to-End Pipeline & Launch 9-Tab Web App (Windows):

pytest -v && python -m src.sim.simulator --config config/sim_config.yaml --out-dir artifacts/data && python -m src.forecast.demand_model --data-dir artifacts/data --out-dir artifacts/forecast && python -m src.stats.statistical_analysis --data-dir artifacts/data --forecast-dir artifacts/forecast --out-dir artifacts/stats && python -m src.gap_models.gap_predictor --data-dir artifacts/data --forecast-dir artifacts/forecast --out-dir artifacts/models && python -m src.opt.workforce_scheduler --data-dir artifacts/data --model-dir artifacts/models --out-dir artifacts/opt && streamlit run app/streamlit_app.py






# Repository Structure 

```text
eizen-perpetual-inventory/
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
├── LIMITATIONS.md
├── AI_USAGE.md
│
├── config/
│   └── sim_config.yaml                  # Store parameters, seed (42), 8 mechanism toggles, regime shift days
│
├── docs/
│   ├── PROBLEM.md                       # Module 00: Problem framing, value tree, 3-level KPI hierarchy & counterfactual plan
│   ├── data_dictionary.md               # Module 01: Complete schema, units & visibility rules for STORE_0001
│   ├── STATISTICS.md                    # Module 02: Answers & proofs for all 16 statistical modelling questions
│   ├── GAP_MODELS.md                    # Module 04: Multi-tier model design, MNAR debiasing & 2,000-store scale architecture
│   └── OPTIMISATION.md                  # Modules 05–06: Economic value formulas, sensitivity sweeps & CP-SAT/MILP formulation
│
├── src/
│   ├── __init__.py
│   ├── sim/
│   │   ├── __init__.py
│   │   └── simulator.py                 # Module 01: 1,600-SKU x 730-day simulator (8 discrepancy mechanisms, MNAR ABC labels)
│   ├── stats/
│   │   ├── __init__.py
│   │   └── statistical_analysis.py      # Module 02: Count likelihoods, zero-streak power, CUSUM ARL_0, hazards & calibration
│   ├── forecast/
│   │   ├── __init__.py
│   │   └── demand_model.py              # Module 03: Syntetos-Boylan ADI/CV^2 quadrants, Croston SBA & Censoring-Aware LightGBM
│   ├── gap_models/
│   │   ├── __init__.py
│   │   └── gap_predictor.py             # Module 04: Heuristics, IPW Logistic/LightGBM, GRU, Native PyTorch TFT, Patch & DLinear
│   └── opt/
│       ├── __init__.py
│       └── workforce_scheduler.py       # Modules 05–06: Dollar valuation, sensitivity sweeps, CP-SAT scheduler, MILP & TSP routing
│
├── app/
│   └── streamlit_app.py                 # Module 07: 9-tab interactive decision cockpit with live CP-SAT re-solving & CSV export
│
├── tests/
│   ├── test_simulator.py                # Unit tests for simulator determinism, error ablation & MNAR cycle-count resets
│   └── test_optimiser.py                # Unit tests for 240-min daily budget, 4-min aisle setup, locked keys & 90-day compliance
│
└── artifacts/                           # Generated pipeline outputs (ignored or selectively tracked via .gitignore)
    ├── data/
    │   ├── sku_master.parquet           # 1,600 SKUs across 10 categories & 16 aisles
    │   ├── store_calendar.parquet       # 730 days of calendar, weather & traffic covariates
    │   └── store_panel.parquet          # 1,168,000 store-SKU-day ground-truth & observed records
    ├── forecast/
    │   ├── demand_forecasts.parquet     # Uncensored demand point & P10/P50/P90 quantile forecasts
    │   ├── forecast_leaderboard.csv     # Bias & accuracy comparison across forecasting baselines
    │   └── sku_quadrants.parquet        # Syntetos-Boylan intermittency classifications
    ├── stats/
    │   ├── category_count_distributions.csv
    │   ├── zero_streak_power.csv
    │   ├── category_survival_hazards.csv
    │   └── stats_summary.json
    ├── models/
    │   ├── gap_model_leaderboard.csv    # PR-AUC, ROC-AUC, Brier, ECE & Precision@250 across all model tiers
    │   ├── lgbm_feature_importance.csv
    │   └── gap_predictions_7day.parquet # 11,200 SKU-day calibrated probabilities & expected net dollar recovery
    └── opt/
        ├── optimal_7day_schedule.parquet
        ├── optimal_7day_schedule.csv    # Downloadable 7-day associate count assignments
        ├── policy_comparison.csv        # 4-policy counterfactual P&L benchmark
        ├── capacity_curve.csv           # Labour budget sweep (120 to 480 mins/day)
        ├── sensitivity_analysis.csv     # Economic parameter sensitivity scenarios
        └── solver_metadata.json         # CP-SAT status, solve time & MILP verification gap



