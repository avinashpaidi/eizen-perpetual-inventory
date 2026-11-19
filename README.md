
# Perpetual Inventory Challenge — Eizen AI



End-to-end applied science solution for predicting retail perpetual inventory gaps and optimising a rolling 7-day cycle-count schedule under daily associate labour and aisle setup constraints.




## Quickstart (Setup & Run in Two Commands)

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt



## Quickstart (2 Commands, < 2 Minutes)



1. Install dependencies and generate all simulation, model, and optimisation artifacts:**

   ```bash

   pip install -r requirements.txt && python run_pipeline.py

   ```

2. Launch the 9-tab interactive web application:**

   ```bash

   streamlit run app/streamlit_app.py

   ```

Verify Tests, Run Full End-to-End Pipeline & Launch 9-Tab Web App (Windows):

pytest -v && python -m src.sim.simulator --config config/sim_config.yaml --out-dir artifacts/data && python -m src.forecast.demand_model --data-dir artifacts/data --out-dir artifacts/forecast && python -m src.stats.statistical_analysis --data-dir artifacts/data --forecast-dir artifacts/forecast --out-dir artifacts/stats && python -m src.gap_models.gap_predictor --data-dir artifacts/data --forecast-dir artifacts/forecast --out-dir artifacts/models && python -m src.opt.workforce_scheduler --data-dir artifacts/data --model-dir artifacts/models --out-dir artifacts/opt && streamlit run app/streamlit_app.py


## Repository Structure

- `docs/PROBLEM.md` — Formal mathematical formulation, value tree, and KPI hierarchy (Module 00)

- `docs/data_dictionary.md` — Schema and visibility rules for `STORE_0001` (Module 01)

- `docs/SCALE_DESIGN.md` — Architecture and cost model for scaling to 2,000 stores (Module 07)

- `src/sim/` — Seeded perpetual inventory simulator with 8 error mechanisms (Module 01)

- `src/stats/` — Statistical analysis suite answering all 16 Module 02 questions

- `src/forecast/` — Censoring-aware demand forecasting and quantile baselines (Module 03)

- `src/gap_models/` — Heuristic, GBDT, Linear (DLinear), and Temporal Fusion Transformer models (Module 04)

- `src/opt/` — Dollar valuation engine, greedy submodular baseline, OR-Tools CP-SAT, and MILP solvers (Modules 05–06)

- `app/streamlit_app.py` — Interactive 9-tab review and what-if simulation dashboard (Module 08)

- `tests/` — Unit tests for simulator accounting and optimiser constraints