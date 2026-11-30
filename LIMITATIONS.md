# Solution Limitations and Known Weaknesses (`LIMITATIONS.md`)

# 1. Simulator & Data Limitations (`src/sim/simulator.py`)
* Synthetic Error Rates: Because public retail datasets do not include ground-truth physical shelf counts, the 8 discrepancy rates (theft, mis-scans, receiving errors, spoilage, etc.) are hardcoded per category rather than learned from real store audit logs.
* Simple Reordering Rule: The simulator places replenishment orders every two days using a fixed reorder point (`ceil(base_daily_demand * 3.5)`). Real store systems use dynamic safety stocks, vendor minimum order rules, and variable delivery lead times.
* Fixed 75% Backroom Recovery: Whenever an item is counted, the code assumes associates always find and bring back 75% of misplaced stock. In reality, recovery varies widely depending on how messy the backroom is and who is working that shift.

-------

# 2. Forecasting & Gap Model Limitations (`src/forecast/demand_model.py` & `src/gap_models/gap_predictor.py`)
* Simple Heuristic for Stockout Censoring: To flag days where sales were cut short by an empty shelf (`likely_censored_today`), we check if `book_soh == 0` or if sales were zero for 2+ days on a fast-moving item. On medium-velocity items, this rule can still miss short stockouts or mislabel a slow sales streak.
* No Physical Shelf Sensors: The models only see POS sales, receipts, and past counts. If a slow-selling item has zero sales for 3 days while `book_soh = 8`, the model cannot tell whether demand was truly zero or the shelf was empty without camera or weight-sensor data.
* Training Window Cap on Neural Models: To keep CPU runtime fast on a single laptop, the PyTorch sequence models (GRU, TFT, DLinear) are trained on a 45,000-sample subset of 14-day windows rather than the full 1.16 million rows, whereas LightGBM trains on all available counted rows.
* Lag After Sudden Theft Spikes: When theft jumps suddenly (like the Day 400 Health & Beauty surge), probability calibration takes several days of new cycle counts to catch up, temporarily under-predicting risk right after the spike begins.

-----------------------

# 3. Economic & Optimisation Limitations (`src/opt/workforce_scheduler.py`)
* Candidate Pruning Before Solving: To keep the 7-day CP-SAT solve under 12 seconds, the solver filters candidates down to all 90-day compliance items plus the top 420 SKUs ranked by standalone expected value. A low-ranked SKU sitting in an already-open aisle could occasionally be missed if it falls outside that top-420 cutoff.
* Static Persistence Cap (`45` Days): When estimating how many days a phantom gap will keep losing sales before the system self-corrects, we divide `book_soh` by estimated daily demand and cap it at 45 days (`min(45, book_soh / d_hat)`), rather than checking the exact date of the next scheduled delivery or 90-day compliance audit.
* No Exploration Bonus in the Objective: The scheduler picks SKUs strictly to maximize immediate 7-day dollar recovery. It does not reserve any capacity to count uncertain items purely to gather fresh training labels for future model updates.
* Flat 4-Minute Aisle Setup Penalty: Entering any aisle costs a flat 4.0 minutes (`SETUP_MINS_PER_AISLE = 4.0`), and walking between items inside that aisle is assumed to be part of each item's count time. In practice, walking from one end of a long aisle to the other takes extra time.
* Assumes Associates Always Count Honestly: The model assumes every scheduled count is performed accurately. In real stores, rushed staff sometimes enter the computer number without physically counting ("pencil-whipping"), which requires separate audit checks.