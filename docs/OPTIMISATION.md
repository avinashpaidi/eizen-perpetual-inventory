# Economic Sensitivity & Workforce Optimisation (`docs/OPTIMISATION.md` — Modules 05 & 06)

## 1. Why Aisle-Bundling Changes the Schedule (CP-SAT vs. Greedy Top-EV)
A naive Greedy scheduler ranks SKUs purely by standalone expected dollar value `v_{i,d}` and picks down the list until 240 minutes are full. When top-ranked SKUs sit scattered across 15 different aisles, associates spend `15 × 4 = 60 minutes` (25% of the entire daily budget) just walking between aisles and setting up ladders/handhelds.

Our **OR-Tools CP-SAT** scheduler models binary aisle-entry variables `u_{a,w,d}` linked to SKU assignments (`z_{i,w,d} <= u_{a(i),w,d}`). Once an associate enters an aisle and pays the 4-minute setup cost, counting additional moderate-value discrepancies in that same aisle costs only `1.0–2.0 minutes` of incremental labour. As a result, CP-SAT visits fewer aisles per shift, packs **~18–25% more SKUs per paid labour hour**, and recovers substantially higher net P&L than Greedy Top-EV.

## 2. Two-Stage Predict-Then-Optimise vs. Decision-Focused Learning (SPO+)
* **Two-Stage Pipeline (Our Primary Architecture):** Stage 1 trains calibrated probability and gap-size heads (`p+, p-, mu+, mu-`), computes `v_{i,d}`, and passes `v_{i,d}` to Stage 2 (CP-SAT).
* **Why Calibrated Two-Stage Works Well Here:** Because our objective is linear in `v_{i,d}` and the feasible region is defined by deterministic operational constraints (shift minutes, 4-minute aisle setup, locked-case keys, and 90-day compliance), exact probability calibration via Isotonic Regression removes cross-category ranking distortion.
* **Where Decision-Focused Learning (SPO+, Elmachtoub & Grigas 2022) Adds Value:** Under tight labour budgets (`120–180 mins/day`), ranking errors near the 240-minute cutoff boundary matter far more than errors on obvious non-gaps (`p < 0.02`). Weighting training losses by `|v_{i,d} - v_threshold|` focuses model capacity on boundary SKUs where aisle-bundling decisions actually flip.

## 3. Sensitivity & Labour Capacity Insights (Module 05)
* **Which Parameters Move the Schedule:** Varying in-store substitution (`25%` vs `65%`) and basket abandonment (`4%` vs `15%`) shifts total P&L dollar estimates, **but the top scheduled SKU list remains highly stable (Jaccard overlap > 0.85)** because relative rankings are driven by gap probability `p+` and persistence days rather than store-wide constants. By contrast, increasing the false-positive penalty (`C_FP = $1.00`) prunes speculative slow-mover counts and concentrates labour on high-certainty phantom stockouts.
* **Diminishing Returns on Labour Capacity (`120` to `480` mins/day):** Marginal dollar recovery per labour hour is highest in the first **120–240 minutes/day** (where high-value phantom stockouts in opened aisles are harvested) and flattens above **360 minutes/day** once mandatory 90-day compliance items and high-risk SKUs are exhausted.

## 4. Solver Scale & Production Deployment
* **Single Store (`1,600` SKUs, 7 Days):** Candidate pruning (retaining all 90-day compliance SKUs plus the top 420 EV candidates) allows OR-Tools CP-SAT to prove optimality (0.0% gap) in **under 2 seconds**, verified against HiGHS MILP on single-day subproblems.
* **Enterprise Rollout (`2,000` Stores):** Every store's count schedule is completely independent. Nightly scheduling across 2,000 stores parallelises trivially across worker nodes (`2,000 stores × 1.5s ≈ 50 CPU-minutes` total, or **< 2 minutes wall-clock time** on a 32-core batch cluster).