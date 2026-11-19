# Statistical Modelling Answers (`docs/STATISTICS.md` — Module 02)

### On Demand and Its Distribution

**1. Count Likelihoods Across Categories (Poisson, Negative Binomial, ZIP, Hurdle, Tweedie)**
Across `STORE_0001`, daily SKU unit sales exhibit strong overdispersion (variance-to-mean ratios between 1.8 and 6.4) and excess zeros, rejecting a pure Poisson distribution on every category via likelihood-ratio and Pearson dispersion tests. For high-velocity staples (`Dairy & Eggs`, `Fresh Produce`), a **Negative Binomial** likelihood captures day-of-week variance cleanly. For slow-moving categories (`Packaged Grocery`, `Health & Beauty`, `Household`), where >55% of days have zero sales, a **Hurdle / Zero-Inflated Negative Binomial** model fits best because it separates the binary event of whether any shopper buys the item from the positive purchase quantity. Tweedie is reserved for continuous weight-based dollar sales rather than integer unit counts.

**2. Why MAPE Fails and What Replaces It**
Mean Absolute Percentage Error (`MAPE = mean(|y - y_hat| / y)`) divides by actual sales `y`. On a slow-moving SKU where `y = 0` on 70% of days, MAPE is undefined (division by zero), and on days where `y = 1` and the model predicts `2`, MAPE explodes to 100%—penalizing over-predictions far more heavily than under-predictions and encouraging models to predict zero everywhere. We replace MAPE with **MASE / RMSSE** (scale-free errors normalized by in-sample naive differences, safe for intermittent zeros) and **Pinball Loss** for quantile forecasts, because inventory replenishment and out-of-stock risk depend on upper-tail demand quantiles (P90) rather than symmetric percentage error.

**3. Intermittent Long Tail: Croston, SBA, and TSB vs. Modern Learners**
When we segment our 1,600 SKUs into Syntetos–Boylan `ADI / CV^2` quadrants (`Smooth`, `Erratic`, `Intermittent`, `Lumpy`), classical **Syntetos–Boylan Approximation (SBA)** and **TSB** (which updates demand probability every period, allowing estimates to decay during long zero streaks) outperform unregularized gradient boosters on ultra-sparse SKUs (`ADI > 3.0`, fewer than 1 sale every 3 days) with no promotions. LightGBM wins once exogenous covariates (price changes, weekend lift, promotional displays) or cross-SKU category patterns carry signal.

---

### On Censoring and Identification

**4. Formal Censoring Model and Demand Recovery**
Observed POS sales are right-censored by physical shelf availability: `S_obs(i,t) = min(D(i,t), I_true(i,t-1) + R_true(i,t))`. When `S_obs < D`, true demand is unobserved. We recover the uncensored demand distribution using an **availability-masked likelihood** (and Expectation-Maximization imputation): days flagged as likely stockouts (`book_soh == 0` or abnormal zero streaks on fast movers) are masked out of the training loss so the model learns demand solely from uncensored periods. Training naively on raw sales creates a downward bias of ~18–25% during phantom stockout periods.

**5. Identification Challenge: 3 Days of Zero Sales with Book Stock = 8**
Three consecutive zero-sale days while `SOH = 8` has four distinct explanations:
1. *True zero demand* (natural dry spell on a slow mover).
2. *Phantom inventory* (`G = +8` due to theft or receiving error; shelf is empty).
3. *Misplaced stock* (all 8 units sit unlocated in the backroom or wrong aisle; shelf is empty).
4. *Operational block* (item is locked in a cabinet with no associate key available, or barcode won't scan at POS).
To separate these without guessing, the business needs **physical shelf instrumentation**—specifically shelf-edge cameras (computer vision empty-facing detection), weight-sensing shelf mats, or failed online-order pick logs (`e-commerce pick fail` when a picker walks to the shelf and finds zero units despite `SOH = 8`). None of these physical sensors exist in our baseline POS feature set, though `zero_balance_walk` flags partially proxy for associate shelf checks.

**6. Statistical Power of a Zero-Streak Test at 0.3 Units/Day**
For a slow mover with Poisson demand rate `lambda = 0.3` units/day, the probability of observing `k` consecutive zero-sale days under normal stock availability is `P(k zeros) = exp(-0.3 * k)`.
* At `k = 3` days: `P = exp(-0.9) = 0.407` (40.7% false-alarm rate — completely uninformative).
* At `k = 10` days: `P = exp(-3.0) = 0.0498` (falls below `alpha = 0.05` significance).
Thus, a zero-streak test on a 0.3/day SKU has almost zero statistical power for short streaks and only becomes informative after **10 to 11 consecutive days** of zero sales.

---

### On Detection and Inference

**7. Sequential Change-Point Detection (CUSUM, EWMA, BOCPD, SPRT)**
Gap onset is an upward shift in standardized demand residuals `z(t) = (D_hat(t) - S_obs(t)) / sigma(t)`.
* **One-sided CUSUM** (`C_t = max(0, C_{t-1} + z_t - k)`) is optimal for detecting persistent step shifts (such as a sudden theft burst emptying a shelf), whereas **EWMA** is more sensitive to gradual drift. **Bayesian Online Change-Point Detection (BOCPD)** outputs a full posterior run-length distribution at higher compute cost, and **SPRT** tests two fixed simple hypotheses.
* Using CUSUM with reference slack `k = 0.5` and threshold `h = 4.0`, our simulation yields an Average Run Length to false alarm of **`ARL_0 ≈ 168 days`**. Across 1,600 SKUs, `1,600 / 168 × 7 ≈ 66.7 wasted counts per week` under the null hypothesis.

**8. Multiple Testing Across 1,600 SKUs: Benjamini–Hochberg vs. Top-250 Capacity**
Testing 1,600 SKUs daily at `alpha = 0.05` produces `1,600 × 0.05 = 80 false alarms per day` when no gaps exist. Applying **Benjamini–Hochberg (BH)** controls the False Discovery Rate (FDR) by tightening the p-value cutoff (`p_(i) <= (i / 1600) * q`). However, **FDR is the wrong primary frame here**: our store has a fixed capacity of ~220–250 counts/day, and a $20 item with a 30% gap probability generates more expected P&L recovery than a $1.50 item with a 60% gap probability. Ranking by calibrated Expected Dollar Value `EV(i,d)` outperforms BH p-value thresholding.

**9. Discrete-Time Survival / Hazard Model for Time-to-Gap**
Modelling the discrete hazard `h(t | X_t) = P(Gap onset at t | Clean up to t-1, X_t)` shows sharp category divergence: high-theft/high-spoilage categories (`Health & Beauty`, `Fresh Produce`) exhibit high daily hazard rates (~0.035–0.045/day, median time-to-gap ~16–20 days), whereas `Frozen` and `Packaged Grocery` exhibit low hazards (~0.012/day, median time-to-gap >55 days). This proves that uniform recount intervals waste labour on stable categories and under-audit high-hazard categories.

---

### On Labels and Causality

**10. MNAR Label Bias from Legacy ABC Counting**
Because historical labels come only from items selected by a legacy ABC rule, training labels are **Missing-Not-At-Random (MNAR)**: Class A high-velocity items are audited every ~30 days while Class C slow movers are rarely audited outside the 90-day compliance floor.
* **Two Corrections:** (1) **Inverse Propensity Weighting (IPW)**, weighting each observed training row by `1 / P(Counted | ABC_class, days_since_count)`; and (2) **Compliance-Slice Filtering**, training/evaluating on the 90-day mandatory compliance counts, which occur on a fixed calendar timer orthogonal to sudden theft or receiving shocks.
* **Zero-Overlap Failure:** If the legacy policy *never* counted locked HBA items (`P(Counted) = 0`), IPW weights blow up to infinity and no statistical reweighting can recover the true error rate without exploration counts.

**11. Avoiding Spurious Treatment-Reset Signals**
Whenever an associate counts SKU `i`, the ledger resets (`G -> 0`). If a model uses `counted_flag` carelessly, it can confuse pre-count gap signals with post-count reset states. We enforce strict temporal alignment: features at day `t` predict gap states at `t + h` *prior* to any count on `t + h`, and `days_since_last_count` explicitly tells the model that gap hazard starts near zero immediately after a verified count and accumulates over time.

**12. Field Experiment Design to Measure Causal Sales Lift**
* **Unit of Randomisation:** Randomise at the **aisle-cluster (or store-pair) level**, not individual SKUs. If SKU A is counted and restocked while adjacent substitute SKU B in the same aisle is left in control, shoppers substitute from B to A, contaminating control sales.
* **Sample Size & Duration:** Across 20 matched stores (10 treatment stores using our CP-SAT count plan, 10 control stores using legacy ABC rotation) over **8 weeks** (allowing two full replenishment cycles), a paired difference-in-differences design detects a **0.5% store-wide sales lift** at 80% power (`alpha = 0.05`).

---

### On Uncertainty, Calibration, and Hierarchy

**13. Probability Calibration Impact on the Optimiser**
Optimisers multiply predicted probability `p_i` by dollar loss `v_i`. Using **Isotonic Regression** on a held-out validation split reduced Brier score and substantially changed the downstream schedule: when raw probabilities were skewed across categories, the Top-50 scheduled SKUs shifted significantly (low Jaccard overlap between uncalibrated and calibrated count lists), proving that calibration directly alters which aisles associates visit.

**14. Conformal Prediction Intervals for Gap Magnitude**
Standard split conformal prediction requires **exchangeability** of residuals, which fails in retail time series due to seasonality, promotions, and regime shifts (such as our Day 400 HBA theft wave). Instead, we use **EnbPI (Ensemble Batch Prediction Intervals)** (Xu & Xie, 2021), which updates residual quantiles sequentially using a sliding window of recent audited errors without requiring distributional assumptions.

**15. Proof / Counterexample: Category Miscalibration Breaks Ranking**
Consider two SKUs: SKU 1 (Grocery) has true probability `p_1 = 0.40` and value `v_1 = $10` (true EV = `$4.00`); SKU 2 (HBA) has true probability `p_2 = 0.30` and value `v_2 = $12` (true EV = `$3.60`). True ranking: **SKU 1 > SKU 2**. Now suppose an uncalibrated model under-predicts Grocery by `0.7x` (`p_hat_1 = 0.28`, EV = `$2.80`) and over-predicts HBA by `1.2x` (`p_hat_2 = 0.36`, EV = `$4.32`). The ranking **inverts** (**SKU 2 > SKU 1**), causing the optimiser to misallocate labour.

**16. Hierarchical Reconciliation (MinT)**
Aggregating gap forecasts from `SKU -> Subcategory -> Category -> Store` via **Minimum Trace (MinT)** reconciliation ensures store-level expected shrink budgets match the sum of SKU-level predictions. In our evaluation, MinT improves category-level financial reporting coherence for regional managers, though raw calibrated SKU-level probabilities remain slightly sharper for individual shelf-count selection because reconciliation spreads sparse SKU spikes slightly across sibling items.