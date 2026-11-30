# Problem Framing & Decision Value (`docs/PROBLEM.md`)

# 1. What Problem We Are Solving
* Store Setup: We are modelling `STORE_0001` with `1,600` SKUs across `16` aisles and `3` store associates.
* The Core Issue: The computer's inventory ledger (`book_soh`) frequently disagrees with what is physically on the shelf (`true_shelf_on_hand`).
* Two Types of Inventory Errors:
  * Phantom Inventory (Computer > Shelf): The system thinks stock is available when the shelf is empty. It blocks automatic reorders, causing silent lost sales and frustrated shoppers.
  * Ghost Shortage (Shelf > Computer): More stock is physically present than recorded. The system over-orders, tying up cash and causing spoilage on fresh items.
* What Counts as a Real Discrepancy: We ignore minor 1-unit rounding noise and flag discrepancy when the difference is at least `2` units or `15%` of the recorded book stock (whichever is larger).



# 2. Separating Prediction from Decisions
* Prediction Layer (ML & Statistics): Uses past sales, store traffic, promotions, and system exception flags to estimate two things for every SKU over the next 7 days:
  1. The probability of a phantom gap or ghost shortage.
  2. How many units off the record likely is.
* Decision Layer (Optimisation): Takes those dollar-weighted risk estimates and builds a practical 7-day counting schedule under real store rules:
  * Daily Labour Cap: Only `240` usable counting minutes per day across all `3` associates (`90`, `80`, and `70` minutes per shift).
  * Aisle Setup Cost: Entering a new aisle costs `4` minutes of walking and setup time before counting the first SKU in that aisle.
  * Locked-Case Access: High-theft Health & Beauty items sit in locked cases; only the Senior Lead and Inventory Specialist hold keys.
  * 90-Day Compliance Rule: Every SKU must be physically audited at least once every `90` days regardless of its risk score.



# 3. How Counting Translates Into Store Profit (Value Tree)
* Fixing Phantom Inventory Saves Lost Sales:
  * When a gap is caught and corrected, the reorder system wakes up and restocks the shelf.
  * This prevents lost gross margin on unfulfilled demand, avoids shoppers switching to lower-margin substitutes, prevents whole-basket walkouts, and stops failed online order picks.
* Fixing Ghost Shortages Cuts Waste:
  * Correcting understated stock stops unnecessary replenishment orders, reducing backroom holding costs, markdowns, and expired produce or dairy.
* Counting Costs Real Money:
  * Every count uses paid associate wages (`$20` to `$24/hr`), plus a `4-minute` penalty each time an associate switches aisles, and a small `$0.25` disruption cost when we audit an item that turns out to be accurate.
* Net Dollar Value: Every candidate count is scored by its expected dollar recovery (adjusted for category recovery rates) minus its labour and false-alarm costs.



# 4. Three-Level Success Metrics
* Level 1 : Forecasting & Calibration Quality:
  * Lower demand bias during stockout periods (via censoring-aware training).
  * Well-calibrated gap probabilities (low Brier score and calibration error) so dollar rankings across categories stay accurate.
* Level 2 : Daily Audit Precision:
  * Precision@250: Out of the top ~250 SKUs our daily labour budget can cover, what percentage actually have a real discrepancy?
* Level 3 : Business & Labour Impact:
  * 7-Day Net Dollar Profit: Total recovered margin and avoided waste minus associate wages.
  * Net Recovery per Labour Hour: How many net dollars each hour of counting generates.
  * Aisle Bundling Density: Average SKUs counted per aisle visit (higher bundling means less walking and more counting).



## 5. Key Working Assumptions
* Counting Resets the Ledger: When an associate audits a SKU, the computer stock resets to the exact shelf count and `75%` of misplaced backroom stock is returned to the shelf.
* Single-Store Independence: One store's count schedule does not affect another store's replenishment, allowing multi-store rollouts to run in parallel.
* No Within-Day Restock Lag: Once a phantom gap is corrected during a morning count, the evening replenishment run picks up the updated stock immediately.
* Honest Evaluation Slice: Because historical counts follow a biased ABC schedule (auditing fast movers more often), we validate models on both full test days and the unbiased `90-day` mandatory compliance counts.



# 6. Counterfactual Evaluation Plan
Before trusting the optimiser, we compare four policies on the exact same 7-day demand and shock timeline:
1. Do Nothing: Zero cycle counts (baseline shrink and lost sales).
2. Legacy ABC Rotation: Traditional rule auditing Class A items every ~30 days, B every ~60 days, and C every ~90 days.
3. Greedy Top-Dollar Ranking: Picks the highest-value SKUs one by one without considering the `4-minute` aisle setup penalty.
4. CP-SAT Optimal Schedule: Bundles high-value counts inside already-opened aisles while respecting shift limits, locked keys, and 90-day compliance.