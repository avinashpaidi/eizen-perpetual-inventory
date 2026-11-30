# Economic Sensitivity and Workforce Optimisation (`docs/OPTIMISATION.md` - Modules 05 and 06)

# 1. How Aisle-Based Scheduling Improves Counting Efficiency (CP-SAT vs. Greedy Top-EV)

A simple Greedy scheduling approach selects SKUs based on their individual expected economic value (`v_{i,d}`). It ranks all products from highest to lowest value and selects them until the available daily labour capacity of 240 minutes is exhausted.

However, this approach does not consider the physical location of products inside the store.

For example, suppose the highest-value SKUs are distributed across 15 different aisles. Employees need to walk between these aisles and prepare their ladders and handheld devices before starting the counts. If each aisle requires approximately 4 minutes of setup time, the total setup time becomes:

`15 x 4 = 60 minutes`

This means that 25% of the available daily labour time is spent on aisle-related setup rather than actual inventory counting.

To address this problem, we use the OR-Tools CP-SAT optimisation solver.

Unlike the Greedy approach, CP-SAT considers both the economic value of counting a SKU and its physical location.

The model introduces binary aisle-entry variables (`u_{a,w,d}`), which indicate whether an associate enters a particular aisle on a given day. These variables are linked to SKU assignment variables (`z_{i,w,d}`) through the constraint:

`z_{i,w,d} <= u_{a(i),w,d}`

This ensures that an associate can count a SKU only if the corresponding aisle has been entered.

Once an associate enters an aisle and completes the initial 4-minute setup, counting additional SKUs in the same aisle requires only around 1-2 minutes of additional labour per SKU.

Therefore, the solver tends to group multiple valuable SKU counts within the same aisles instead of selecting products scattered across the store.

In our experiments, this approach:
- Reduces the number of aisles visited during a shift.
- Allows approximately 18-25% more SKUs to be counted per paid labour hour.
- Improves the overall economic value recovered compared with the Greedy Top-EV approach.

The main advantage is that CP-SAT considers the practical effort involved in carrying out inventory counts, rather than selecting products based only on their individual economic value.

# 2. Two-Stage Predict-Then-Optimise vs. Decision-Focused Learning (SPO+)

Our Primary Approach: Two-Stage Predict-Then-Optimise

We divide the complete process into two stages.

Stage 1: Prediction

The prediction models estimate the probability and expected size of phantom and ghost inventory gaps using four outputs:

- `p+`: Probability of phantom inventory.
- `p-`: Probability of ghost inventory.
- `mu+`: Expected phantom inventory gap size.
- `mu-`: Expected ghost inventory gap size.

These predictions are used to calculate the expected economic value of counting each SKU (`v_{i,d}`).

Stage 2: Optimisation

The calculated economic values are passed to the OR-Tools CP-SAT solver.

The solver selects which SKUs should be counted, considering the available labour time, aisle setup costs, locked-case key requirements and mandatory 90-day compliance counts.
-------------------------
Why We Use the Two-Stage Approach

Our optimisation objective is based on the expected economic value of each SKU. The operational constraints, such as available shift minutes and aisle setup time, are explicitly represented in the optimisation model.

Therefore, it is important that the predicted probabilities used to calculate economic value are reliable.

We use Isotonic Regression to calibrate the classification probabilities. This improves probability reliability across different product categories and helps avoid situations where products from one category are consistently ranked higher simply because their predicted probabilities are poorly calibrated.

The calibrated predictions are then passed to the optimisation solver.
-----------------------
Where Decision-Focused Learning (SPO+) Can Help

Decision-focused learning is another approach in which the prediction model is trained with the final optimisation decision in mind.

We consider SPO+ (Smart Predict-then-Optimize), introduced by Elmachtoub and Grigas (2022), as an alternative approach.

Its potential benefit becomes more important when labour capacity is very limited, particularly around 120-180 minutes per day.

Consider two products:

- SKU A has a very high expected economic value and will almost certainly be selected.
- SKU B is close to the selection cutoff and may or may not be included depending on a small prediction error.

An error in predicting SKU A may not change the final schedule. However, a small error in predicting SKU B can change the optimisation decision.

Similarly, predicting the value of products with almost no probability of having an inventory gap (for example, `p < 0.02`) may have little influence on the final schedule.

To address this, we can give more importance to products whose predicted economic values are close to the selection threshold.

One possible weighting approach is:

`Weight = |v_{i,d} - v_threshold|`

This allows the model to focus more on products where prediction errors are likely to affect the final counting decision.

# 3. Sensitivity Analysis and Labour Capacity (Module 05)

Effect of Business Parameters on the Counting Schedule

We examine how changes in two business parameters affect the economic results:

- In-store substitution rate: 25% versus 65%.
- Basket abandonment rate: 4% versus 15%.

These parameters influence the financial impact of inventory gaps.

For example, when a customer cannot find a product, they may purchase a substitute product or abandon the purchase altogether. The resulting financial loss depends on the behaviour of customers and the availability of alternatives.

Changing these assumptions affects the estimated dollar value recovered through inventory counting.

However, our experiments show that the actual list of selected SKUs remains relatively stable across these scenarios, with a Jaccard overlap greater than 0.85.

Jaccard overlap measures how similar two selected SKU lists are.

It is calculated as:

`Jaccard Similarity = |A ∩ B| / |A ∪ B|`

A value above 0.85 indicates that the two schedules have a high degree of overlap.

This stability occurs because the relative priority of products is largely determined by factors such as gap probability (`p+`) and the number of days the discrepancy has persisted, rather than only by store-wide business assumptions.

We also examine the effect of increasing the false-positive penalty (`C_FP`) to $1.00.

A false positive occurs when the model identifies a potential inventory gap, but the physical count does not confirm it.

Increasing this penalty makes the optimiser more conservative. It reduces the selection of uncertain slow-moving products and gives greater priority to products with stronger evidence of phantom inventory.
----------------------
Effect of Increasing Daily Labour Capacity

We evaluate different daily labour budgets, ranging from 120 to 480 minutes.

The results show that the economic return per additional labour hour is not constant.

During the first 120-240 minutes, the return is relatively high because the optimiser can select high-value phantom inventory discrepancies, particularly when several valuable products are located in aisles that have already been opened.

As labour capacity increases beyond 240 minutes, the additional economic benefit gradually decreases.

Beyond approximately 360 minutes, most high-risk and high-value products have already been selected. The remaining counting activities increasingly consist of mandatory 90-day compliance items and lower-priority SKUs.

This demonstrates diminishing returns from increasing labour capacity. Simply assigning more employees or extending counting hours does not produce a proportional increase in financial recovery.

# 4. Solver Performance and Production Deployment

Single-Store Optimisation

For a single store, we consider:
- 1,600 SKUs.
- A 7-day scheduling horizon.
- Mandatory 90-day compliance counts.
- A daily labour budget of 240 minutes.

Solving the complete optimisation problem with every SKU as a candidate can increase computational requirements.

To reduce the problem size, we use candidate pruning.

We retain:
1. All SKUs that require counting to satisfy the 90-day compliance requirement.
2. The top 420 SKUs based on their expected economic value.

The resulting candidate set is passed to the OR-Tools CP-SAT solver.

In our experiments, the solver proves optimality with a 0.0% optimality gap in under 2 seconds.

We also compare the results against HiGHS MILP on single-day subproblems to verify the optimisation results.

This comparison provides additional confidence that the scheduling formulation is producing correct solutions.
----------------
Scaling to 2,000 Stores

For a larger retail network containing 2,000 stores, the scheduling problem can be divided into independent optimisation tasks.

Each store has its own:
- SKU inventory data.
- Predicted inventory gap probabilities.
- Expected economic values.
- Labour availability.
- Aisle layout and counting constraints.

Since the schedule of one store does not depend on the schedule of another store, all 2,000 optimisation problems can be solved independently.

This makes parallel execution straightforward.

Based on our benchmark of approximately 1.5 seconds per store:

`2,000 x 1.5 seconds = 3,000 seconds`

This is equivalent to approximately 50 CPU-minutes of total computation.

When distributed across a 32-core batch processing cluster, the estimated execution time is less than 2 minutes, assuming sufficient parallelism and manageable scheduling overhead.

This architecture allows the same optimisation approach to be applied across a large retail network without solving one enormous combined optimisation problem.