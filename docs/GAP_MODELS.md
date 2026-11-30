# Gap Prediction Architecture and Model Notes (`docs/GAP_MODELS.md` - Module 04)

# 1. Multi-Horizon Forecasting Strategy (Days 1 to 14)

The objective is to prepare a rolling 7-day inventory counting plan within a 14-day prediction window. For this, we use a Direct Multi-Horizon Forecasting approach instead of recursive forecasting.

--------------------------------------
Why Direct Forecasting?

In recursive forecasting, the model predicts the next day's values and uses those predictions as inputs to predict subsequent days. For example, predicted `book_soh` and `sales_obs` for day t+1 are fed back into the model to predict days t+2 through t+14.

The problem with this approach is that prediction errors can accumulate over time. An incorrect prediction on the first day can affect predictions for all subsequent days.

Direct forecasting avoids this dependency. Each prediction horizon uses available information such as calendar and promotional schedules (`dow`, `is_weekend`, `promo_flag`, `display_flag`), cumulative inventory drift (`days_since_count`, `cusum_pos`), and uncensored demand forecasts (`demand_hat_uncensored`). This allows the model to predict each future day without depending on previously predicted values.

-----------------------------------------------

Two-Stage Prediction Approach (`p+`, `p-`, `mu+`, `mu-`)

We divide gap prediction into two parts.

First, separate classification models estimate:
- `p+`: Probability of phantom inventory, where the system shows more stock than is physically available.
- `p-`: Probability of ghost inventory, where physical stock exists but is missing from the system records.

Next, separate regression models estimate the expected gap size:
- `mu+`: Expected number of phantom inventory units, provided a material gap exists.
- `mu-`: Expected number of ghost inventory units, provided a material gap exists.

This separation is useful because most SKU-day observations have no material inventory gap. Training a single regression model on all observations can lead to predictions that are too close to zero. By separating gap detection from gap-size estimation, we can identify the probability of a gap independently of its expected size.

We also apply isotonic calibration to the predicted probabilities before using them in the economic value calculation. This helps ensure that the probabilities used for prioritising inventory counts are reliable.

# 2. Training and Evaluation Under MNAR Labels

Training Correction Using Inverse Probability Weighting (IPW)

Historical inventory gap labels are not available for every SKU and every day because physical inventory is observed only when a cycle count is performed.

The existing counting policy follows an ABC classification:
- Class A items are counted approximately every 30 days.
- Class C items are counted approximately every 90 days.

As a result, the available training labels are Missing Not At Random (MNAR). Frequently counted products contribute more observations, while slow-moving products may have fewer observations.

To reduce this bias, we use Inverse Probability Weighting (IPW). Each training observation receives a weight based on the inverse probability of that SKU being counted:

`IPW = 1 / P(Counted | ABC_class)`

The weights are clipped to prevent extremely large values from dominating the training process. This gives relatively more importance to observations from less frequently counted products, including slow-moving items with potentially high margins.
-------------------------
Evaluation on Two Different Test Sets

We evaluate the models using two approaches.

1. All test days (`days 550-728`):

   We calculate performance across the complete test period using the ground-truth inventory gap labels available from the simulator. This provides an overall assessment of how accurately the models identify inventory gaps.

2. Unbiased 90-day compliance slice (`days_since_count >= 89`):

   We separately evaluate the models on observations where at least 89 days have passed since the previous count. This provides an additional evaluation under a counting condition that resembles the real-world situation in which physical inventory information is available only through scheduled compliance counts.

Reporting both results helps us understand overall model performance as well as performance under the constraints of actual inventory auditing.
--------------------

Decision-Based Evaluation: Precision@250

The store has approximately 240 usable labour minutes available each day for inventory counting. This is sufficient to audit roughly 200-250 SKUs.

Therefore, instead of evaluating the model only through conventional classification metrics, we use Precision@250.

This metric measures how many of the top 250 SKUs selected by the model actually have a material inventory gap.

For example, if 200 out of the 250 selected SKUs have genuine inventory gaps, Precision@250 is 80%.

This metric directly connects model performance with the available daily counting capacity.

# 3. DLinear Comparison and Scaling to 2,000 Stores

Comparing DLinear with More Complex Models

We include DLinear (Zeng et al., 2023) as a simpler forecasting model to understand whether moving-average decomposition and linear trend modelling can capture most of the temporal patterns in inventory data.

DLinear is computationally efficient and can perform well when inventory patterns are relatively stable and the underlying trends are approximately linear.

However, inventory behaviour is not always linear. For example:
- A product may have positive book stock but experience several consecutive days of zero recorded sales.
- Promotional displays may influence sales and inventory gaps simultaneously.
- Sudden changes in theft patterns can alter inventory behaviour.
- Different combinations of inventory and demand conditions may produce non-linear relationships.

In these situations, Multi-Head LightGBM and Temporal Fusion Transformer (TFT) can capture more complex relationships than DLinear.

The comparison helps determine whether the additional complexity of these models provides sufficient improvement over a simpler baseline.

Production Architecture for 2,000 Stores

Consider a retail network with:
- 2,000 stores
- 40,000 SKUs per store
- 14 prediction horizons

The total number of SKU-day-horizon combinations would be:

`2,000 x 40,000 x 14 = 1.12 billion rows`

Running a large deep learning model across all these combinations every night would require substantial computational resources. The additional accuracy may not justify the increased inference cost.

We therefore propose a two-model architecture.

1. Teacher model - Temporal Fusion Transformer (TFT):

   A TFT model is trained weekly using a stratified sample of stores. It learns temporal patterns and relationships across different product categories. Its predicted probabilities for phantom and ghost inventory (`p+`, `p-`) are used as soft targets.

2. Student model - LightGBM:

   A LightGBM model is trained using the original training data along with the soft probability targets generated by the TFT model. This process is known as knowledge distillation.

   Isotonic calibration is then applied to the LightGBM probability predictions to improve their reliability.

   The LightGBM model is used for nightly batch inference across all stores because it is considerably more efficient to run at this scale.

Based on our implementation estimates, scoring 1.12 billion rows could take approximately 12 minutes on a single 32-core machine. This estimate would need to be verified through production benchmarking.

This architecture aims to retain much of the predictive capability of the TFT model while keeping daily inference computationally manageable.

# 4. Failure Modes and Mitigation Strategies

1. Sudden Changes in Inventory Patterns (Day 400 HBA Theft Wave)

One important challenge is a sudden change in inventory behaviour.

In our simulation, theft in the Health and Beauty (HBA) category increases sharply after Day 400. Models that depend mainly on historical category-level averages may initially underestimate the inventory gaps because the new pattern is different from what they observed during training.

To address this, we use sequential monitoring features such as `cusum_pos` and rolling 14-day residuals.

These features help identify persistent differences between expected and observed inventory behaviour. As new deviations appear, the model can adjust its predictions without waiting for a complete retraining cycle.

In the simulation, this approach helps the model respond to the change within approximately 7-10 days.

2. Identifying Slow-Moving Products

Slow-moving products create another challenge. For SKUs with average sales below 0.3 units per day, observing zero sales for three or four consecutive days does not necessarily indicate an inventory problem.

Such products naturally experience long periods without sales. Therefore, a model may incorrectly interpret a normal period of low activity as a potential inventory gap.

We use isotonic probability calibration to reduce overconfident predictions for these products. This helps prevent the counting optimiser from allocating limited labour resources to products that have low evidence of a genuine inventory problem.

3. Training Label Feedback Loop

Once the model-based counting strategy replaces the existing ABC-based policy, most physical inventory observations will come from SKUs selected by the model.

This creates a potential feedback problem. Since the model preferentially selects high-risk products, future training data may contain fewer observations from products that the model considers low risk.

Over time, the model may become less capable of identifying problems in products that are rarely selected for counting.

To address this issue, we reserve 5% of the daily counting capacity for random inventory checks across different SKU categories.

With approximately 240 labour minutes available each day, this corresponds to roughly 12 SKU counts per day.

These randomly selected counts provide additional observations from products outside the model's usual selections. The resulting data can be used to update the training dataset and reduce selection bias in future model versions.