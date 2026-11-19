# Data Dictionary — `STORE_0001` Simulation Artifacts

All files are generated deterministically by `python -m src.sim.simulator --config config/sim_config.yaml` and stored in `artifacts/data/`.

## 1. `sku_master.parquet` (1,600 rows)
Static product catalog and operational attributes per SKU.

| Column | Type | Description |
| :--- | :--- | :--- |
| `sku_id` | string | Unique SKU identifier (`SKU_0001` to `SKU_1600`). |
| `category` | string | One of the 10 store departments (e.g., Fresh Produce, Health & Beauty). |
| `aisle_id` | string | Physical store aisle (`AISLE_01` to `AISLE_16`) used for the 4-minute setup cost. |
| `price` | float | Retail unit selling price ($). |
| `unit_margin` | float | Gross margin fraction `(price - unit_cost) / price`. |
| `unit_cost` | float | Wholesale acquisition cost per unit ($). |
| `facings` | int | Number of shelf facings allocated to the SKU (1–4). |
| `has_backroom` | bool | Whether overflow stock is stored in the backroom. |
| `count_time_mins` | float | Standard associate count duration in minutes (0.8–3.5). |
| `locked_case` | bool | True if the SKU is behind a locked cabinet (requires key-certified associate). |
| `weight_based` | bool | True for variable-weight items (Produce, Meat & Seafood). |
| `dsd_flag` | bool | True if delivered via Direct-Store-Delivery vendor rather than central DC. |
| `case_pack` | int | Standard replenishment order multiple (6, 8, 12, or 24 units). |
| `abc_class` | string | Legacy revenue tier (`A`, `B`, or `C`) driving historical count bias. |
| `base_daily_demand` | float | Underlying mean daily customer demand rate. |
| `is_intermittent` | bool | True if the SKU belongs to the intermittent/lumpy slow-moving tail. |

## 2. `store_calendar.parquet` (730 rows)
Store-level daily calendar and environmental context (`2024-01-01` to `2025-12-30`).

| Column | Type | Description |
| :--- | :--- | :--- |
| `day_idx` | int | Integer day index (`0` to `729`). |
| `date` | datetime | Calendar date. |
| `dow` | int | Day of week (`0` = Monday, `6` = Sunday). |
| `is_weekend` | int | `1` on Saturday/Sunday, `0` otherwise. |
| `temp_f` | float | Daily local temperature in Fahrenheit (drives fresh spoilage). |
| `heat_index` | float | Normalized heat stress factor above 75°F. |
| `store_traffic_idx` | float | Relative daily customer footfall index. |

## 3. `store_panel.parquet` (1,168,000 rows: 1,600 SKUs × 730 days)
Daily transaction, inventory state, and cycle-count audit panel.

| Column | Type | Visibility | Description |
| :--- | :--- | :--- | :--- |
| `sku_id` | string | Observed | Foreign key to `sku_master`. |
| `day_idx` | int | Observed | Foreign key to `store_calendar`. |
| `demand_true` | int | **Latent** | True customer unit demand before stockout censoring. |
| `sales_obs` | int | Observed | POS units sold, equal to `min(demand_true, available_shelf_stock)`. |
| `book_soh` | int | Observed | End-of-day System On-Hand (`SOH`) recorded in the ERP ledger. |
| `true_shelf_on_hand` | int | **Latent** | Actual physical units sitting on the retail shelf at end of day. |
| `misplaced_units` | int | **Latent** | Units physically inside the store (wrong bay/backroom) but missing from the shelf. |
| `gap_true_pre_count` | int | **Latent** | True shelf discrepancy (`book_soh - true_shelf_on_hand`) prior to any count on day `t`. |
| `receipts_book` | int | Observed | Replenishment units posted to the ledger on day `t`. |
| `promo_flag` | int | Observed | `1` if SKU is on price promotion (known future covariate). |
| `display_flag` | int | Observed | `1` if SKU is placed on an off-planogram promotional endcap/display. |
| `neg_on_hand_event` | int | Observed | `1` if POS sales pushed `book_soh` negative before system zero-reset. |
| `zero_balance_walk` | int | Observed | `1` if an associate visually flagged an empty shelf during a routine walk. |
| `counted_flag` | int | Observed | `1` if a physical cycle count was executed on `(sku_id, day_idx)`. |
| `observed_gap_label` | float | Observed | Revealed gap (`book_soh - true_shelf_on_hand`) when `counted_flag == 1`; `NaN` otherwise. |