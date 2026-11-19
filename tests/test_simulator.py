import numpy as np
import pytest
from src.sim.simulator import load_config, run_simulation


@pytest.fixture
def base_cfg():
    cfg = load_config("config/sim_config.yaml")
    cfg["n_days"] = 60  # Fast execution for unit tests
    return cfg


def test_determinism_with_seed(base_cfg):
    res1 = run_simulation(base_cfg)
    res2 = run_simulation(base_cfg)
    assert np.array_equal(res1["panel"]["sales_obs"].values, res2["panel"]["sales_obs"].values)
    assert np.array_equal(res1["panel"]["gap_true_pre_count"].values, res2["panel"]["gap_true_pre_count"].values)


def test_schema_and_ten_categories(base_cfg):
    res = run_simulation(base_cfg)
    skus = res["sku_master"]
    assert len(skus) == 1600
    assert skus["category"].nunique() == 10
    assert (skus["count_time_mins"] >= 0.8).all() and (skus["count_time_mins"] <= 3.5).all()


def test_censoring_and_non_negativity(base_cfg):
    panel = run_simulation(base_cfg)["panel"]
    assert (panel["sales_obs"] <= panel["demand_true"]).all()
    assert (panel["sales_obs"] >= 0).all()
    assert (panel["true_shelf_on_hand"] >= 0).all()
    assert (panel["book_soh"] >= 0).all()


def test_mnar_labelling_and_count_reset(base_cfg):
    panel = run_simulation(base_cfg)["panel"]
    uncounted = panel[panel["counted_flag"] == 0]
    counted = panel[panel["counted_flag"] == 1]
    assert uncounted["observed_gap_label"].isna().all()
    assert counted["observed_gap_label"].notna().all()
    # After a count, book_soh must equal true_shelf_on_hand
    assert (counted["book_soh"] == counted["true_shelf_on_hand"]).all()


def test_ablation_zero_mechanisms_gives_zero_gaps(base_cfg):
    for k in base_cfg["mechanisms"]:
        base_cfg["mechanisms"][k] = False
    panel = run_simulation(base_cfg)["panel"]
    assert (panel["gap_true_pre_count"] == 0).all()