# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 12:07:59 2026

@author: moherj
"""

# test_ceres_covid_lw_cre.py
# Run with:  pytest
# Each function starting with "test_" is run automatically.

import numpy as np
import pandas as pd
import xarray as xr

from ceres_covid_lw_cre import (
    area_weighted_mean,
    compare_to_baseline,
    make_monthly_anomalies,
    select_region,
    yearly_season_mean,
)

BASELINE = tuple(range(2003, 2020))


def make_fake_data(shift_2020=0.0, noise=0.0, seed=0):
    """Fake monthly data (2003-2021) on a coarse 10-degree grid.

    Every box follows the same seasonal cycle. Optionally add random noise
    and a constant shift to March-April 2020, so we know what the code
    should find.
    """
    rng = np.random.default_rng(seed)
    times = pd.date_range("2003-01-01", "2021-12-01", freq="MS")
    lat = np.arange(-85, 90, 10.0)
    lon = np.arange(-175, 180, 10.0)

    # Step 1: turn the pandas month and year indexes into plain numpy
    # arrays. This is the fix: pandas Index objects cannot be reshaped
    # with [:, None, None], but numpy arrays can.
    months = times.month.to_numpy()
    years = times.year.to_numpy()

    # Step 2: one number per month = seasonal cycle + random noise.
    values = 10 * np.sin(2 * np.pi * months / 12)
    values = values + rng.normal(0, noise, len(times))

    # Step 3: add the shift to March and April of 2020 only.
    shift_mask = (years == 2020) & np.isin(months, [3, 4])
    values = values + np.where(shift_mask, shift_2020, 0.0)

    # Step 4: copy the same number to every grid box
    # (shape becomes time x lat x lon).
    grid = values[:, None, None] * np.ones((len(times), len(lat), len(lon)))

    return xr.DataArray(
        grid,
        coords={"time": times, "lat": lat, "lon": lon},
        dims=("time", "lat", "lon"),
    )


def test_area_weighted_mean_of_constant_field_is_that_constant():
    data = make_fake_data()
    data = data * 0 + 5.0  # every value becomes 5
    result = area_weighted_mean(data)
    assert np.allclose(result.values, 5.0)


def test_area_weighting_counts_equator_more_than_poles():
    # Put 10 in the tropics (|lat| < 30) and 0 elsewhere.
    # The tropics cover half of Earth's area, so the mean should be ~5.
    lat = np.arange(-89.5, 90, 1.0)
    lon = np.arange(-179.5, 180, 1.0)
    field = xr.DataArray(
        np.where(np.abs(lat)[:, None] < 30, 10.0, 0.0) * np.ones((180, 360)),
        coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))
    assert np.isclose(float(area_weighted_mean(field)), 5.0, rtol=0.01)


def test_select_region_returns_only_requested_box():
    data = make_fake_data()
    region = select_region(data, (40, 60, -60, -10))
    assert region["lat"].min() >= 40 and region["lat"].max() <= 60
    assert region["lon"].min() >= -60 and region["lon"].max() <= -10


def test_seasonal_cycle_is_removed():
    # With no noise and no shift, every anomaly must be zero.
    series = area_weighted_mean(make_fake_data())
    anomalies = make_monthly_anomalies(series, BASELINE)
    assert np.allclose(anomalies.values, 0.0, atol=1e-9)


def test_injected_shift_is_recovered_exactly():
    # A shift of -1 in March-April 2020 must come back as -1.
    series = area_weighted_mean(make_fake_data(shift_2020=-1.0))
    anomalies = make_monthly_anomalies(series, BASELINE)
    yearly = yearly_season_mean(anomalies, (3, 4))
    assert np.isclose(float(yearly.sel(year=2020)), -1.0)
    assert np.isclose(float(yearly.sel(year=2019)), 0.0)


def test_large_shift_is_flagged_as_unusual():
    # Noise of 0.5 W m-2, shift of -5: this must be clearly detected.
    series = area_weighted_mean(make_fake_data(shift_2020=-5.0, noise=0.5))
    anomalies = make_monthly_anomalies(series, BASELINE)
    yearly = yearly_season_mean(anomalies, (3, 4))
    result = compare_to_baseline(yearly, BASELINE, 2020)
    assert result["z_score"] < -3
    assert result["p_value"] < 0.01
    assert abs(result["anomaly_w_m2"]) > result["min_detectable"]