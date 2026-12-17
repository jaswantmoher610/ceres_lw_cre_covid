"""
ceres_covid_lw_cre.py

Question: does the 2020 aviation reduction show up in the CERES
top-of-atmosphere longwave cloud radiative effect (LW CRE)?

  1. Average LW CRE over a region (area-weighted).
  2. Remove the normal seasonal cycle, using only the baseline years.
  3. Average the anomalies over the chosen months (March-April) for each year.
  4. Compare 2020 (and 2021) with the spread of the baseline years.
"""

import logging
import os
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

logger = logging.getLogger(__name__)


# =====================================================================
# CONFIGURATION: all the settings you may want to change live here,
# so you never have to hunt for them inside the code.
# =====================================================================
@dataclass(frozen=True)
class Config:
    # Path to your CERES LW CRE file (monthly, 1 x 1 degree).
    ceres_path: str = (
        "CERES_EBAF_Edition4.2_200003-202407.nc"
    )
    # Name of the variable inside the NetCDF file.
    variable_name: str = "toa_cre_lw_mon"

    # Years used to build the "normal" seasonal cycle and its spread.
    # Pre-COVID only, so 2020 does not influence its own reference.
    baseline_years: tuple = tuple(range(2003, 2020))  # 2003 ... 2019

    # Years we want to test against the baseline.
    test_years: tuple = (2020, 2021)

    # Months to average. 3, 4 = March and April (as in your other work).
    # Try (4, 5) as well: air traffic fell most in April-May 2020.
    months: tuple = (3, 4)

    # Regions as (lat_min, lat_max, lon_min, lon_max), longitudes in
    # -180...180. THESE ARE ROUGH PLACEHOLDERS: replace them with the
    # exact boxes you use for your six regions.
    regions: dict = field(default_factory=lambda: {
        "North Atlantic": (40, 60, -60, -10),
        "Europe": (35, 60, -10, 30),
        "North America": (25, 50, -125, -70),
        "China": (20, 45, 100, 125),
        "Global": (-90, 90, -180, 180),  # sanity check: should show nothing
    })


    # Folder where the figures and the results table are saved.
    output_dir: str = "your/plot/directory"


# =====================================================================
# STEP 1: load the data and make it easy to work with
# =====================================================================
def load_ceres_variable(path, variable_name):
    """Open the NetCDF file and return one variable as a DataArray.

    Longitudes are converted from 0...360 to -180...180 and both lat and
    lon are sorted from small to large, so slicing regions is simple.
    """
    # Stop early with a clear message if the file is not there.
    if not os.path.exists(path):
        raise FileNotFoundError(f"File does not exist: {path}")

    # Open the file (lazy loading: data is read only when needed).
    dataset = xr.open_dataset(path, engine="netcdf4", cache=False)

    # Stop early if the variable name is wrong, and list the real names.
    if variable_name not in dataset.data_vars:
        raise KeyError(
            f"Variable '{variable_name}' not found. "
            f"Available variables: {list(dataset.data_vars)}"
        )
    data = dataset[variable_name]

    # Convert longitude 0...360 into -180...180.
    new_lon = ((data["lon"] + 180) % 360) - 180
    data = data.assign_coords(lon=new_lon)

    # Sort so that "slice(a, b)" always works with a < b.
    data = data.sortby("lon").sortby("lat")
    return data


def check_time_coverage(data, required_years, months):
    """Raise an error if any required (year, month) is missing.

    This catches the case where the file holds fewer time steps than
    you expect (your file name says '2tsteps', so it is worth checking).
    """
    # Make a set of every (year, month) pair that is in the file.
    years_in_file = data["time"].dt.year.values.tolist()
    months_in_file = data["time"].dt.month.values.tolist()
    present = set(zip(years_in_file, months_in_file))

    # List every required pair that is not there.
    missing = [
        (year, month)
        for year in required_years
        for month in months
        if (year, month) not in present
    ]
    if missing:
        raise ValueError(f"Missing (year, month) in the file: {missing}")


# =====================================================================
# STEP 2: regional average, weighted by grid-box area
# =====================================================================
def select_region(data, box):
    """Cut out a lat/lon box: box = (lat_min, lat_max, lon_min, lon_max)."""
    lat_min, lat_max, lon_min, lon_max = box
    region = data.sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max))

    # An empty region means the box does not match the grid.
    if region.sizes["lat"] == 0 or region.sizes["lon"] == 0:
        raise ValueError(f"Region {box} contains no grid boxes.")
    return region


def area_weighted_mean(data):
    """Average over lat and lon, weighting each box by cos(latitude).

    Boxes near the poles are smaller, so they count less. NaN values
    are ignored automatically.
    """
    weights = np.cos(np.deg2rad(data["lat"]))
    return data.weighted(weights).mean(dim=("lat", "lon"))


# =====================================================================
# STEP 3: anomalies = value minus the normal value for that calendar month
# =====================================================================
def make_monthly_anomalies(series, baseline_years):
    """Subtract the baseline-year average of each calendar month.

    series         : 1D monthly time series (one number per month)
    baseline_years : the years used to define "normal"
    """
    # Keep only the baseline years.
    is_baseline = series["time"].dt.year.isin(baseline_years)
    baseline_series = series.sel(time=is_baseline)

    # Average all Januaries, all Februaries, ... (12 numbers).
    climatology = baseline_series.groupby("time.month").mean("time")

    # Subtract that from every month of the full series.
    anomalies = series.groupby("time.month") - climatology
    return anomalies


def yearly_season_mean(anomalies, months):
    """Average the chosen months within each year (one number per year).

    Years in which one of the chosen months is missing are dropped,
    so a partial season never sneaks into the results.
    """
    # Keep only the chosen months (e.g. March and April).
    in_season = anomalies.sel(time=anomalies["time"].dt.month.isin(months))

    # Count the valid months per year and take the mean per year.
    valid_months_per_year = in_season.groupby("time.year").count()
    yearly_mean = in_season.groupby("time.year").mean()

    # Keep only years that have every requested month.
    complete_years = valid_months_per_year == len(months)
    return yearly_mean.where(complete_years, drop=True)


# =====================================================================
# STEP 4: is the test year unusual compared with the baseline years?
# =====================================================================
def compare_to_baseline(yearly, baseline_years, test_year):
    """Compare one year with the spread of the baseline years.

    Returns a dictionary with:
      anomaly_w_m2     : the test year's anomaly (W m-2)
      baseline_std     : year-to-year scatter of the baseline (W m-2)
      z_score          : anomaly measured in baseline standard deviations
      p_value          : two-sided p-value (does the year fit the baseline?)
      min_detectable   : smallest anomaly that would be 'significant' at
                         95 % in this region (W m-2). If a contrail signal
                         is smaller than this, we cannot see it here.
    """
    # Baseline values: one number per baseline year.
    baseline_values = yearly.sel(year=list(baseline_years)).values
    n_years = len(baseline_values)
    baseline_mean = baseline_values.mean()
    baseline_std = baseline_values.std(ddof=1)  # ddof=1: sample std

    # The value for the year we are testing.
    test_value = float(yearly.sel(year=test_year))

    # A new year is compared to the baseline with a t-test whose
    # spread includes the uncertainty of the baseline mean itself.
    spread = baseline_std * np.sqrt(1 + 1 / n_years)
    t_stat = (test_value - baseline_mean) / spread
    p_value = 2 * stats.t.sf(abs(t_stat), df=n_years - 1)

    # Smallest anomaly that would reach 95 % significance.
    t_critical = stats.t.ppf(0.975, df=n_years - 1)
    min_detectable = t_critical * spread

    return {
        "year": test_year,
        "anomaly_w_m2": test_value,
        "baseline_mean": baseline_mean,
        "baseline_std": baseline_std,
        "z_score": (test_value - baseline_mean) / baseline_std,
        "p_value": p_value,
        "min_detectable": min_detectable,
    }


# =====================================================================
# STEP 5: plotting
# =====================================================================
def plot_region(yearly, region_name, results, config, save_path):
    """Plot yearly anomalies with the baseline +-1 and +-2 sigma bands."""
    # Use the first result for the baseline numbers (same for all years).
    mean = results[0]["baseline_mean"]
    std = results[0]["baseline_std"]

    fig, ax = plt.subplots(figsize=(9, 4))

    # Shaded bands showing the normal year-to-year scatter.
    ax.axhspan(mean - 2 * std, mean + 2 * std, color="0.9", label="baseline ±2σ")
    ax.axhspan(mean - std, mean + std, color="0.75", label="baseline ±1σ")

    # Anomaly for every year (grey), then the test years in red.
    ax.plot(yearly["year"], yearly, "o-", color="k", label="yearly anomaly")
    test_data = yearly.sel(year=list(config.test_years))
    ax.plot(test_data["year"], test_data, "o", color="red", markersize=9,
            label="test years")

    ax.set_ylabel("LW CRE anomaly (W m$^{-2}$)")
    month_text = ", ".join(str(m) for m in config.months)
    ax.set_title(f"{region_name}: months {month_text}, anomaly vs "
                 f"{config.baseline_years[0]}-{config.baseline_years[-1]}")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.show(fig)


# =====================================================================
# MAIN: run everything for every region
# =====================================================================
def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = Config()
    os.makedirs(config.output_dir, exist_ok=True)

    # Load the data and check that every needed month is present.
    ceres = load_ceres_variable(config.ceres_path, config.variable_name)
    all_years = list(config.baseline_years) + list(config.test_years)
    check_time_coverage(ceres, all_years, config.months)
    logger.info("Loaded %s with %d time steps", config.variable_name,
                ceres.sizes["time"])

    all_results = []  # one dictionary per (region, test year)

    for region_name, box in config.regions.items():
        logger.info("Processing region: %s", region_name)

        # Regional monthly time series (one number per month).
        region_data = select_region(ceres, box)
        region_series = area_weighted_mean(region_data).load()

        # Anomalies, then one number per year (March-April mean).
        anomalies = make_monthly_anomalies(region_series, config.baseline_years)
        yearly = yearly_season_mean(anomalies, config.months)

        # Compare each test year with the baseline.
        region_results = []
        for test_year in config.test_years:
            result = compare_to_baseline(yearly, config.baseline_years, test_year)
            result["region"] = region_name
            region_results.append(result)
            all_results.append(result)
            logger.info(
                "  %d: anomaly %+.2f W m-2 | z = %+.2f | p = %.2f | "
                "smallest detectable ±%.2f W m-2",
                test_year, result["anomaly_w_m2"], result["z_score"],
                result["p_value"], result["min_detectable"],
            )

        # Save one figure per region.
        file_name = region_name.lower().replace(" ", "_") + ".png"
        plot_region(yearly, region_name, region_results, config,
                    os.path.join(config.output_dir, file_name))

    # Save all numbers in one table so that results are easy to share.
    table = pd.DataFrame(all_results)
    table_path = os.path.join(config.output_dir, "results.csv")
    table.to_csv(table_path, index=False)
    logger.info("Saved results table to %s", table_path)


if __name__ == "__main__":
    main()