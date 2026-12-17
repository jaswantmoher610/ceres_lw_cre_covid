# Did the 2020 aviation reduction show up in CERES longwave cloud radiative effect?

A small, tested Python analysis of CERES top-of-atmosphere longwave cloud
radiative effect (LW CRE). It asks whether March-April 2020, when air traffic
fell sharply, stands out against 2003-2019 in regions with heavy air traffic.

## Method
1. Average LW CRE over a region, weighting each grid box by cos(latitude).
2. Remove the seasonal cycle using baseline years 2003-2019 only.
3. Average the anomalies over March-April for each year.
4. Compare 2020 and 2021 with the baseline year-to-year spread (t-test) and
   report the smallest anomaly this region could detect at 95 % confidence.


## Data
Not included. Download CERES monthly TOA data from NASA's Atmospheric Science
Data Center: https://ceres.larc.nasa.gov/data/ . The script expects a NetCDF
file with the variable `toa_cre_lw_mon`, monthly, 1 x 1 degree, 2003-2021 or
longer. Set `ceres_path` in the `Config` block of `ceres_covid_lw_cre.py`.

## Usage
```
conda env create -f environment.yml
conda activate ceres-lw-cre
python ceres_covid_lw_cre.py     # figures and results.csv in ceres_covid_output/
pytest                           # unit tests on synthetic data
```

## Results
No detectable signal as 2020 data stays within the 2 std varibility



## Limitations
- LW CRE includes all clouds, so natural variability (for example ENSO) is
  large compared with any expected contrail signal.
- Air traffic fell most in April-May 2020, so March is only partly affected.
- The baseline uses a constant climatology (no trend removal).
- One test year per region: a case study, not an attribution.
- Region boxes are approximate.

## Tests
The tests build synthetic data with a known answer (constant field, area
weighting, seasonal cycle removal, an injected shift that must be recovered),
so they run without any CERES data.

## Licence
MIT.
