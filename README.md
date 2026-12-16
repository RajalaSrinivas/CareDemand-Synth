# CareDemand-Synth: A Synthetic Multi-Channel Demand Benchmark for Healthcare Laboratory Contact Centers

CareDemand-Synth is an open, reproducible benchmark of **synthetic** hourly contact volumes for four channels (phone, email, patient portal and fax) of a healthcare laboratory contact center, from 1 January 2024 to 31 March 2026 (27 months). It accompanies the paper:

> Rajala, S. "Forecasting Multi-Channel Demand for Staffing Healthcare Laboratory Contact Centers: An Open Synthetic Benchmark with Result-Inquiry Drivers and Erlang C Evaluation." (under review)

**All data are synthetic.** They were produced by a parameterized simulator. No real, proprietary or confidential data were used.

## Contents

| File | Description |
|---|---|
| `hourly_contacts_seed{1..5}.csv` | Hourly contact counts per channel. Columns: `timestamp`, `phone`, `email`, `portal`, `fax`. 19,704 rows per file. |
| `daily_drivers_seed{1..5}.csv` | Daily drivers. Columns: `date`, `specimen_draws`, `flu_index` (0–1), `holiday` (0/1), `post_holiday` (0/1), `portal_outage` (0/1). 821 rows per file. |
| `caredemand_benchmark.py` | Data generator (`make_data`), feature construction (`build`) and benchmark models (`run_seed`). |

Seeds 1–5 are five independent replicates generated with the same parameters.

## How the data are generated

- **Specimen draws** follow a day-of-week pattern, a trend, an influenza effect, holiday closures and post-holiday catch-up.
- **Result inquiries** arrive 1, 2 and 3 days after specimen collection (weights 0.50, 0.35, 0.15).
- **Channel effects:** each channel has its own baseline, weekly pattern, trend (portal growth, fax decline), influenza sensitivity and intraday profile.
- **Portal outages:** on 12 random days the portal drops to 30% of its volume and part of its traffic moves to phone.
- **Arrivals** are doubly stochastic Poisson: shared and channel-specific gamma daily shocks make them overdispersed and correlated across channels.

The paper (Table 1) and the code give the full parameters.

## Benchmark task

Day-ahead hourly forecasting: at the end of day d−1, forecast the 24 hourly counts of day d.
- Training period: 29 Jan 2024 – 30 Sep 2025
- Test period: 1 Oct 2025 – 31 Mar 2026

Models included: seasonal naive (1 week and 4-week average), ridge regression (with and without healthcare drivers), Poisson gradient boosting (per channel and pooled across channels), and an equal-weight ensemble. Forecasts are also evaluated in staffing terms with the Erlang C model (AHT 360 s, 80/20 service level).

## Reproduce

Requirements: Python 3.9+, `numpy`, `pandas`, `scikit-learn`.

```bash
python caredemand_benchmark.py
```

This regenerates the five replicates and runs all models, saving predictions to `bench_results.pkl`.

## License

- Code: MIT License
- Data: Creative Commons Attribution 4.0 International (CC BY 4.0)

## Citation

If you use CareDemand-Synth, please cite the paper above and this dataset:

> Rajala, S. (2026). CareDemand-Synth: A Synthetic Multi-Channel Demand Benchmark for Healthcare Laboratory Contact Centers (v1.1) [Data set and code]. Zenodo. https://doi.org/10.5281/zenodo.25270893 (DOI of v1.1, to be updated)

## Contact

Srinivasulu Rajala — srinivasulu.rajala@ieee.org — ORCID 0009-0000-8927-9340
