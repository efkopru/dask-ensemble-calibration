# S2S Ensemble Calibration with Dask

By [Esad Kopru](https://www.ekopru.com/). Reuse only with credit: see [Credit and reuse](#credit-and-reuse).

[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Active-green.svg)](https://efkopru.github.io/dask-ensemble-calibration/)

This repository uses **Dask** arrays to calibrate a simulated ensemble forecast chunk by chunk, as a small example of subseasonal-to-seasonal (S2S) calibration. S2S forecasts look weeks to months ahead. An ensemble is a set of forecasts of the same day, called members. The project removes a systematic warm bias, widens an ensemble spread that is too narrow, and checks the result with rank histograms and the CRPS, an error score for ensembles.

All data are simulated: 1,000 days, 10 stations, and 50 members, about 2 MB. There are no start dates and no lead times, and the simulated forecast follows the weather of the same day far better than a real S2S forecast could.

<div align="center">
  <img src="notebooks/assets/rank_histograms.png" alt="Three rank histograms: the raw ensemble piles up at the left end, after the bias correction the histogram is U-shaped, after both steps it is close to flat" width="900">
</div>

*Each chart counts how many of the 50 members lie below the observation. In a reliable ensemble every count is equally likely, so the chart is flat.*

## Results Page and Notebook
The executed notebook, with the Dask steps, rank histograms, spread and error charts, and a time series, is available on GitHub Pages:
👉 **[View the Results, Plots, and Outputs](https://efkopru.github.io/dask-ensemble-calibration/)**

---

## Results

| Ensemble | CRPS | RMSE of the mean | Spread |
| --- | ---: | ---: | ---: |
| Raw | 2.289 °C | 2.65 °C | 0.40 °C |
| After the bias correction | 0.518 °C | 0.85 °C | 0.40 °C |
| **After both steps** | **0.474 °C** | **0.85 °C** | **0.85 °C** |
| Climate (no forecast) | 0.574 °C | 1.03 °C | 1.01 °C |

Smaller is better for the CRPS (continuous ranked probability score) and for the RMSE (root mean square error). The spread should be as large as the RMSE. CRPS and spread are corrected for the limited number of members. The scores are for days 61 to 1,000.

Removing the bias brings most of the gain. Widening the spread by a factor of 2.08 on average then makes it match the error, which a reliable ensemble needs. The last row is the reference: an ensemble that knows the simulated climate, but no forecast. The raw ensemble is far worse than that, and the calibrated one is 17% better.

The correction of a day uses only days before it: 30 for the bias and up to 60 for the spread. It does not pull unusually warm or cold forecasts back toward the normal: compared with the normal for the day, the warmest and the coldest third of the calibrated forecasts are still 0.5 °C too extreme on average.

---

## Project Overview

Dynamical weather and climate forecasting models (like NOAA's CFSv2) run multiple simulations (ensemble members) from slightly perturbed initial conditions to quantify forecast uncertainty. However, raw ensembles often suffer from two systematic issues, and the simulated ensemble has both:
1. **Systematic Bias**: The ensemble mean deviates consistently from observations (e.g., constant temperature offset).
2. **Underdispersion**: The ensemble spread (how far the members lie from their mean) is too small, causing the forecast to be overconfident and frequently miss the actual observation.

This project implements a two-step calibration with **Dask Arrays**, works in chunks, and checks the result:
- **Rolling Bias Correction**: Subtracts the mean error of the past 30 days from the ensemble mean.
- **Spread Calibration (Variance Inflation)**: Scales the members around their mean so that the ensemble spread matches the error (RMSE) of the past 30 days.
- **Work in Chunks**: The arrays are split into chunks along time and stations; all members of a day stay together. `map_overlap` gives each chunk the 30 days before it, so the rolling windows are also correct at the chunk borders.
- **Verification**: Evaluates the result with **Rank Histograms** (Talagrand diagrams), the **Continuous Ranked Probability Score (CRPS)**, and a comparison of spread and error.

Chunks matter for ensembles that do not fit into memory. This example is small, so plain NumPy would do. Large data and speed were not tested.

---

## Repository Structure

- **`src/`**: Contains the pipeline code [`dask_ensemble_calibration.py`](src/dask_ensemble_calibration.py).
- **`notebooks/`**: Contains the Jupyter notebook [`dask_ensemble_calibration.ipynb`](notebooks/dask_ensemble_calibration.ipynb) and its charts in `notebooks/assets/`.
- **`index.html`**: The fully executed and compiled notebook served on GitHub Pages.

---

## Getting Started

### Prerequisites
- Python 3.10+
- Dask
- Matplotlib
- Pandas
- NumPy
- Jupyter Notebook / Jupytext

### Running the Pipeline
You can run the script directly. It writes its charts to `assets/` and shows them; close each chart window to continue:
```bash
python src/dask_ensemble_calibration.py
```
Or view and run the notebook:
```bash
jupyter notebook notebooks/dask_ensemble_calibration.ipynb
```

## Credit and reuse

© 2026 Esad Kopru. Reuse only with credit. You may quote, copy, share, or adapt any part of this work, including its code, text, figures, and the notebook with its web page, only with this reference:

> Esad Kopru, *S2S Ensemble Calibration with Dask*, 2026, https://github.com/efkopru/dask-ensemble-calibration

[LICENSE.md](LICENSE.md) has the full rules, and lists the material from others that needs its own credit.
