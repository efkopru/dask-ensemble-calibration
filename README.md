# Dask-Accelerated S2S Ensemble Calibration

By [Esad Kopru](https://www.ekopru.com/). Reuse only with credit: see [Credit and reuse](#credit-and-reuse).

[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Active-green.svg)](https://efkopru.github.io/dask-ensemble-calibration/)

This repository demonstrates the use of **Dask** for high-performance, parallel calibration of subseasonal-to-seasonal (S2S) ensemble forecasts. It shows how out-of-core multidimensional array operations can be leveraged to correct systematic biases and calibrate forecast uncertainty across large geographical domains and multi-member ensembles.

## Live Demo & Interactive Notebook
The complete execution of the pipeline, including Dask graph computations, rank histograms, spread-skill comparison plots, and a timeseries analysis, is available on GitHub Pages:
👉 **[View the Live Results, Plots, and Outputs](https://efkopru.github.io/dask-ensemble-calibration/)**

---

## Project Overview

Dynamical weather and climate forecasting models (like NOAA's CFSv2) run multiple simulations (ensemble members) from slightly perturbed initial conditions to quantify forecast uncertainty. However, raw ensembles suffer from two key systematic issues:
1. **Systematic Bias**: The ensemble mean deviates consistently from observations (e.g., constant temperature offset).
2. **Underdispersion**: The ensemble spread (variance among members) is too narrow, causing the forecast to be overconfident and frequently miss the actual observation.

This project implements a parallelized **Decoupled Variance Inflation** calibration algorithm using **Dask Arrays**:
- **Rolling Bias Correction**: Corrects the ensemble mean using a sliding time-window error calculation.
- **Spread Calibration**: Rescales the variance of the members around the mean so that the ensemble spread matches the actual Root-Mean-Square Error (RMSE) of the ensemble mean.
- **Verification**: Evaluates performance using **Rank Histograms** (Talagrand diagrams) and the **Continuous Ranked Probability Score (CRPS)**.

---

## Repository Structure

- **`src/`**: Contains the pipeline code [`dask_ensemble_calibration.py`](src/dask_ensemble_calibration.py).
- **`notebooks/`**: Contains the Jupyter notebook [`dask_ensemble_calibration.ipynb`](notebooks/dask_ensemble_calibration.ipynb).
- **`assets/`**: Generated plots and visualizations.
- **`index.html`**: The fully executed and compiled notebook served on GitHub Pages.

---

## Getting Started

### Prerequisites
- Python 3.10+
- Dask
- Matplotlib
- Seaborn
- Pandas
- NumPy
- Jupyter Notebook / Jupytext

### Running the Pipeline
You can run the script directly:
```bash
python src/dask_ensemble_calibration.py
```
Or view and run the notebook:
```bash
jupyter notebook notebooks/dask_ensemble_calibration.ipynb
```

## Credit and reuse

© 2026 Esad Kopru. Reuse only with credit. You may quote, copy, share, or adapt any part of this work, including its code, text, figures, and the notebook with its web page, only with this reference:

> Esad Kopru, *Dask-Accelerated S2S Ensemble Calibration*, 2026, https://github.com/efkopru/dask-ensemble-calibration

[LICENSE.md](LICENSE.md) has the full rules, and lists the material from others that needs its own credit.
