# Copyright 2026 Esad Kopru, https://github.com/efkopru/dask-ensemble-calibration. Reuse only with credit: see LICENSE.md.
# %% [markdown]
# # S2S Ensemble Calibration with Dask
# 
# By Esad Kopru, 2026. Reuse only with credit: Esad Kopru, S2S Ensemble Calibration with Dask, 2026, https://github.com/efkopru/dask-ensemble-calibration
# 
# **Using Dask arrays to calibrate a simulated ensemble forecast chunk by chunk.**
# 
# An ensemble forecast is a set of forecasts of the same day, called members. We correct the systematic warm bias of an ensemble and widen its spread, which is too narrow (Variance Inflation), with Dask Arrays. We check the result with Rank Histograms (Talagrand diagrams) and the Continuous Ranked Probability Score (CRPS). All data are simulated.

# %% [code]
import numpy as np
import dask
import dask.array as da
import matplotlib.pyplot as plt
import pandas as pd
import os

# Ensure output directory exists
os.makedirs("assets", exist_ok=True)

# Set random seeds for reproducibility
np.random.seed(42)

# One color per step in every chart
COLORS = {"raw": "#f47230", "bias": "#8a8f94", "calibrated": "#257de0"}

# %% [markdown]
# ## 1. Simulated Ensemble Data
# We simulate daily temperatures at 10 stations and a forecast ensemble for them:
# - **Truth (Observations)**: 1,000 days. A seasonal cycle, a fixed offset per station, and weather, that is, warm and cold spells that last a few days.
# - **Raw Ensemble**: 50 members per day and station. They contain 80% of the weather of the same day, and two errors that are typical of ensemble forecasts:
#   1. A systematic warm bias of 2.5 °C.
#   2. **Underdispersion**: all members share a forecast error (standard deviation 0.8 °C) that the ensemble does not know about. The members differ by only 0.4 °C, so the ensemble is overconfident.
# 
# There are no start dates and no lead times, so the correction may use the days just before. A real subseasonal-to-seasonal (S2S) forecast is made weeks ahead. It follows the weather far less closely, and its correction is fitted on past forecasts for the same lead time (hindcasts).

# %% [code]
NUM_DAYS = 1000
NUM_STATIONS = 10
NUM_MEMBERS = 50

def generate_ensemble_data(days, stations, members):
    # Seasonal cycle and station offsets
    time = np.arange(days)
    seasonal_cycle = 15 + 10 * np.sin(2 * np.pi * time / 365)
    station_offsets = np.linspace(-5, 5, stations)
    climate = seasonal_cycle[:, np.newaxis] + station_offsets # (days, stations)
    
    # Weather (AR1 process): each day keeps 80% of the day before and adds a new random step
    weather = np.zeros((days, stations))
    weather[0] = np.random.randn(stations)
    for t in range(1, days):
        weather[t] = 0.8 * weather[t - 1] + 0.6 * np.random.randn(stations)
    obs = climate + weather
    
    # Raw ensemble: warm bias, 80% of the weather, an error shared by all members, and a small spread
    shared_error = np.random.randn(days, stations) * 0.8
    ensemble_center = climate + 2.5 + 0.8 * weather + shared_error
    ensemble = ensemble_center[:, :, np.newaxis] + np.random.randn(days, stations, members) * 0.4
    
    return obs.astype(np.float32), ensemble.astype(np.float32), climate

obs_np, ensemble_np, climate_np = generate_ensemble_data(NUM_DAYS, NUM_STATIONS, NUM_MEMBERS)
print(f"Generated observations shape: {obs_np.shape}")
print(f"Generated ensemble shape: {ensemble_np.shape} ({ensemble_np.nbytes / 1e6:.0f} MB)")

# %% [markdown]
# ## 2. Initializing Dask Arrays
# We load the data into **Dask Arrays** that are split into chunks along time and stations. All 50 members of a day stay in one chunk, because both steps need them together. Dask first builds a graph of the steps and computes nothing. It then works through the graph, several chunks at a time.
# 
# Chunks are meant for ensembles that do not fit into memory. This one is small (2 MB), so plain NumPy would do; the example shows how the method is written for chunks.

# %% [code]
# Chunking: 250 days, 5 stations, all 50 members
dask_ensemble = da.from_array(ensemble_np, chunks=(250, 5, NUM_MEMBERS))
dask_obs = da.from_array(obs_np, chunks=(250, 5))

print(f"Dask ensemble chunk sizes: {dask_ensemble.chunks}")

# %% [markdown]
# ## 3. Ensemble Calibration in Chunks (Variance Inflation)
# We implement a two-step calibration. Both steps use only days before the one they correct:
# 1. **Rolling Bias Correction**: Compute the error of the ensemble mean over the past 30 days and subtract it.
# 2. **Spread Calibration (Variance Inflation)**: Scale the distance of the members from their mean so that the spread matches the error (RMSE) that the corrected mean had over the past 30 days.
# 
# The first days of a chunk need days from the chunk before. Dask's `map_overlap` hands them over.

# %% [code]
WINDOW = 30

def mean_of_past_days(block):
    """Mean of the 30 days before each day; the day itself is not used."""
    return pd.DataFrame(block).shift(1).rolling(WINDOW, min_periods=1).mean().to_numpy(dtype=block.dtype)

def past_mean(array):
    """Apply mean_of_past_days to each chunk, with 30 more days from the chunk before."""
    return da.map_overlap(mean_of_past_days, array, depth={0: (WINDOW, 0), 1: 0}, boundary="none", dtype=array.dtype)

# Ensemble mean and variance
ensemble_mean = dask_ensemble.mean(axis=2) # (days, stations)
ensemble_var = dask_ensemble.var(axis=2, ddof=1)

# Step 1: subtract the mean error of the past 30 days
bias = past_mean(ensemble_mean - dask_obs)
corrected_mean = ensemble_mean - bias

# Step 2: scale the spread to the error of the corrected mean over the past 30 days
# (M + 1) / M accounts for the limited number of members
past_error_sq = past_mean((corrected_mean - dask_obs) ** 2)
past_var = past_mean(ensemble_var) * (NUM_MEMBERS + 1) / NUM_MEMBERS
alpha = da.sqrt(past_error_sq / past_var)

deviations = dask_ensemble - ensemble_mean[:, :, np.newaxis]
bias_corrected_ensemble = corrected_mean[:, :, np.newaxis] + deviations
calibrated_ensemble = corrected_mean[:, :, np.newaxis] + alpha[:, :, np.newaxis] * deviations

# Run the graph
bias_corrected_np, calibrated_np, alpha_np = dask.compute(bias_corrected_ensemble, calibrated_ensemble, alpha)

# The first 60 days only fill the two windows and are not scored
FIRST_DAY = 60
print(f"Factor on the spread: {alpha_np[FIRST_DAY:].mean():.2f} on average ({alpha_np[FIRST_DAY:].min():.2f} to {alpha_np[FIRST_DAY:].max():.2f})")

# %% [markdown]
# ## 4. Probabilistic Verification Metrics
# We compare the raw ensemble, the ensemble after the bias correction, and the ensemble after both steps:
# 1. **Continuous Ranked Probability Score (CRPS)**: The error of the whole ensemble, in °C. It rewards an ensemble that is close to the observation and as wide as it should be (smaller is better).
# 2. **RMSE and spread**: The RMSE (root mean square error) is the typical error of the ensemble mean. The spread is the typical distance of the members from their mean. In a reliable ensemble the two are equal.
# 3. **Rank Histogram (Talagrand Diagram)**: Counts how many members lie below the observation. For a reliable ensemble every count is equally likely, so the histogram is flat. An ensemble that is too narrow gives a U-shape. An ensemble that is too warm gives a pile at the left end. A flat histogram alone does not prove that an ensemble is reliable: errors on warm and on cold days can cancel out.
# 
# The reference is a **climate** ensemble. It knows the season, the station, and how much the weather varies, but no forecast. A forecast is only worth using if it is better than that.

# %% [code]
def empirical_crps(ensemble, obs):
    """Fair ensemble CRPS, averaged over all days and stations."""
    members = ensemble.shape[-1]
    ordered = np.sort(ensemble, axis=-1)
    weights = 2 * np.arange(1, members + 1) - members - 1
    error = np.abs(ensemble - obs[..., np.newaxis]).mean(axis=-1)
    differences = (ordered * weights).sum(axis=-1) / (members * (members - 1))
    return (error - differences).mean()

def rmse_of_mean(ensemble, obs):
    return np.sqrt(np.mean((ensemble.mean(axis=-1) - obs) ** 2))

def spread(ensemble):
    members = ensemble.shape[-1]
    return np.sqrt(ensemble.var(axis=-1, ddof=1).mean() * (members + 1) / members)

def compute_ranks(ensemble, obs):
    # Count how many members are less than the observation
    return np.sum(ensemble < obs[..., np.newaxis], axis=-1).ravel()

obs_scored = obs_np[FIRST_DAY:]
ensembles = {
    "raw": ("Raw ensemble", ensemble_np[FIRST_DAY:]),
    "bias": ("After bias correction", bias_corrected_np[FIRST_DAY:]),
    "calibrated": ("After both steps", calibrated_np[FIRST_DAY:]),
}
for name, ensemble in ensembles.values():
    crps = empirical_crps(ensemble, obs_scored)
    print(f"{name:22s} CRPS {crps:.3f} °C   RMSE {rmse_of_mean(ensemble, obs_scored):.2f} °C   spread {spread(ensemble):.2f} °C")

# Reference without a forecast: the simulated climate, with members as far apart as the weather varies (1 °C)
weather_only = np.random.randn(NUM_DAYS - FIRST_DAY, NUM_STATIONS, NUM_MEMBERS)
climate_ensemble = climate_np[FIRST_DAY:, :, np.newaxis] + weather_only
print(f"{'Climate (no forecast)':22s} CRPS {empirical_crps(climate_ensemble, obs_scored):.3f} °C   "
      f"RMSE {rmse_of_mean(climate_ensemble, obs_scored):.2f} °C   spread {spread(climate_ensemble):.2f} °C")

# Sort the calibrated forecasts by their distance from the climate: mean error of the coldest and the warmest third
calibrated_mean = ensembles["calibrated"][1].mean(axis=2)
anomaly = calibrated_mean - climate_np[FIRST_DAY:]
error = calibrated_mean - obs_scored
low, high = np.quantile(anomaly, [1 / 3, 2 / 3])
print(f"After both steps, mean error of the coldest third compared with the climate {error[anomaly < low].mean():+.2f} °C, of the warmest third {error[anomaly > high].mean():+.2f} °C")

# %% [markdown]
# ## 5. Visualizations

# %% [code]
# 1. Rank Histograms
fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
notes = {"raw": "piled up at the left: too warm", "bias": "U-shape: too narrow", "calibrated": "close to flat"}
for ax, (key, (name, ensemble)) in zip(axes, ensembles.items()):
    ranks = compute_ranks(ensemble, obs_scored)
    ax.hist(ranks, bins=np.arange(NUM_MEMBERS + 2) - 0.5, density=True, color=COLORS[key], edgecolor='white', linewidth=0.5)
    ax.axhline(1.0 / (NUM_MEMBERS + 1), color='black', linestyle='--', linewidth=1.2, label='Ideal (flat)')
    ax.set_title(f"{name}\n({notes[key]})", fontsize=12)
    ax.set_xlabel("Members below the observation")
    ax.grid(True, alpha=0.3)
axes[1].set_ylim(0, 0.2)
axes[2].set_ylim(0, 0.2)
axes[0].set_ylabel("Relative frequency (first chart: other scale)")
axes[2].legend()
fig.suptitle("Rank Histograms (Talagrand Diagrams), Simulated Data", fontsize=14)
plt.savefig("assets/rank_histograms.png", bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Spread-Skill Relationship
# In a reliable ensemble the spread matches the error of the ensemble mean. The charts show both as 30-day averages over all stations.

# %% [code]
def smooth(daily_mean_square):
    return np.sqrt(pd.Series(daily_mean_square).rolling(30, center=True).mean())

days_scored = np.arange(FIRST_DAY, NUM_DAYS)
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True, layout="constrained")
for ax, (key, (name, ensemble)) in zip(axes, ensembles.items()):
    error_sq = np.mean((ensemble.mean(axis=2) - obs_scored) ** 2, axis=1)
    var = np.mean(ensemble.var(axis=2, ddof=1), axis=1) * (NUM_MEMBERS + 1) / NUM_MEMBERS
    ax.plot(days_scored, smooth(error_sq), label="RMSE of the ensemble mean", color="black", linewidth=2)
    ax.plot(days_scored, smooth(var), label="Ensemble spread", color=COLORS[key], linestyle='--', linewidth=2.5)
    ax.set_title(name, fontsize=12)
    ax.set_xlabel("Day")
    ax.set_ylim(0, 3)
    ax.legend(loc="upper right" if key != "raw" else "center right")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("Temperature (°C)")
fig.suptitle("Spread and Error of the Ensemble, Simulated Data", fontsize=14)
plt.savefig("assets/spread_skill.png", bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Time Series at One Station
# A 100-day window at one station: the range of all members before and after the calibration, and the observations.

# %% [code]
station = 0
window = slice(200, 300)
t_slice = np.arange(NUM_DAYS)[window]

plt.figure(figsize=(14, 6))
for name, ensemble, color in [("Raw ensemble", ensemble_np, COLORS["raw"]), ("Calibrated ensemble", calibrated_np, COLORS["calibrated"])]:
    sample = ensemble[window, station]
    inside = np.mean((obs_np[window, station] >= sample.min(axis=1)) & (obs_np[window, station] <= sample.max(axis=1)))
    plt.fill_between(t_slice, sample.min(axis=1), sample.max(axis=1), color=color, alpha=0.25, label=f"{name}: range of all members")
    plt.plot(t_slice, sample.mean(axis=1), color=color, linewidth=1.5, label=f"{name}: mean")
    print(f"{name}: {100 * inside:.0f} of 100 observations lie inside the range")
plt.plot(t_slice, obs_np[window, station], color='black', linewidth=2.5, label="Observation (simulated truth)")
plt.title("100 Days at One Station, Simulated Data")
plt.xlabel("Day")
plt.ylabel("Temperature (°C)")
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.savefig("assets/timeseries_sample.png", bbox_inches='tight')
plt.show()

# %% [markdown]
# ## Conclusion
# The bias correction does most of the work: it lowers the CRPS from 2.289 to 0.518 °C. The ensemble is then still too narrow, with a spread of 0.40 °C against an error of 0.85 °C. Widening it by a factor of 2.08 on average makes the two equal, brings the rank histogram close to flat, and lowers the CRPS to 0.474 °C.
# 
# The climate alone, without a forecast, has a CRPS of 0.574 °C. So the raw ensemble is far worse than no forecast at all, and the calibrated one is 17% better.
# 
# The method has a limit: it does not pull unusually warm or cold forecasts back toward the normal. Compared with the normal for the day, the warmest and the coldest third of the calibrated forecasts are still 0.5 °C too extreme on average.
# 
# The calibration steps are written for chunks. So they could also run on an ensemble that is larger than memory, if it is read from files and written to files chunk by chunk. This script keeps its small, simulated ensemble in memory: neither large data nor speed was tested.
