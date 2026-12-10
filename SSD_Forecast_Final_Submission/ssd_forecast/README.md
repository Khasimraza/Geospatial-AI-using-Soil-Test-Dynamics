# Short-range forecasting of surface soil moisture and wilting-stress onset

USGS STF-SSM (1 km, 3-hourly), contiguous United States, 2019.

## Question

Can the state of surface soil moisture 1, 3 and 7 days ahead, and in particular
the onset of wilting stress (SSM below 0.10 m3/m3), be forecast from the recent
history of the field better than by assuming it stays the same?

Persistence is the reference every model has to beat. Day-to-day soil moisture is
highly autocorrelated, so a model that does not beat persistence has learned nothing
useful. All results are reported as skill relative to persistence, with bootstrap
confidence intervals.

## Pipeline

| Step | Notebook | Output | Time |
|---|---|---|---|
| 1 | `01_build_datacube.ipynb` | corrected cache in `E:\...\USGS\cache_v2` (4 km daily cube, 1 km monthly stats) | 20 to 40 min, once |
| 2 | `02_dataset_and_splits.ipynb` | split summary and map | 1 min |
| 3 | `03_baselines.ipynb` | persistence, damped persistence, gradient boosting | 10 min (fit) |
| 4 | `04_lstm.ipynb` | pixel LSTM | 10 min on GPU |
| 5 | `05_cnn.ipynb` | U-Net CNN | 5 min on GPU |
| 6 | `06_convlstm.ipynb` | ConvLSTM | 10 min on GPU |
| 7 | `07_evaluation.ipynb` | metrics, bootstrap intervals, evaluation figures | 5 min |
| 8 | `08_results_showcase.ipynb` | presentation figures, leaderboard, key findings | 3 min |
| 9 | `09_spatial_cv.ipynb` | robustness check: 5-fold spatial block cross-validation (`runs\robustness`) | 1.5 h on GPU |
| 10 | `10_seasonal_split.ipynb` | robustness check: one test month per season (Feb, May, Aug, Nov) | 1 h on GPU |

Notebooks 3 to 6 have a `RETRAIN` switch. With `RETRAIN = True` (default) every model is
trained from scratch. Set `RETRAIN = False` to load the saved models and forecasts in
`runs\` instead, which reproduces the reported results in minutes. Training uses a
CUDA GPU automatically when PyTorch has CUDA support, otherwise the CPU.

Outputs: one folder per model in `runs\` (`model.pt`, `history.csv`, `config.json`,
`pred_test.npy`), metrics in `runs\evaluation`, figures in `runs\figures` and
`runs\showcase`. After step 1, `..\analysis_v2_12months.ipynb` regenerates the
exploratory figures from the corrected cache.

Kernel: `.venv-notebook` (PyTorch with CUDA, scikit-learn, rasterio).

## Data correction

The GeoTIFFs carry no nodata tag. Cells outside CONUS land (ocean, Great Lakes,
Canada, Mexico) are written as exactly 0.0, about 41 percent of the 2,854 x 4,611 grid.
Treating these as observations counts them as wilting. The builder masks every value
that is not strictly positive. Corrected CONUS land statistics: mean SSM 0.273 in
January and 0.176 in September; wilting fraction about 7 percent in winter and 30 percent
at the August peak.

## Task definition

* Grid: daily mean of the eight 3-hourly fields, aggregated to 4 km (713 x 1,152 cells,
  483,538 land cells). A 4 km cell needs at least half of its 1 km cells observed.
* Input: 21 days of SSM history plus static fields derived from the training months only
  (per-cell mean, standard deviation, wilting frequency, AR(1) coefficient, coordinates).
  Day of year is deliberately excluded: Nov and Dec never occur in the fitting months, so
  any model using it would be extrapolating.
* Target: SSM at t+1, t+3, t+7 days. Every model predicts the change from the issue-day
  state, scaled per horizon, so an untrained network equals persistence.

## Leakage controls

* Temporal split on target dates: training targets up to 31 Aug, validation issue dates
  in Sep to Oct with targets inside that window, test issue dates in Nov to Dec.
* Normalisation constants and static features use training months only.
* Spatial blocking: 20 percent of 256 km blocks are held out from training entirely.
  A 52 km buffer around them is excluded from training and from evaluation, so no
  training target lies within 50 km of a held-out target.
* Model selection uses the validation months only: early stopping for the networks, the
  number of trees for gradient boosting. Each final model is then refit from scratch on
  Jan to Oct with the selected settings (same epochs and learning-rate trajectory), because
  Sep to Oct is the only fitting data that resembles the Nov to Dec wetting season. Damped
  persistence is fitted on the same Jan to Oct window. The test months are touched once,
  in notebook 07.

## Models

| Model | Context | Notes |
|---|---|---|
| Persistence | none | x(t+h) = x(t) |
| Damped persistence | per cell | x(t+h) = mu + phi^h (x(t) - mu), mu and phi fitted per cell on training months |
| Gradient boosting | per cell | scikit-learn HistGradientBoosting on 26 engineered features, one model per lead time |
| Pixel LSTM | temporal | 2 layers, 64 units, static features joined at the head |
| U-Net CNN | spatial | history stacked as channels, 2 down-sampling levels, trained on 256 km crops; learns a correction to damped persistence |
| ConvLSTM | spatio-temporal | recurrent at 8 km, 4 km decoder with skip connection; learns a correction to damped persistence |

Design note: an earlier configuration of the two spatial models learned the change from
persistence with 1,500 to 3,000 crops per epoch; it carried a strong drying bias in the
Nov to Dec wetting season (about -0.012 m3/m3 at 7 days). The final configuration learns a
correction to damped persistence with 12,000 (U-Net) and 6,000 (ConvLSTM) crops per epoch.
For the U-Net this removed the bias (-0.002) and doubled recovery F1, at the cost of fewer
onset detections.

The neural models are deliberately small enough to train on a laptop CPU.

## Metrics

Computed on identical issue days and land cells for every model, separately for
training locations (`seen`), held-out blocks (`unseen`) and all land.

* Continuous: RMSE, unbiased RMSE, bias, R2, MSE skill score against persistence,
  correlation of predicted and observed change.
* Stress (SSM below 0.10): F1, precision, recall, ROC-AUC on all cells; the same on the
  onset subset (not wilting at issue) and the recovery subset (wilting at issue).
  Persistence scores zero F1 on both by construction, so these isolate real
  predictive skill.
* Uncertainty: moving-block bootstrap over issue days (5-day blocks, 2,000 resamples) for
  RMSE, skill and paired RMSE difference against persistence.

## Results (test months Nov to Dec 2019, all CONUS land)

| Model | RMSE 1 / 3 / 7 d (m3/m3) | Skill vs persistence 1 / 3 / 7 d | Onset F1 7 d | Recovery F1 7 d |
|---|---|---|---|---|
| Persistence | 0.0160 / 0.0255 / 0.0312 | 0 / 0 / 0 | 0.00 | 0.00 |
| Damped persistence | 0.0158 / 0.0245 / 0.0301 | 2.5 / 7.2 / 7.2 % | 0.32 | 0.37 |
| Gradient boosting | **0.0151** / 0.0238 / **0.0293** | **10.7 / 12.8 / 11.8 %** | 0.24 | 0.23 |
| LSTM | 0.0152 / **0.0236** / **0.0293** | 10.1 / 14.1 / 11.7 % | 0.33 | 0.34 |
| U-Net CNN | 0.0157 / 0.0245 / 0.0304 | 3.3 / 7.1 / 4.9 % | 0.31 | **0.45** |
| ConvLSTM | 0.0159 / 0.0251 / 0.0321 | 1.0 / 2.8 / -5.7 % | **0.39** | 0.34 |

* Gradient boosting and the LSTM beat persistence by 10 to 14 percent at all three lead times,
  with 95 percent bootstrap intervals above zero.
* Skill holds in the held-out regions (gradient boosting 16.4 percent at 7 days); the spatial
  cross-validation below shows this region is easier than average, and only gradient boosting
  is stable across all regions.
* With soil moisture as the only dynamic input, a cell's own history carries most of the
  predictable signal; spatial context adds little. The ConvLSTM detects wilting onset best
  but over-predicts drying; the U-Net CNN is best at recovery after rewetting.
* Skill is weakest over the northern Plains and the Northeast, where frozen or snow-covered
  soils in Nov to Dec degrade satellite soil moisture.

Exact values, regional breakdowns and intervals: `runs\evaluation\metrics_test.csv`,
`metrics_summary.csv`, `bootstrap_ci_test.csv`; written findings: `runs\showcase\key_findings.md`.

## Robustness checks

Two further experiments test the main result. They answer different questions from the main
split, so all three are reported together rather than one being chosen on score.

**Spatial 5-fold cross-validation** (`09_spatial_cv.ipynb`): the 256 km blocks are split into
five groups, each held out once; fold 0 is the main held-out set. Skill vs persistence on
held-out cells, mean and standard deviation over folds:

| Model | 1 d | 3 d | 7 d | Folds beating persistence at 7 d |
|---|---|---|---|---|
| Damped persistence | 2.2 +/- 1.7 % | 6.8 +/- 3.8 % | 6.7 +/- 7.3 % | 4 of 5 |
| Gradient boosting | **10.4 +/- 1.7 %** | **12.7 +/- 2.1 %** | **12.5 +/- 2.3 %** | **5 of 5** |
| LSTM | 6.6 +/- 4.6 % | 10.1 +/- 6.2 % | 5.1 +/- 8.9 % | 3 of 5 |
| U-Net CNN | 2.7 +/- 4.1 % | 5.7 +/- 8.1 % | -2.1 +/- 12.1 % | 3 of 5 |
| ConvLSTM | -1.3 +/- 3.6 % | -1.1 +/- 6.5 % | -11.3 +/- 12.6 % | 1 of 5 |

Fold 0 (the main held-out set) is the easiest region for every model, so the single-split
numbers of the neural models are optimistic; gradient boosting is stable across regions.

**Season-balanced split** (`10_seasonal_split.ipynb`): one test month per season (Feb, May,
Aug, Nov), validation Apr and Oct, training on the other months, 7-day gap between training
and test targets, statistics refit on training months. All land, all intervals above zero:

| Model | 1 d | 3 d | 7 d | Onset F1 7 d |
|---|---|---|---|---|
| Damped persistence | 3.5 % | 9.1 % | 8.4 % | 0.20 |
| Gradient boosting | 9.7 % | 17.0 % | 18.1 % | 0.40 |
| LSTM | 8.1 % | 18.0 % | 18.8 % | 0.41 |
| U-Net CNN | 3.7 % | 14.6 % | 13.8 % | 0.45 |
| ConvLSTM | 5.8 % | 15.6 % | 13.9 % | 0.42 |

With every season represented in training, the drying bias largely disappears and the spatial
networks reach the level of the pixel models, with the best onset detection. Their weak main
results are therefore mainly a training-season effect. Skill is highest in August and lowest
in February (frozen soils).

**Overall:** gradient boosting is the most accurate and most stable forecaster in all three
experiments. The spatial networks detect wilting onset best but need training data that
covers all seasons.

## Known limitations

* No meteorological forcing. Rewetting is driven by rainfall that is not in the inputs,
  so recovery is expected to be much less predictable than dry-down onset. Adding
  precipitation forecasts is the most direct extension.
* One year of data: the test months (Nov to Dec) are a wetting season, while training
  covers the dry-down of spring and summer. This is a demanding out-of-season test; the
  season-balanced split quantifies its cost (about 6 points of skill at 7 days). Multi-year
  training would remove it.
* STF-SSM is itself a fused, gap-filled product, and its error characteristics carry
  into the targets.

## Package layout

```
ssd/config.py     paths, thresholds, split settings
ssd/datacube.py   single-pass GeoTIFF reader and cube builder (resumable)
ssd/data.py       dataset, statistics, temporal and spatial splits
ssd/features.py   pixel features for gradient boosting and the LSTM
ssd/baselines.py  persistence, damped persistence, gradient boosting
ssd/models.py     PixelLSTM, UNetCNN, ConvLSTMNet
ssd/train.py      training loops and full-grid inference
ssd/evaluate.py   metrics, bootstrap, per-cell skill
```

Paths can be overridden with the environment variables `SSD_RAW_DIR`, `SSD_CUBE_DIR`
and `SSD_RUN_DIR`. All random draws use seed 42.
