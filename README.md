# Temperature Prediction with XGBoost

A machine-learning model that estimates the daily average temperature (T2M) in Egypt from date and weather conditions, served through a Flask REST API in Docker on Hugging Face Spaces.

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/HagerMaher/Climate_change_AI/Predict) · **API endpoint:** `POST /predict`

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Method](#method)
4. [Results](#results)
5. [API Usage](#api-usage)
6. [Run Locally](#run-locally)
7. [Project Structure](#project-structure)
8. [Limitations](#limitations)
9. [Future Work](#future-work)
10. [Author](#author)

## Overview

This project is part of a larger climate platform (web + mobile) that predicts temperature and analyzes its impact on crops, electricity, and sea levels. Here I:

- collected and explored 10 years of daily climate data for Egypt,
- compared three models (Linear Regression, XGBoost, CNN),
- selected the best one (XGBoost) and deployed it as a REST API.

## Dataset

- **Source:** [NASA POWER](https://power.larc.nasa.gov/) (daily data)
- **Period:** 2015 to 2025 (4,018 daily records)
- **Region:** TODO (write the location / coordinates you used)

| Feature | Description |
|---|---|
| `YEAR` | Year |
| `DOY` | Day of year (1 to 366) |
| `RH2M` | Relative humidity at 2 m (%) |
| `PRECTOTCORR` | Corrected precipitation (mm/day) |
| `ALLSKY_SFC_SW_DWN` | All-sky surface shortwave downward irradiance (MJ/m²/day) |
| **`T2M` (target)** | Temperature at 2 m (°C) |

`T2M_MAX` and `T2M_MIN` were dropped because they are almost perfectly correlated with `T2M` (0.99 and 0.98) and would leak the target.

### Key insights from EDA

- Clear yearly seasonality in temperature.
- Temperature is strongly correlated with solar radiation (0.77) and negatively with humidity (-0.70).
- `YEAR` and precipitation have very weak linear correlation with the other features.
- Record values in the period: max 45.49 °C (2024-06-14), min 1.14 °C (2022-01-25).

> Add the 2 to 3 best plots from your notebook here (correlation heatmap, temperature over time):
>
> `![Correlation heatmap](images/correlation_heatmap.png)`

## Method

1. Read the NASA POWER CSV (skipping the 14 header rows).
2. Drop `T2M_MIN` and `T2M_MAX`.
3. Normalize numeric features with `MinMaxScaler`.
4. Split the data 80% train / 20% test (3,214 / 804 samples). TODO: state whether the split is random or chronological.
5. Train and compare Linear Regression, XGBoost, and a CNN.
6. Select the best model by R² and MSE, then deploy it.

## Results

| Model | R² | MSE (scaled target) |
|---|---|---|
| Linear Regression | 0.788 | 0.0893 |
| **XGBoost** | **0.953** | **0.0028** |
| CNN | 0.910 | 0.0100 |

XGBoost gave the best fit on the test set, so it was selected for deployment.

## API Usage

**Endpoint:** `POST https://hagermaher-climate-change-ai.hf.space/predict`

**Request body** (TODO: confirm the exact order of the features in `app.py`):

```json
{
  "features": [2030, 206, 30, 0, 25]
}
```

| Position | Feature |
|---|---|
| 1 | `YEAR` |
| 2 | `DOY` |
| 3 | TODO |
| 4 | TODO |
| 5 | TODO |

**Response:**

```json
{
  "prediction": 24.659027099609375,
  "status": "success",
  "unit": "Celsius"
}
```

**cURL example:**

```bash
curl -X POST https://hagermaher-climate-change-ai.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [2030, 206, 30, 0, 25]}'
```

## Run Locally

```bash
git clone https://github.com/Hagermaher/temperature-prediction-xgboost.git
cd temperature-prediction-xgboost

# Option 1: Python
pip install -r requirements.txt
python app.py

# Option 2: Docker
docker build -t temperature-xgboost .
docker run -p 7860:7860 temperature-xgboost
```

TODO: confirm the port used in your `Dockerfile` / `app.py`.

## Project Structure

```
temperature-prediction-xgboost/
├── notebooks/        # EDA and model training
├── app.py            # Flask API
├── model/            # trained model and scaler (or link to Hugging Face)
├── Dockerfile
├── requirements.txt
└── README.md
```

TODO: adjust to match your real folders.

## Limitations

- The model uses same-day humidity, precipitation, and solar radiation as inputs, so it **estimates** temperature from weather conditions; it is not a forecast of future weather on its own.
- Tree-based models like XGBoost cannot extrapolate beyond the range seen in training. Predictions for years after 2025 (for example 2030) should be treated as illustrative, not as a climate projection.
- The data covers one region and 10 years only.

## Future Work

- Report errors in °C (RMSE / MAE) in addition to scaled MSE.
- Use time-based validation and add lag features.
- Test other models (LightGBM, Random Forest) and tune hyperparameters.
- Add input validation and error handling to the API.

## Author

**Hager Maher**: Junior Machine Learning Engineer
[LinkedIn](https://www.linkedin.com/in/hager-maher-20447224b) · [GitHub](https://github.com/Hagermaher) · [Hugging Face](https://huggingface.co/HagerMaher)
