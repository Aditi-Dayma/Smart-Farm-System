"""Train and compare Random Forest and XGBoost regressors for Smart Irrigation Scheduling.

Combines daily Root Zone Soil Moisture (RZSM) from the local NetCDF archive
(`RF_predcited_RZSM_1981_2024.nc`) with historical daily weather & FAO-56
reference evapotranspiration (ET0) fetched from the Open-Meteo Archive API.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import netCDF4 as nc
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
NC_PATH = ROOT_DIR / "RF_predcited_RZSM_1981_2024_netcdef" / "RF_predcited_RZSM_1981_2024.nc"
DATASET_PATH = BASE_DIR / "irrigation_dataset.csv"
MODEL_PATH = MODELS_DIR / "best_irrigation_model.joblib"
METRICS_PATH = MODELS_DIR / "irrigation_model_comparison.json"

START_DATE = "2019-01-01"
END_DATE = "2024-12-31"
RANDOM_STATE = 42

# Representative Indian agricultural hubs across distinct agro-climatic zones.
LOCATIONS = [
    {"name": "Ludhiana_Punjab", "lat": 30.90, "lon": 75.85, "crop": "wheat", "fc": 0.34, "wp": 0.15, "zr_mm": 1000, "mad": 0.50},
    {"name": "Anand_Gujarat", "lat": 22.56, "lon": 72.93, "crop": "cotton", "fc": 0.35, "wp": 0.16, "zr_mm": 1000, "mad": 0.55},
    {"name": "Pune_Maharashtra", "lat": 18.52, "lon": 73.86, "crop": "sugarcane", "fc": 0.36, "wp": 0.17, "zr_mm": 1000, "mad": 0.50},
    {"name": "Bhopal_MP", "lat": 23.26, "lon": 77.41, "crop": "soybean", "fc": 0.37, "wp": 0.18, "zr_mm": 800, "mad": 0.50},
    {"name": "Thanjavur_TN", "lat": 10.79, "lon": 79.14, "crop": "rice", "fc": 0.38, "wp": 0.18, "zr_mm": 600, "mad": 0.30},
    {"name": "Lucknow_UP", "lat": 26.85, "lon": 80.95, "crop": "wheat", "fc": 0.33, "wp": 0.14, "zr_mm": 1000, "mad": 0.50},
    {"name": "Bengaluru_KA", "lat": 12.97, "lon": 77.59, "crop": "maize", "fc": 0.32, "wp": 0.14, "zr_mm": 800, "mad": 0.50},
    {"name": "Nadia_WB", "lat": 23.40, "lon": 88.50, "crop": "rice", "fc": 0.38, "wp": 0.18, "zr_mm": 600, "mad": 0.30},
]

# Monthly FAO-56 crop coefficient (Kc) approximations for Indian cropping calendars.
CROP_KC_BY_MONTH = {
    "wheat": {1: 1.15, 2: 1.15, 3: 0.75, 4: 0.35, 5: 0.30, 6: 0.40, 7: 0.85, 8: 1.10, 9: 1.05, 10: 0.60, 11: 0.45, 12: 0.85},
    "rice": {1: 1.05, 2: 1.10, 3: 0.90, 4: 0.60, 5: 0.50, 6: 0.85, 7: 1.10, 8: 1.20, 9: 1.20, 10: 1.00, 11: 0.70, 12: 0.80},
    "cotton": {1: 0.40, 2: 0.35, 3: 0.35, 4: 0.45, 5: 0.55, 6: 0.65, 7: 0.90, 8: 1.15, 9: 1.15, 10: 0.95, 11: 0.70, 12: 0.55},
    "sugarcane": {1: 0.95, 2: 1.05, 3: 1.15, 4: 1.25, 5: 1.25, 6: 1.25, 7: 1.20, 8: 1.15, 9: 1.10, 10: 1.00, 11: 0.85, 12: 0.85},
    "soybean": {1: 0.40, 2: 0.40, 3: 0.40, 4: 0.40, 5: 0.45, 6: 0.60, 7: 0.95, 8: 1.15, 9: 1.05, 10: 0.65, 11: 0.45, 12: 0.40},
    "maize": {1: 0.75, 2: 0.95, 3: 1.10, 4: 0.70, 5: 0.45, 6: 0.60, 7: 0.95, 8: 1.20, 9: 1.05, 10: 0.65, 11: 0.50, 12: 0.55},
}

FEATURE_COLS = [
    "rzsm",
    "rzsm_lag1",
    "rzsm_3d_mean",
    "rzsm_delta_1d",
    "temp_mean",
    "temp_max",
    "temp_min",
    "humidity_mean",
    "wind_speed_max",
    "solar_radiation",
    "precipitation",
    "precip_3d_sum",
    "et0_fao",
    "month",
    "day_of_year",
    "lat",
    "lon",
    "crop_encoded",
]


def find_nearest_valid_grid(
    ds: nc.Dataset, target_lat: float, target_lon: float, sample_time_idx: int
) -> tuple[int, int, float, float]:
    """Find the nearest grid cell with valid (non-fill) RZSM data."""
    lats = np.asarray(ds.variables["lat"][:])
    lons = np.asarray(ds.variables["lon"][:])
    rzsm_slice = ds.variables["RZSM"][sample_time_idx, :, :]

    lat_idx0 = int(np.argmin(np.abs(lats - target_lat)))
    lon_idx0 = int(np.argmin(np.abs(lons - target_lon)))

    best_dist = float("inf")
    best_pair = (lat_idx0, lon_idx0)
    for d_lat in range(-4, 5):
        for d_lon in range(-4, 5):
            li = lat_idx0 + d_lat
            lj = lon_idx0 + d_lon
            if 0 <= li < len(lats) and 0 <= lj < len(lons):
                val = rzsm_slice[li, lj]
                if not np.ma.is_masked(val) and np.isfinite(val) and float(val) > 0:
                    dist = (float(lats[li]) - target_lat) ** 2 + (float(lons[lj]) - target_lon) ** 2
                    if dist < best_dist:
                        best_dist = dist
                        best_pair = (li, lj)

    li, lj = best_pair
    return li, lj, float(lats[li]), float(lons[lj])


def fetch_open_meteo_daily(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch historical daily weather and FAO-56 ET0 from Open-Meteo Archive API."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(
            [
                "temperature_2m_mean",
                "temperature_2m_max",
                "temperature_2m_min",
                "relative_humidity_2m_mean",
                "precipitation_sum",
                "wind_speed_10m_max",
                "shortwave_radiation_sum",
                "et0_fao_evapotranspiration",
            ]
        ),
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    daily = resp.json()["daily"]
    return pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]),
            "temp_mean": daily["temperature_2m_mean"],
            "temp_max": daily["temperature_2m_max"],
            "temp_min": daily["temperature_2m_min"],
            "humidity_mean": daily["relative_humidity_2m_mean"],
            "precipitation": daily["precipitation_sum"],
            "wind_speed_max": daily["wind_speed_10m_max"],
            "solar_radiation": daily["shortwave_radiation_sum"],
            "et0_fao": daily["et0_fao_evapotranspiration"],
        }
    )


def build_dataset() -> pd.DataFrame:
    """Merge NetCDF RZSM slices with Open-Meteo daily weather and compute FAO-56 target."""
    if not NC_PATH.exists():
        raise FileNotFoundError(f"NetCDF file not found: {NC_PATH}")

    ds = nc.Dataset(NC_PATH, "r")
    time_var = ds.variables["time"]
    all_dates = pd.to_datetime(
        [str(d)[:10] for d in nc.num2date(time_var[:], units=time_var.units, calendar=getattr(time_var, "calendar", "standard"))]
    )
    mask_dates = (all_dates >= pd.Timestamp(START_DATE)) & (all_dates <= pd.Timestamp(END_DATE))
    time_indices = np.where(mask_dates)[0]
    t_start, t_end = int(time_indices[0]), int(time_indices[-1])
    selected_dates = all_dates[t_start : t_end + 1]

    frames: list[pd.DataFrame] = []
    for loc in LOCATIONS:
        li, lj, grid_lat, grid_lon = find_nearest_valid_grid(ds, loc["lat"], loc["lon"], t_end)
        rzsm_raw = ds.variables["RZSM"][t_start : t_end + 1, li, lj]
        rzsm_arr = np.ma.filled(rzsm_raw, np.nan).astype(np.float64)
        rzsm_arr = np.where((rzsm_arr < 0) | (rzsm_arr > 1.0), np.nan, rzsm_arr)

        sm_df = pd.DataFrame({"date": selected_dates, "rzsm": rzsm_arr})
        weather_df = fetch_open_meteo_daily(grid_lat, grid_lon, START_DATE, END_DATE)

        merged = pd.merge(sm_df, weather_df, on="date", how="inner").sort_values("date").reset_index(drop=True)
        merged["rzsm"] = merged["rzsm"].interpolate(limit_direction="both")
        merged = merged.dropna().reset_index(drop=True)

        merged["location"] = loc["name"]
        merged["crop"] = loc["crop"]
        merged["lat"] = grid_lat
        merged["lon"] = grid_lon
        merged["month"] = merged["date"].dt.month
        merged["day_of_year"] = merged["date"].dt.dayofyear

        # Observable temporal features (no target leakage)
        merged["rzsm_lag1"] = merged["rzsm"].shift(1).bfill()
        merged["rzsm_3d_mean"] = merged["rzsm"].rolling(3, min_periods=1).mean()
        merged["rzsm_delta_1d"] = merged["rzsm"] - merged["rzsm_lag1"]
        merged["precip_3d_sum"] = merged["precipitation"].rolling(3, min_periods=1).sum()

        # FAO-56 soil-water balance target: net irrigation requirement (mm/day)
        kc = merged["month"].map(CROP_KC_BY_MONTH[loc["crop"]]).astype(float)
        etc = kc * merged["et0_fao"]
        p_eff = 0.8 * merged["precipitation"]
        theta_trigger = loc["fc"] - loc["mad"] * (loc["fc"] - loc["wp"])
        deficit_mm = np.maximum(0.0, (loc["fc"] - merged["rzsm"]) * loc["zr_mm"])
        raw_req = np.maximum(0.0, deficit_mm + etc - p_eff)
        merged["irrigation_req_mm"] = np.where(
            (merged["rzsm"] < theta_trigger) & (raw_req > 2.0),
            np.minimum(80.0, raw_req),
            0.0,
        )

        print(
            f"Loaded {loc['name']:18s} ({grid_lat:.2f}, {grid_lon:.2f}) | "
            f"rows={len(merged)} | mean RZSM={merged['rzsm'].mean():.3f} | "
            f"mean irrig={merged['irrigation_req_mm'].mean():.2f} mm/day"
        )
        frames.append(merged)

    ds.close()
    full_df = pd.concat(frames, ignore_index=True)
    full_df.to_csv(DATASET_PATH, index=False)
    print(f"\nSaved merged dataset ({len(full_df)} rows) to: {DATASET_PATH}")
    return full_df


def evaluate_regressor(
    name: str,
    estimator,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    cv: KFold,
) -> tuple[object, dict]:
    """Cross-validate on training set, fit, and evaluate RMSE, MAE, R2 on test set."""
    cv_neg_mse = cross_val_score(
        estimator, x_train, y_train, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1
    )
    cv_rmse = np.sqrt(-cv_neg_mse)

    estimator.fit(x_train, y_train)
    y_pred = np.clip(estimator.predict(x_test), 0.0, None)

    metrics = {
        "model": name,
        "cv_rmse_mean": float(np.mean(cv_rmse)),
        "cv_rmse_std": float(np.std(cv_rmse)),
        "test_rmse_mm": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "test_mae_mm": float(mean_absolute_error(y_test, y_pred)),
        "test_r2": float(r2_score(y_test, y_pred)),
    }
    return estimator, metrics


def main() -> None:
    df = build_dataset()

    crop_encoder = LabelEncoder()
    df["crop_encoded"] = crop_encoder.fit_transform(df["crop"])

    # Chronological split: 2019-2023 train, 2024 test (no temporal leakage).
    train_mask = df["date"] < pd.Timestamp("2024-01-01")
    test_mask = df["date"] >= pd.Timestamp("2024-01-01")

    x_train = df.loc[train_mask, FEATURE_COLS]
    y_train = df.loc[train_mask, "irrigation_req_mm"].to_numpy()
    x_test = df.loc[test_mask, FEATURE_COLS]
    y_test = df.loc[test_mask, "irrigation_req_mm"].to_numpy()

    print(f"\nTrain rows (2019-2023): {len(x_train)} | Test rows (2024): {len(x_test)}")
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = [
        (
            "RandomForestRegressor",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=18,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "XGBRegressor",
            XGBRegressor(
                n_estimators=300,
                learning_rate=0.08,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]

    results = []
    fitted_models = {}
    for name, estimator in candidates:
        fitted, metrics = evaluate_regressor(name, estimator, x_train, y_train, x_test, y_test, cv)
        results.append(metrics)
        fitted_models[name] = fitted

    # Lower RMSE is better; break ties by higher R2.
    results_sorted = sorted(results, key=lambda m: (m["test_rmse_mm"], -m["test_r2"]))
    best_metrics = results_sorted[0]
    best_name = best_metrics["model"]
    best_model = fitted_models[best_name]

    print("\n--- Regressor Comparison (2024 Held-Out Test Set) ---")
    for m in results_sorted:
        print(
            f"{m['model']:22s} | "
            f"CV RMSE: {m['cv_rmse_mean']:.3f} +/- {m['cv_rmse_std']:.3f} | "
            f"Test RMSE: {m['test_rmse_mm']:.3f} mm | "
            f"Test MAE: {m['test_mae_mm']:.3f} mm | "
            f"Test R2: {m['test_r2']:.4f}"
        )

    print(f"\nSelected best regressor: {best_name}")

    feature_importances = {
        feat: float(imp)
        for feat, imp in sorted(
            zip(FEATURE_COLS, best_model.feature_importances_),
            key=lambda pair: pair[1],
            reverse=True,
        )
    }

    joblib.dump(
        {
            "model_name": best_name,
            "model": best_model,
            "crop_encoder": crop_encoder,
            "feature_names": FEATURE_COLS,
            "metrics": best_metrics,
        },
        MODEL_PATH,
    )

    summary = {
        "data_sources": {
            "soil_moisture_netcdf": str(NC_PATH.name),
            "weather_and_et0_api": "https://archive-api.open-meteo.com/v1/archive",
        },
        "date_range": f"{START_DATE} to {END_DATE}",
        "locations": [loc["name"] for loc in LOCATIONS],
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "selected_model": best_name,
        "comparison": results_sorted,
        "best_model_feature_importances": feature_importances,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved best model to: {MODEL_PATH}")
    print(f"Saved comparison summary to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
