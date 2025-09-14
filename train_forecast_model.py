# train_forecast_model.py

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# CSV file path (keep CSV in the same folder as this script)
DATA_PATH = "renewable_forecasting_with_training.csv"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    # basic feature engineering
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
    # cyclical hour encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return df

def train_model(df):
    # Features and target
    target = "power_output_kw"
    features = [
        "site_id", "site_type", "state",
        "temperature_c", "humidity_pct", "pressure_hpa",
        "wind_speed_m_s", "solar_irradiance_w_m2",
        "training_attended", "training_score", "technician_experience_yrs",
        "availability", "hour_sin", "hour_cos", "is_weekend"
    ]
    X = df[features]
    y = df[target]

    categorical = ["site_id", "site_type", "state"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        remainder="passthrough"
    )

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preproc", preprocessor),
        ("rf", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    pipeline.fit(X_train, y_train)

    # ✅ Fixed: use np.sqrt(MSE) instead of squared=False
    mse = mean_squared_error(y_test, y_pred := pipeline.predict(X_test))
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"Test RMSE: {rmse:.4f} kW")
    print(f"Test R2: {r2:.4f}")

    # Save model
    model_path = Path("rf_forecast_model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Saved trained model to {model_path}")

    return pipeline, X_test, y_test, y_pred

def analyze_training_effects(df):
    grp = df.groupby("training_attended").agg(
        count=("power_output_kw", "count"),
        avg_power=("power_output_kw", "mean"),
        avg_availability=("availability", "mean"),
        avg_training_score=("training_score", "mean")
    ).reset_index()

    print("\nTraining attendance impact (0 = not attended, 1 = attended):")
    print(grp)

    corr = df[["training_score", "availability", "power_output_kw"]].corr()
    print("\nCorrelation matrix (training_score, availability, power_output_kw):")
    print(corr)

def main():
    df = load_data()
    pipeline, X_test, y_test, y_pred = train_model(df)
    analyze_training_effects(df)

if __name__ == "__main__":
    main()
