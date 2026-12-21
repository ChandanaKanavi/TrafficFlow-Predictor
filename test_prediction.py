
import os
import numpy as np
import joblib

# 1. Load dataset and models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

traffic = np.load(
    os.path.join(BASE_DIR, "dataset", "PEMS04.npz")
)["data"][:, :, 0]

MODEL_DIR = os.path.join(BASE_DIR, "models")

models = {
    15: joblib.load(os.path.join(MODEL_DIR, "ridge_3.joblib")),
    30: joblib.load(os.path.join(MODEL_DIR, "ridge_6.joblib")),
    60: joblib.load(os.path.join(MODEL_DIR, "ridge_12.joblib"))
}

# 2. Select held-out test period
total_steps, total_sensors = traffic.shape

test_start = int(total_steps * 0.85)

earliest_start = test_start - 12
latest_start = total_steps - 24

# 3. Select 1000 samples
rng = np.random.default_rng(42)

all_samples = [
    (t, s)
    for t in range(earliest_start, latest_start + 1)
    for s in range(total_sensors)
]

selected = rng.choice(
    len(all_samples),
    size=5000,
    replace=False
)

samples = [all_samples[i] for i in selected]

# 4. Evaluate each horizon
print("\n5000-SAMPLE FORECAST EVALUATION")

for horizon, model in models.items():

    steps = horizon // 5

    X = []
    y = []
    baseline = []

    for start, sensor_id in samples:

        readings = traffic[start:start + 12, sensor_id]

        actual = traffic[
            start + 12 + steps - 1, sensor_id
        ]

        X.append(readings)
        y.append(actual)
        baseline.append(readings[-1])

    X = np.asarray(X)
    y = np.asarray(y)
    baseline = np.asarray(baseline)

    predictions = model.predict(X)

    mae = np.mean(np.abs(predictions - y))
    rmse = np.sqrt(np.mean((predictions - y) ** 2))
    baseline_mae = np.mean(np.abs(baseline - y))

    improvement = (
        (baseline_mae - mae) / baseline_mae
    ) * 100

    print("\n" + "=" * 45)
    print(f"{horizon}-MINUTE FORECAST")
    print("=" * 45)

    print(f"MAE                 : {mae:.4f}")
    print(f"RMSE                : {rmse:.4f}")
    print(f"Baseline MAE        : {baseline_mae:.4f}")
    print(f"Improvement         : {improvement:.2f}%")
print("\n5000-SAMPLE TEST COMPLETED!")


