
import os
import numpy as np
import joblib

# Load trained models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

models = {
    15: joblib.load(os.path.join(MODEL_DIR, "ridge_3.joblib")),
    30: joblib.load(os.path.join(MODEL_DIR, "ridge_6.joblib")),
    60: joblib.load(os.path.join(MODEL_DIR, "ridge_12.joblib"))
}

# Same category thresholds as the website
def traffic_category(value):
    if value <= 109:
        return "Low Traffic"
    elif value <= 259:
        return "Medium Traffic"
    else:
        return "High Traffic"

# Five inputs used in website testing
test_cases = {
    "Low Traffic": [
        15, 18, 20, 19, 22, 21,
        24, 23, 25, 26, 24, 27
    ],

    "Medium Traffic": [
        120, 125, 130, 128, 135, 132,
        140, 138, 145, 142, 148, 150
    ],

    "High Traffic": [
        280, 290, 295, 300, 305, 310,
        308, 315, 318, 320, 325, 330
    ],

    "Sudden Increase": [
        50, 52, 48, 55, 53, 58,
        60, 65, 80, 120, 180, 250
    ],

    "Sudden Decrease": [
        330, 325, 320, 315, 310, 305,
        290, 270, 250, 220, 180, 140
    ]
}

# Generate predictions
for case_name, readings in test_cases.items():

    X = np.array(readings).reshape(1, -1)

    print("\n" + "=" * 45)
    print(case_name.upper())
    print("=" * 45)

    for horizon, model in models.items():

        prediction = model.predict(X)[0]
        category = traffic_category(prediction)

        print(
            f"{horizon}-minute: "
            f"{prediction:.2f} | {category}"
        )

print("\nMODEL VERIFICATION COMPLETED!")
