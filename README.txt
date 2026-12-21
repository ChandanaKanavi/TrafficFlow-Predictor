# TRAFFICFLOW PREDICTOR

## 1. Project Overview

TrafficFlow Predictor is a traffic volume forecasting system that predicts future traffic conditions using historical traffic data.

The system uses machine learning to forecast traffic volume for three different time horizons: 15 minutes, 30 minutes, and 60 minutes.

It also classifies the predicted traffic volume into Low, Medium, and High Traffic categories.

## 2. Dataset Details

- Dataset: PEMS04
- Number of sensors: 307
- Sampling interval: 5 minutes
- Total time steps: 16,992
- Missing values: None
- Input traffic readings: Traffic volume data

## 3. Machine Learning Algorithm

- Algorithm: Ridge Regression
- Three separate models are trained for different prediction horizons.
- Historical input: 12 traffic readings.
- Historical time window: 60 minutes.

## 4. Prediction Horizons

1. 15-minute traffic forecasting
2. 30-minute traffic forecasting
3. 60-minute traffic forecasting

## 5. Traffic Classification

The predicted traffic volume is classified using the following thresholds:

- Low Traffic: 109 or below
- Medium Traffic: Above 109 and up to 259
- High Traffic: Above 259

## 6. Model Performance

The models were evaluated using the test dataset.

| Prediction Horizon | MAE | RMSE | R² |
|---|---:|---:|---:|
| 15 minutes | 23.176 | 36.066 | 0.9498 |
| 30 minutes | 28.491 | 43.405 | 0.9273 |
| 60 minutes | 40.175 | 58.764 | 0.8668 |

Evaluation metrics:
- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error
- R²: Coefficient of Determination

## 7. Technologies Used

- Python
- NumPy
- Scikit-learn
- Joblib
- Flask
- HTML
- CSS
- JavaScript
- Chart.js

## 8. Project Features

- Accepts 12 historical traffic readings.
- Predicts traffic volume for 15, 30, and 60 minutes.
- Displays Low, Medium, and High Traffic categories.
- Displays forecast results using a graphical chart.
- Provides sample input values for testing.
- Includes a reset option.
- Runs locally through a web browser.

## 9. Project Structure

TrafficFlow_Final_Project/
- app.py
- dataset/
  - PEMS04.npz
- models/
  - ridge_3.joblib
  - ridge_6.joblib
  - ridge_12.joblib
- model_metadata.json
- requirements.txt
- README.txt
- Ridge_Results.csv

## 10. How to Run the Project

### Step 1: Install Python

Install Python on your computer.

### Step 2: Open the Project Folder

Open a terminal inside the project folder.

### Step 3: Install Dependencies

Run:

    python -m pip install -r requirements.txt

### Step 4: Start the Application

Run:

    python app.py

### Step 5: Open the Website

Open the following address in your browser:

    http://127.0.0.1:5000

### Step 6: Generate Predictions

Enter 12 traffic readings in the input fields and click the Generate Traffic Forecast button.

The system displays predictions for all three time horizons along with their traffic categories.

## 11. Project Objective

The main objective of TrafficFlow Predictor is to use historical traffic volume data to estimate future traffic conditions and provide an easy-to-use interface for traffic forecasting.