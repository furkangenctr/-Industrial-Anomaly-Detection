# Industrial Anomaly Detection System

## Project Overview

This project is an Autoencoder-based Industrial Anomaly Detection System designed to identify abnormal patterns in industrial factory data using machine learning and deep learning techniques.

The system analyzes factory sensor data and detects potential anomalies to support industrial monitoring and predictive maintenance.

## Technologies Used

- Python
- TensorFlow / Keras
- Machine Learning
- Deep Learning
- Pandas
- NumPy
- Scikit-learn

## Project Files

| File | Description |
|---|---|
| predict.py | Anomaly prediction script |
| config.json | Project configuration |
| scaler.pkl | Data scaling model |
| anomaly_model.keras | Trained Autoencoder model |
| factory_dataset.csv | Industrial factory dataset |
| model_comparison.png | Model comparison visualization |
| results.csv | Analysis results |

## Model Architecture

The project uses an Autoencoder-based deep learning approach for anomaly detection in industrial data.

## Project Objectives

- Detect abnormal industrial data patterns.
- Support predictive maintenance.
- Improve industrial monitoring.
- Reduce unexpected equipment failures.

## Contributors

Furkan Genç

## Project Status
:::writingblock{type="document"}
## Model Testing Results

The anomaly detection model was tested using two different sensor data scenarios.

| Test Scenario | Reconstruction Error | Threshold | Prediction |
|---|---:|---:|---|
| Normal Data | 0.0714 | 1.0822 | NORMAL |
| Abnormal Data | 86.2376 | 1.0822 | ANOMALY |

### Test Analysis

- The normal test sample produced an error below the threshold.
- The abnormal test sample produced an error above the threshold.
- The Autoencoder successfully distinguished these two test scenarios.

### Conclusion

The test results demonstrate that the developed Autoencoder-based system can identify abnormal patterns in the tested industrial sensor data.
:::
## Installation

Clone the repository:

```bash
git clone https://github.com/furkangenctr/-Industrial-Anomaly-Detection.git
```

Navigate to the project directory:

```bash
cd -Industrial-Anomaly-Detection
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the anomaly detection system:

```bash
python predict.py
```

The system loads the trained Autoencoder model and scaler, processes industrial sensor data, and predicts whether the input is NORMAL or ANOMALY.

## Requirements

- Python
- TensorFlow
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Matplotlib
Completed model development and uploaded project files to GitHub.
## Model Comparison

The following figure shows the model comparison results.

![Model Comparison](model_comparison.png)
