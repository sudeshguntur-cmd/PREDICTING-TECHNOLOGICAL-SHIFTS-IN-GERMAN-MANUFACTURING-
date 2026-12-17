
# German Manufacturing Intelligence System

## Project Title

Predicting Technological Shifts in Germany's Manufacturing:
The Convergence of AI, IoT and Green Technologies

## Project Overview

This project develops an AI-driven decision-support system
combining national-level technological readiness forecasting
with industrial sensor-based anomaly detection.

## Business Problem

German manufacturers face uncertainty concerning digital
transformation, sustainable development, workforce readiness
and operational reliability.

The system provides strategic forecasts and experimental
machine-condition monitoring to support decision-making.

## Dataset 1

World Development Indicators 2000-2023.

Source: https://www.kaggle.com/datasets/darkmatternet/world-development-indicators-2000-2023?select=population_health.csv

Files:

- countries.csv
- education_technology.csv
- environment_energy.csv
- gdp_economy.csv
- population_health.csv

Original API: https://api.worldbank.org/v2/

Insert the exact Kaggle dataset URL here.

## Dataset 2

Genesis Demonstrator Data for Machine Learning.

Source: Institute Industrial IT,
Ostwestfalen-Lippe University of Applied Sciences.

Dataset URL:
https://www.kaggle.com/datasets/inIT-OWL/genesis-demonstrator-data-for-machine-learning 

Files:

- Genesis_AnomalyLabels.csv
- Genesis_StateMachineLabel.csv
- Genesis_normal.csv
- Genesis_lineardrive.csv
- Genesis_pressure.csv

## Methodology

### Strategic Analysis

- Data integration and validation
- Exploratory data analysis
- International benchmarking
- Lagged feature engineering
- Naive forecasting
- Linear Regression
- Holt Damped Trend
- Random Forest Regression
- Chronological model evaluation

### Operational Analysis

- Industrial sensor preprocessing
- Production state analysis
- Dummy Classifier
- Logistic Regression
- Random Forest Classification
- Isolation Forest
- Feature importance analysis

## Installation

Open a terminal in the project directory.

Install dependencies:

    pip install -r requirements.txt

## Data Preparation

Place the original WDI CSV files in:

    data/raw/WDI/

Place the original Genesis CSV files in:

    data/raw/Genesis/

Execute German_Manufacturing_Analysis.ipynb sequentially
to generate processed data, model files and results.


## Evaluation Metrics

Forecasting:

- Mean Absolute Error
- Mean Squared Error
- Root Mean Squared Error
- R-squared

Classification:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix
- Average Precision

## Research Limitations

National development indicators do not directly measure
manufacturing-specific AI, IoT or robotics adoption.

Genesis represents an experimental cyber-physical
production demonstrator rather than Germany's entire
manufacturing sector.

Unlabelled experimental fault runs do not support
point-level classification accuracy measurement.

Energy savings and emissions reductions are not directly
measured.

The application is an academic research prototype rather
than a validated industrial safety or maintenance system.

## Data Attribution

World Bank Open Data.

von Birgelen, A. and Niggemann, O. (2018).
Anomaly Detection and Localization for Cyber-Physical
Production Systems with Self-Organizing Maps.
Springer Vieweg, pp. 55-71.

Original data ownership and licence conditions remain
with the respective dataset providers.
