# Titanic Survival Prediction Project

## Overview
This project aims to predict passenger survival on the Titanic using machine learning algorithms. The analysis includes exploratory data analysis, feature engineering, and model comparison.

## Dataset
- **Source**: Kaggle Titanic dataset
- **Files**: 
  - `train.csv` - Training data with survival labels
  - `test.csv` - Test data for prediction
  - `gender_submission.csv` - Example submission format

## Project Structure
titanic_ml_project/
├── data/
│ ├── raw/ # Original raw dataset
│ ├── processed/ # Cleaned data after initial preprocessing
│ ├── fe/ # Datasets after feature engineering
│ └── data_preparation.ipynb
├── eda/
│ ├── eda_overview.ipynb # Exploratory data analysis before feature engineering
│ └── eda_fe.ipynb # Exploratory analysis after feature engineering
├── features/
│ └── feature_engineering.ipynb
├── models/ # Model training, tuning, and evaluation notebooks
├── catboost_info/ # CatBoost training artifacts and logs
├── README.md
├── pyproject.toml
├── main.py
└── .gitignore
## Installation
```bash
# Create virtual environment
python -m venv tit_ven
tit_ven\Scripts\activate.bat

# Install dependencies
pip install -e .