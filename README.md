# ANN Regression Streamlit App

This folder contains a Streamlit application for predicting estimated salaries from the Churn Modeling dataset using a trained ANN regression model.

## Files

- `strreamlit_regression.py` - Streamlit app script for user input, preprocessing, and salary prediction.
- `regression_model.h5` - Trained Keras regression model.
- `labelencoder.pkl` - Saved `LabelEncoder` for gender encoding.
- `onehotencoder.pkl` - Saved `OneHotEncoder` for geography encoding.
- `Churn_Modelling.csv` - Source dataset used to rebuild the scaler and validate feature preprocessing.
- `encode_geo.pkl` - Saved geographic encoding DataFrame (not required by the app).

## Requirements

The app requires the following Python packages:

- `streamlit`
- `pandas`
- `tensorflow`
- `scikit-learn`

If you are using the provided conda environment, make sure you activate it before launching the app.

## Recommended Setup

If you have the conda environment in `ANN CLASIFICATION/conda_env`, use it:

```powershell
cd "d:\DATA SCIENCE\deep learning\ANN REGRESSION"
"d:\DATA SCIENCE\deep learning\ANN CLASIFICATION\conda_env\Scripts\streamlit.exe" run strreamlit_regression.py --server.headless true --server.port 8502
```

If you use a regular Python environment, install dependencies first:

```powershell
pip install streamlit pandas tensorflow scikit-learn
```

Then run:

```powershell
streamlit run strreamlit_regression.py --server.port 8502
```

## Usage

1. Open the app in your browser at:
   - `http://localhost:8502`
2. Select `Geography`, `Gender`, and other input values.
3. Click `Predict Salary`.
4. The app shows the predicted estimated salary.

## Notes

- The app rebuilds the scaler from `Churn_Modelling.csv` using the same preprocessing pipeline from training.
- Port `8501` may already be in use, so this README uses port `8502` to match the working launch.
- Make sure `regression_model.h5`, `labelencoder.pkl`, `onehotencoder.pkl`, and `Churn_Modelling.csv` are present in this folder.
