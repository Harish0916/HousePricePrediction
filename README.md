# House Price Prediction (Regression)

Predicts house prices from property features using **Linear Regression** and **Random Forest Regressor**, with full EDA, preprocessing, training, and evaluation.

## Dataset
A realistic synthetic dataset (`data/house_data.csv`, 1,000 rows) generated with NumPy, modeling house price as a function of:
- `area_sqft` - built-up area in square feet
- `bedrooms`, `bathrooms` - room counts
- `age_years` - age of the property
- `location_score` - 1 (low demand) to 10 (prime location)

## Approach
1. Data generation and exploratory analysis (correlation heatmap)
2. Train/test split (80/20) and feature scaling
3. Model training: Linear Regression and Random Forest Regressor
4. Evaluation using MAE, RMSE, and R²
5. Visualization: Actual vs. Predicted plot, feature importance chart

## Results

| Model              | MAE     | RMSE    | R²    |
|---------------------|---------|---------|-------|
| Linear Regression    | ~36,900 | ~46,700 | 0.90  |
| Random Forest        | ~44,300 | ~57,200 | 0.85  |

Linear Regression performed best here since the underlying price relationship is largely linear by construction.

## How to Run
```bash
pip install -r requirements.txt
python house_price_prediction.py
```

Outputs (plots + metrics CSV) are saved to the `outputs/` folder.

## Tech Stack
Python, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn

## Author
Harish Ojha
