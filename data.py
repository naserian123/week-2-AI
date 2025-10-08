
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# -----------------------------
# 1. Load dataset
# -----------------------------
FILE_PATH = "OWID_CB.csv"
df = pd.read_csv(FILE_PATH)

# Keep only needed columns
df = df[['REF_AREA_LABEL', 'TIME_PERIOD', 'OBS_VALUE']]

# Rename for consistency
df = df.rename(columns={
    'REF_AREA_LABEL': 'country',
    'TIME_PERIOD': 'year',
    'OBS_VALUE': 'co2'
})

# Drop missing CO2 values
df = df.dropna(subset=['co2'])

print("Data loaded and cleaned successfully.")
print(df.head())

# -----------------------------
# 2. Select example country
# -----------------------------
country_name = "Kenya"
country_data = df[df['country'] == country_name].copy()

if country_data.empty:
    raise ValueError(f"Country '{country_name}' not found in dataset.")

# -----------------------------
# 3. Prepare data for regression
# -----------------------------
train = country_data[country_data['year'] <= 2013]
test = country_data[country_data['year'] > 2013]

X_train, y_train = train[['year']], train['co2']
X_test, y_test = test[['year']], test['co2']

# -----------------------------
# 4. Train Polynomial Regression model
# -----------------------------
model = make_pipeline(PolynomialFeatures(degree=3), LinearRegression())
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# -----------------------------
# 5. Evaluate model
# -----------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\nModel Evaluation for {country_name}:")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R² Score: {r2:.4f}")

# -----------------------------
# 6. Forecast future emissions
# -----------------------------
future_years = np.arange(2019, 2031)
future_pred = model.predict(future_years.reshape(-1, 1))

# -----------------------------
# 7. Visualization
# -----------------------------
plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, color='blue', label='Training Data')
plt.scatter(X_test, y_test, color='green', label='Test Data')
plt.plot(X_test, y_pred, color='red', label='Predicted (Test)')
plt.plot(future_years, future_pred, color='orange', linestyle='--', label='Forecast (2019–2030)')
plt.title(f"CO₂ Emission Forecast for {country_name}")
plt.xlabel("Year")
plt.ylabel("CO₂ Emissions (metric tons per capita)")
plt.legend()
plt.grid(True)

plot_file = f"{country_name}_CO2_forecast.png"
plt.savefig(plot_file)
print(f"Chart saved to {plot_file}")

# -----------------------------
# 8. Save forecast results
# -----------------------------
forecast_df = pd.DataFrame({
    'year': future_years,
    'predicted_co2': future_pred
})
forecast_csv = f"{country_name}_CO2_forecast.csv"
forecast_df.to_csv(forecast_csv, index=False)

print(f"Forecast data saved to {forecast_csv}")
