import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. Load dataset
df = pd.read_csv("student_scores.csv")

# 2. Pilih fitur dan target
X = df[['Hours']]
y = df['Scores']

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Bangun model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluasi model
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("📊 Evaluasi Model:")
print(f"MAE : {mae:.2f}")
print(f"MSE : {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# 6. Interpretasi parameter
print("\n📈 Interpretasi Model:")
print(f"Koefisien (slope): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
print(f"Persamaan Regresi: Score = {model.intercept_:.2f} + {model.coef_[0]:.2f} * Hours")

# 7. Visualisasi hasil prediksi
plt.figure(figsize=(8,5))
sns.scatterplot(x=X_test['Hours'], y=y_test, color='blue', label='Data Asli')
plt.plot(X_test['Hours'], y_pred, color='red', label='Prediksi')
plt.xlabel("Hours")
plt.ylabel("Scores")
plt.title("Perbandingan Data Asli vs Prediksi")
plt.legend()
plt.show()
