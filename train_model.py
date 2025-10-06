import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# 1. Load data
df = pd.read_csv("student_scores.csv")
X = df[['Hours']]
y = df['Scores']

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Simpan model ke file
joblib.dump(model, "model.pkl")
print("✅ Model berhasil disimpan sebagai model.pkl")
