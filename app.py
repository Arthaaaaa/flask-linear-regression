from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model yang sudah kita simpan
model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        hours = float(request.form["hours"])
        prediction = model.predict(np.array([[hours]]))[0]
        return render_template(
            "index.html",
            prediction_text=f"📊 Perkiraan skor ujian: {prediction:.2f} poin jika belajar {hours} jam."
        )
    except:
        return render_template(
            "index.html",
            prediction_text="❌ Input tidak valid. Masukkan angka jam belajar."
        )

if __name__ == "__main__":
    app.run(debug=True)
