from flask import Flask, request, render_template, flash, redirect, url_for
import numpy as np
import pickle
import sklearn

print(sklearn.__version__)
model = pickle.load(open('crop_recommendation.pkl', 'rb'))
encoder = pickle.load(open('encoder.pkl', 'rb'))

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  

@app.route('/')
def index():
    return render_template('landing.html')

@app.route('/landing')
def landing():
    return render_template('landing.html')

@app.route('/predict-form')
def predict_form():
    return render_template('index.html')

@app.route("/predict", methods=['POST'])
def predict():
    if request.method == 'POST':
        form_data = request.form.to_dict()
        errors = []

        # Check for empty fields
        for field in ['temperature', 'humidity', 'ph', 'rainfall', 'nitrogen', 'phosphorous', 'potassium']:
            if not form_data.get(field):
                errors.append("All fields are required!")
                break

        try:
            Temperature = float(form_data['temperature'])
            Humidity = float(form_data['humidity'])
            ph = float(form_data['ph'])
            Rainfall = float(form_data['rainfall'])
            N = float(form_data['nitrogen'])
            P = float(form_data['phosphorous'])
            K = float(form_data['potassium'])
        except ValueError:
            errors.append("Please enter valid numeric values for all fields.")

        if not errors:
            if Temperature >= 50:
                errors.append("Temperature must be below 50.")

            max_N = 150
            max_P = 100
            max_K = 100
            max_ph = 14
            max_Humidity = 100
            max_Rainfall = 500

            if N > max_N:
                errors.append(f"Nitrogen must be less than or equal to {max_N}.")
            if P > max_P:
                errors.append(f"Phosphorous must be less than or equal to {max_P}.")
            if K > max_K:
                errors.append(f"Potassium must be less than or equal to {max_K}.")
            if ph > max_ph:
                errors.append(f"pH must be less than or equal to {max_ph}.")
            if Humidity > max_Humidity:
                errors.append(f"Humidity must be less than or equal to {max_Humidity}.")
            if Rainfall > max_Rainfall:
                errors.append(f"Rainfall must be less than or equal to {max_Rainfall}.")

            if any(v <= 0 for v in [Temperature, Humidity, ph, Rainfall, N, P, K]):
                errors.append("Please enter positive values only.")

        if errors:
            for error in errors:
                flash(error, "error")
            return render_template('index.html', form_data=form_data)

        features = np.array([[N, P, K, Temperature, Humidity, ph, Rainfall]], dtype=object)
        prediction = model.predict(features)
        prediction = encoder.inverse_transform(prediction.reshape(-1, 1))

        return render_template('index.html', prediction=prediction[0], form_data=form_data)

if __name__ == "__main__":
    app.run(debug=True)
