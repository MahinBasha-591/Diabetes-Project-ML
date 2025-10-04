from flask import Flask, render_template, request, redirect, url_for, session
import numpy as np
import pickle

app = Flask(__name__)
app.secret_key = "secret123"

# Load the model, scaler, and imputer
with open('rf_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('imputer.pkl', 'rb') as f:
    fill_zeros = pickle.load(f)

# -------------------- Routes --------------------
@app.route('/')
def login():
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login_user():
    username = request.form['username']
    password = request.form['password']
    if username == "admin" and password == "1234":
        session['user'] = username
        return redirect(url_for('home'))
    else:
        return render_template('login.html', error="Invalid username or password")

@app.route('/home')
def home():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        field_names = ['num_preg', 'glucose_conc', 'diastolic_bp', 'insulin',
                       'bmi', 'diab_pred', 'age', 'skin']
        form_data = {field: request.form[field] for field in field_names}
        features = [float(form_data[field]) for field in field_names]
        input_array = np.asarray(features).reshape(1, -1)
        input_array = fill_zeros.transform(input_array)
        input_array = scaler.transform(input_array)
        prediction = rf_model.predict(input_array)
        result = "🩸 Diabetic" if prediction[0] == 1 else "✅ Not Diabetic"
        return render_template('index.html', prediction_text=result, form_data=form_data)
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

if __name__ == "__main__":
    app.run(debug=True)
