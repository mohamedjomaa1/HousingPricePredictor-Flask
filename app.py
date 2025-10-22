from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load the trained model
model = joblib.load('best_housing_price_model.pkl')


@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        # Get form data
        input_data = request.form.to_dict()

        # Add missing columns with default values
        missing_columns = {
            'furnishingstatus': 'unfurnished',
            'area': 1000,
            'prefarea': 'no',
            'hotwaterheating': 'no',
            'stories': 1,
            'mainroad': 'no',
            'airconditioning': 'no',
            'parking': 0,
            'guestroom': 'no',
            'basement': 'no'
        }

        # Merge with existing input
        for col, default in missing_columns.items():
            if col not in input_data:
                input_data[col] = default

        # Rest of your prediction code...

        # Convert empty strings to None
        for key, value in input_data.items():
            if value == '':
                input_data[key] = None

        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])

        # Make prediction
        try:
            prediction = model.predict(input_df)
            predicted_price = round(prediction[0], 2)
            return render_template('result.html',
                                   prediction=predicted_price,
                                   input_data=input_data)
        except Exception as e:
            error = f"Error making prediction: {str(e)}"
            return render_template('index.html', error=error)

    return render_template('index.html')


@app.route('/predict_api', methods=['POST'])
def predict_api():
    """API endpoint for JSON requests"""
    try:
        input_data = request.get_json()
        input_df = pd.DataFrame([input_data])
        prediction = model.predict(input_df)
        return jsonify({'predicted_price': round(prediction[0], 2)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True)