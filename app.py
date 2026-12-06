from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import xgboost as xgb
import joblib
import json

app = Flask(__name__)

CORS(app)
model = xgb.XGBRegressor()
model.load_model('climate_model.json') 

scaler_x = joblib.load('scaler_x.save')
scaler_y = joblib.load('scaler_y.save')



@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        input_data = np.array([data['features']])
        input_scaled = scaler_x.transform(input_data[:, 2:])
        full_input = np.hstack([input_data[:, :2], input_scaled])
        prediction = model.predict(full_input)   
        prediction_final = scaler_y.inverse_transform(prediction.reshape(-1, 1))
        result = {
            'status': 'success',
            'prediction': float(prediction_final),
            'unit': 'Celsius'
        }
        
        return jsonify(result)

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)