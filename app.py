"""
Flask Application for Electric Motor Temperature Prediction
Main application file for serving predictions via web interface
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import pickle
import os
from pathlib import Path

# Initialize Flask app
app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global variables for model and scaler
model = None
scaler = None
feature_names = None


def load_model_and_scaler():
    """Load the trained model and scaler from saved files"""
    global model, scaler, feature_names
    
    try:
        # Get the parent directory (Electric Motor folder)
        current_dir = Path(__file__).parent.parent
        
        model_path = current_dir / 'model.save'
        scaler_path = current_dir / 'transform.save'
        features_path = current_dir / 'features.save'
        
        # Load model
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ Model loaded from {model_path}")
        
        # Load scaler
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        print(f"✓ Scaler loaded from {scaler_path}")
        
        # Load feature names
        with open(features_path, 'rb') as f:
            feature_names = pickle.load(f)
        print(f"✓ Features loaded: {feature_names}")
        
        return True
    
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure model.save, transform.save, and features.save exist in the parent directory")
        return False
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


@app.route('/')
def index():
    """Render the home page"""
    return render_template('index.html')


@app.route('/manual')
def manual_predict():
    """Render the manual prediction page"""
    return render_template('manual_predict.html')


@app.route('/sensor')
def sensor_predict():
    """Render the sensor data prediction page"""
    return render_template('sensor_predict.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle prediction requests from the web interface
    Expected JSON format:
    {
        "feature1": value1,
        "feature2": value2,
        ...
    }
    """
    try:
        if model is None or scaler is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please ensure model files are available.'
            }), 400
        
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No input data provided'
            }), 400
        
        # Create input array with proper feature order
        input_features = []
        for feature in feature_names:
            if feature in data:
                input_features.append(float(data[feature]))
            else:
                return jsonify({
                    'success': False,
                    'error': f'Missing required feature: {feature}'
                }), 400
        
        # Convert to numpy array and reshape
        input_array = np.array([input_features])
        
        # Scale the input (only if using Linear Regression)
        # Check model type
        if hasattr(model, 'coef_'):  # Linear Regression
            input_scaled = scaler.transform(input_array)
            prediction = model.predict(input_scaled)
        else:  # Random Forest or other tree-based models
            prediction = model.predict(input_array)
        
        predicted_temperature = float(prediction[0])
        
        return jsonify({
            'success': True,
            'prediction': predicted_temperature,
            'message': f'Predicted Motor Temperature: {predicted_temperature:.2f}°C'
        })
    
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': f'Invalid input values: {str(e)}'
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Prediction error: {str(e)}'
        }), 500


@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    """
    Handle batch predictions from uploaded CSV file
    """
    try:
        if model is None or scaler is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded'
            }), 400
        
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file provided'
            }), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        # Read CSV file
        df = pd.read_csv(file)
        
        # Prepare data for prediction
        input_data = df[feature_names]
        
        # Make predictions
        if hasattr(model, 'coef_'):  # Linear Regression
            input_scaled = scaler.transform(input_data)
            predictions = model.predict(input_scaled)
        else:  # Random Forest or other tree-based models
            predictions = model.predict(input_data)
        
        # Add predictions to dataframe
        df['Predicted_Temperature'] = predictions
        
        # Save results
        output_filename = 'predictions_results.csv'
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
        df.to_csv(output_path, index=False)
        
        return jsonify({
            'success': True,
            'message': f'Batch prediction completed for {len(df)} records',
            'predictions_count': len(df),
            'output_file': output_filename,
            'statistics': {
                'mean': float(predictions.mean()),
                'min': float(predictions.min()),
                'max': float(predictions.max()),
                'std': float(predictions.std())
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Batch prediction error: {str(e)}'
        }), 500


@app.route('/model-info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        }), 400
    
    return jsonify({
        'success': True,
        'model_type': type(model).__name__,
        'features': feature_names,
        'feature_count': len(feature_names),
        'status': 'Ready for predictions'
    })


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


if __name__ == '__main__':
    print("Loading model and scaler...")
    
    if load_model_and_scaler():
        print("\n" + "="*60)
        print("Flask Application: Electric Motor Temperature Prediction")
        print("="*60)
        print(f"Model Type: {type(model).__name__}")
        print(f"Features: {feature_names}")
        print("="*60)
        print("\n🚀 Starting Flask application...")
        print("Access the application at: http://localhost:5000/")
        print("\nPress Ctrl+C to stop the server\n")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please check the model files.")
