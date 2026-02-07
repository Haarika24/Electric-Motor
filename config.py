"""
Configuration and utility functions for the Electric Motor Temperature Prediction system
"""

import os
from pathlib import Path

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Flask Configuration
class Config:
    """Base configuration"""
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-key-change-in-production'
    DEBUG = False
    TESTING = False
    
class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    FLASK_ENV = 'development'

class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    FLASK_ENV = 'production'

class TestingConfig(Config):
    """Testing configuration"""
    TESTING = True
    DEBUG = True

# Model paths
MODEL_PATH = PROJECT_ROOT / 'model.save'
SCALER_PATH = PROJECT_ROOT / 'transform.save'
FEATURES_PATH = PROJECT_ROOT / 'features.save'

# Data paths
DATASET_PATH = PROJECT_ROOT / 'pmsm_temperature_data.csv'

# Feature information
FEATURE_DESCRIPTIONS = {
    'Motor_Load': 'Motor Load Percentage (0-100%)',
    'Voltage': 'Operating Voltage (200-240V)',
    'Current': 'Operating Current (10-50A)',
    'Ambient_Temp': 'Ambient Temperature (15-35°C)',
    'Operating_Hours': 'Operating Hours (0-24)',
    'Efficiency': 'Motor Efficiency (80-98%)',
    'Vibration': 'Vibration Level (0.1-5.0)',
    'Power_Factor': 'Power Factor (0.7-1.0)'
}

# Temperature prediction ranges
TEMPERATURE_RANGES = {
    'normal': (30, 60),      # Normal operating range
    'warning': (60, 80),     # Warning range
    'critical': (80, 120)    # Critical range
}

def get_temperature_status(temp):
    """
    Get temperature status based on prediction
    
    Args:
        temp: Predicted temperature value
        
    Returns:
        Dictionary with status and recommendations
    """
    if temp <= TEMPERATURE_RANGES['normal'][1]:
        return {
            'status': 'NORMAL',
            'color': 'green',
            'recommendation': 'Motor operating normally. Continue regular monitoring.'
        }
    elif temp <= TEMPERATURE_RANGES['warning'][1]:
        return {
            'status': 'WARNING',
            'color': 'orange',
            'recommendation': 'Temperature elevated. Reduce load or improve cooling.'
        }
    else:
        return {
            'status': 'CRITICAL',
            'color': 'red',
            'recommendation': 'CRITICAL: Stop operation immediately. Perform maintenance.'
        }

# Sample CSV format for batch prediction
SAMPLE_CSV_CONTENT = """Motor_Load,Voltage,Current,Ambient_Temp,Operating_Hours,Efficiency,Vibration,Power_Factor
75,220,30,25,8,92,2.5,0.95
50,230,20,22,4,95,1.2,0.98
90,215,45,28,12,88,3.8,0.92
"""
