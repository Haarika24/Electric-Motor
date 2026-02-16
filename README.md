# Electric Motor Temperature Prediction using Machine Learning

## 📋 Project Overview

This project implements a **predictive maintenance solution** for electric motors using machine learning algorithms. It predicts motor temperatures based on operational data to prevent overheating, avoid equipment failures, and optimize maintenance schedules.

### Use Cases

1. **Preventive Maintenance**: Identify potential overheating before failures occur
2. **Energy Efficiency**: Optimize motor performance and reduce energy consumption
3. **Equipment Reliability**: Ensure motors operate within safe temperature ranges

---

## 🏗️ Project Structure

```
Electric Motor/
├── Rotor Temperature Detection.ipynb    # Main Jupyter notebook for data analysis & model building
├── create_dataset.py                    # Script to generate sample dataset
├── pmsm_temperature_data.csv            # Dataset (generated)
├── model.save                           # Trained model (generated after running notebook)
├── transform.save                       # Scaler/transformer (generated after running notebook)
├── features.save                        # Feature names (generated after running notebook)
├── requirements.txt                     # Python dependencies
├── README.md                            # This file
└── Flask/
    ├── app.py                           # Flask application
    ├── templates/
    │   └── index.html                   # Web UI interface
    └── static/
        └── (CSS/JS files if needed)
└── IBM scoring endpoint/                # IBM Watson integration (optional)
```

---

## 🔧 Prerequisites

### Software Requirements
- **Python 3.8+**
- **Anaconda Navigator** (recommended)
- **Jupyter Notebook**
- **Git**

### Python Packages
Install all required packages using:
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn Flask pickle-mixin
```

---

## 🚀 Getting Started

### Step 1: Create Sample Dataset
```bash
python create_dataset.py
```
This generates `pmsm_temperature_data.csv` with synthetic motor data.

### Step 2: Build and Train the Model

1. Open the Jupyter Notebook:
   ```bash
   jupyter notebook Rotor\ Temperature\ Detection.ipynb
   ```

2. Run all cells sequentially to:
   - Load and explore the dataset
   - Perform data preprocessing
   - Train ML models
   - Evaluate model performance
   - Save the trained model

**Key Sections:**
- **Data Analysis**: Univariate, Multivariate, and Descriptive analysis
- **Preprocessing**: Handling missing values, outliers, normalization
- **Model Training**: Linear Regression & Random Forest
- **Evaluation**: MSE, RMSE, MAE, R² Score

### Step 3: Run the Flask Web Application

```bash
cd Flask
python app.py
```

The application will start at: `http://localhost:5000/`

---

## 📊 Data Analysis Features

### 1. Univariate Analysis
- Distribution plots for individual features
- Histogram and density plots
- Identify data skewness

### 2. Multivariate Analysis
- Correlation matrix heatmap
- Feature relationships
- Identify multicollinearity

### 3. Descriptive Statistics
- Mean, median, mode
- Standard deviation
- Min/max values
- Missing value detection

---

## 🔄 Data Preprocessing Steps

| Step | Description |
|------|-------------|
| **Missing Values** | Drop rows with null values |
| **Negative Values** | Remove rows with negative measurements |
| **Outlier Detection** | IQR method to identify and remove outliers |
| **Feature Scaling** | StandardScaler for normalization |
| **Train-Test Split** | 80% training, 20% testing |

---

## 🤖 Machine Learning Models

### Model 1: Linear Regression
- Simple and interpretable
- Baseline model for comparison
- **Evaluation**: R² Score, RMSE

### Model 2: Random Forest Regression
- Ensemble learning approach
- Better handling of non-linear relationships
- Feature importance analysis
- **Recommended for production**

### Model Evaluation Metrics

```
┌─────────────────────────────────────┐
│ Evaluation Metrics                  │
├─────────────────────────────────────┤
│ MSE (Mean Squared Error)            │
│ RMSE (Root Mean Squared Error)      │
│ MAE (Mean Absolute Error)           │
│ R² Score (Coefficient of Determination)│
└─────────────────────────────────────┘
```

---

## 🌐 Web Application Features

### Single Prediction
- Enter motor parameters individually
- Get instant temperature prediction
- Visual result display

### Batch Prediction
- Upload CSV file with multiple records
- Process predictions in batch
- Download results with statistics

### Model Information
- View loaded model details
- Check available input features
- Verify model status

### User Interface
- Modern, responsive design
- Real-time form validation
- Loading indicators
- Error handling

---

## 📥 Input Features

Expected input parameters for prediction:
- **Motor_Load**: 0-100 %
- **Voltage**: 200-240 V
- **Current**: 10-50 A
- **Ambient_Temp**: 15-35 °C
- **Operating_Hours**: 0-24 hours
- **Efficiency**: 80-98 %
- **Vibration**: 0.1-5.0 units
- **Power_Factor**: 0.7-1.0

---

## 🔌 API Endpoints

### `/` (GET)
Returns the main HTML interface

### `/predict` (POST)
Single prediction endpoint

**Request:**
```json
{
  "Motor_Load": 75,
  "Voltage": 220,
  "Current": 30,
  "Ambient_Temp": 25,
  "Operating_Hours": 8,
  "Efficiency": 92,
  "Vibration": 2.5,
  "Power_Factor": 0.95
}
```

**Response:**
```json
{
  "success": true,
  "prediction": 65.42,
  "message": "Predicted Motor Temperature: 65.42°C"
}
```

### `/batch-predict` (POST)
Batch prediction endpoint (CSV upload)

**Response:**
```json
{
  "success": true,
  "message": "Batch prediction completed for 100 records",
  "predictions_count": 100,
  "statistics": {
    "mean": 65.5,
    "min": 45.3,
    "max": 85.2,
    "std": 8.5
  }
}
```

### `/model-info` (GET)
Get model information

**Response:**
```json
{
  "success": true,
  "model_type": "RandomForestRegressor",
  "features": ["Motor_Load", "Voltage", ...],
  "feature_count": 8,
  "status": "Ready for predictions"
}
```

---

## 📈 Project Objectives

By completing this project, you will:

✅ Understand how to identify regression vs classification problems  
✅ Learn data preprocessing and cleaning techniques  
✅ Apply ML algorithms appropriately to datasets  
✅ Evaluate model accuracy using various metrics  
✅ Build web applications with Flask  
✅ Deploy ML models for real-world use  

---

## 🎯 Next Steps (for extension)

1. **Model Improvement**
   - Hyperparameter tuning
   - Cross-validation
   - Feature engineering

2. **Advanced Features**
   - Real-time monitoring dashboard
   - Anomaly detection
   - Predictive alerts

3. **Deployment**
   - Docker containerization
   - Cloud deployment (AWS, Azure, GCP)
   - REST API documentation

4. **Integration**
   - IBM Watson integration
   - IoT sensor integration
   - Database integration

---

## 📝 Common Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Generate sample dataset
python create_dataset.py

# Run Jupyter Notebook
jupyter notebook "Rotor Temperature Detection.ipynb"

# Start Flask application
cd Flask
python app.py

# Access web interface
http://localhost:5000/
```

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| **Model not found** | Run Jupyter notebook to generate model.save |
| **Missing dependencies** | Run `pip install -r requirements.txt` |
| **Port 5000 in use** | Change port in app.py or kill process using port |
| **CSV upload fails** | Ensure CSV has correct column names matching features |

---

## 📚 Learning Resources

- **Machine Learning**: scikit-learn documentation
- **Data Visualization**: matplotlib & seaborn tutorials
- **Web Development**: Flask documentation
- **Jupyter Notebooks**: IPython documentation

---

## 👥 Credits

**Siddharth Group of Institutions**  
Electric Motor Temperature Prediction Project  
ML Model v1.0

---

## 📄 License

This project is provided for educational purposes.

---

## ✉️ Contact & Support

For questions or issues, please contact the development team.

---

**Last Updated**: February 2026  
**Status**: Production Ready ✓
