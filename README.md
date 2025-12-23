# 🫀 Heart Disease Prediction System

## AI-Powered Medical Diagnosis Application

**Course:** Artificial Intelligence  
**Institution:** Air University Multan Campus  
**Date:** December 2025

### 👥 Team Members

- Muhammad Maauz Mansoor (233599)
- Muhammad Zain (233597)
- Zahid Zafar (233579)

---

## 📋 Project Overview

This is a GUI-based Heart Disease Prediction System that uses Machine Learning classification algorithms to predict whether a patient has heart disease based on their medical attributes.

### Features

- ✅ Logistic Regression, Decision Tree, and K-Nearest Neighbors algorithms
- ✅ Modern Tkinter GUI interface
- ✅ Real-time prediction with confidence scores
- ✅ Sample data loading for testing
- ✅ Performance metrics comparison

---

## 🚀 How to Run

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Download Dataset

1. Go to: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
2. Download `heart.csv`
3. Place it in the project folder

**OR** the script will automatically download it when you run training.

### Step 3: Train the Model

```bash
python train_model.py
```

This will:

- Load and preprocess the dataset
- Train 3 ML models (Logistic Regression, Decision Tree, KNN)
- Compare their performance
- Save the best model

### Step 4: Run the GUI Application

```bash
python gui_app.py
```

---

## 📁 Project Structure

```
Project/
├── train_model.py          # Model training script
├── gui_app.py              # GUI application
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── heart.csv               # Dataset (download from Kaggle)
├── heart_disease_model.pkl # Trained model (generated)
├── scaler.pkl              # Feature scaler (generated)
├── model_info.pkl          # Model metadata (generated)
└── feature_columns.pkl     # Feature names (generated)
```

---

## 📊 Input Features

| Feature  | Description                     | Range   |
| -------- | ------------------------------- | ------- |
| age      | Age in years                    | 29-77   |
| sex      | Gender (0=Female, 1=Male)       | 0-1     |
| cp       | Chest Pain Type                 | 0-3     |
| trestbps | Resting Blood Pressure (mm Hg)  | 94-200  |
| chol     | Serum Cholesterol (mg/dl)       | 126-564 |
| fbs      | Fasting Blood Sugar > 120 mg/dl | 0-1     |
| restecg  | Resting ECG Results             | 0-2     |
| thalach  | Maximum Heart Rate Achieved     | 71-202  |
| exang    | Exercise Induced Angina         | 0-1     |
| oldpeak  | ST Depression                   | 0-6.2   |
| slope    | Slope of ST Segment             | 0-2     |
| ca       | Number of Major Vessels         | 0-4     |
| thal     | Thalassemia                     | 0-3     |

---

## 🎯 Expected Results

- Prediction accuracy: **80-90%**
- Comparison of 3 ML algorithms
- Best model selection based on accuracy

---

## 📸 Screenshots

The GUI features:

- Modern dark theme interface
- Input fields with tooltips
- Real-time prediction
- Color-coded results (Green = No Disease, Red = Disease)
- Confidence percentage display

---

## ⚠️ Disclaimer

This system is for **educational purposes only** and should NOT be used for actual medical diagnosis. Always consult a qualified healthcare professional for medical advice.

---

## 📚 References

- UCI Heart Disease Dataset
- Scikit-learn Documentation
- Python Tkinter Documentation

---

**© 2025 Air University Multan Campus**
