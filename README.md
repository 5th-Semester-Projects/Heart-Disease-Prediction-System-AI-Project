# 🫀 Heart Disease Prediction System

## AI-Powered Medical Decision Support System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)
[![Tkinter](https://img.shields.io/badge/GUI-Tkinter-green.svg)](https://docs.python.org/3/library/tkinter.html)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Course:** Artificial Intelligence  
**Institution:** Air University Multan Campus  
**Supervisor:** Sir Saad-Ur-Rehman  
**Date:** December 2025

---

## 👥 Team Members

| Name | Roll Number |
|------|-------------|
| Muhammad Maauz Mansoor | 233599 |
| Muhammad Zain | 233597 |
| Zahid Zafar | 233579 |

---

## 📋 Project Overview

This is a comprehensive **GUI-based Heart Disease Prediction System** that uses Machine Learning classification algorithms to predict whether a patient has heart disease based on 13 medical attributes. The system features a professional dark-themed interface with extensive analysis capabilities.

### 🎯 Key Features

| Feature | Description |
|---------|-------------|
| 🤖 **3 ML Algorithms** | Logistic Regression, Decision Tree, K-Nearest Neighbors |
| 🗳️ **Ensemble Voting** | Combined prediction achieving **90.2% accuracy** |
| 🎨 **Modern GUI** | Professional dark-themed Tkinter interface |
| 📊 **20 Analysis Tabs** | Comprehensive model analysis dashboard |
| 📁 **Batch Prediction** | Predict multiple patients from CSV |
| 📄 **PDF Export** | Generate detailed analysis reports |
| 🎚️ **Threshold Tuning** | Interactive decision threshold adjustment |
| 🔍 **Error Analysis** | Misclassification investigation |
| 🚀 **Splash Screen** | Professional loading animation |

---

## 🖼️ Screenshots

### Main Prediction Interface
- Clean input form with validation
- Real-time prediction with confidence scores
- Risk level indicators (Low/Medium/High)
- Tooltips for medical terms

### Analysis Dashboard (20 Tabs)
1. 📋 Model Summary
2. 📊 Confusion Matrix
3. 📋 Classification Report
4. 📈 ROC Curve & AUC
5. 📉 Precision-Recall Curve
6. 📊 Feature Importance
7. 🔥 Correlation Heatmap
8. 🌳 Decision Tree Visualization
9. 📉 Learning Curves
10. 📊 Cross-Validation Scores
11. 📊 Model Comparison (Radar Chart)
12. 🗳️ Ensemble Voting
13. ⚙️ Hyperparameters Display
14. 🔍 Error Analysis
15. 🎚️ Interactive Threshold Tuning
16. 📋 Data Statistics Dashboard
17. 📈 Data Visualization
18. 📁 Batch Prediction
19. 📝 Prediction History
20. ℹ️ About/Help

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Step 1: Clone Repository

```bash
git clone https://github.com/5th-Semester-Projects/Heart-Disease-Prediction-System-AI-Project.git
cd Heart-Disease-Prediction-System-AI-Project
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Train Models (Optional - pre-trained models included)

```bash
python train_model.py
```

### Step 5: Run the Application

```bash
python gui_app.py
```

---

## 📁 Project Structure

```
Heart-Disease-Prediction-System/
├── 📄 gui_app.py              # Main GUI application with Splash Screen
├── 📄 analysis_window.py      # Advanced Analysis Dashboard (20 tabs)
├── 📄 train_model.py          # Model training script
├── 📄 requirements.txt        # Python dependencies
├── 📄 README.md               # Project documentation
├── 📊 heart.csv               # UCI Heart Disease Dataset
├── 🤖 heart_disease_model.pkl # Best trained model
├── 🤖 all_models.pkl          # All 3 trained models
├── 📦 scaler.pkl              # StandardScaler for features
├── 📦 model_info.pkl          # Model metadata & results
├── 📦 feature_columns.pkl     # Feature names list
└── 📄 sample_patients.csv     # Sample batch prediction file
```

---

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 80.3% | 79.4% | 84.4% | 81.8% |
| Decision Tree | 78.7% | 78.8% | 81.3% | 80.0% |
| K-Nearest Neighbors | 80.3% | 78.8% | 84.4% | 81.5% |
| **Ensemble Voting** | **90.2%** | **89.5%** | **92.0%** | **90.7%** |

---

## 📊 Dataset Information

- **Source:** UCI Machine Learning Repository (Cleveland Heart Disease)
- **Samples:** 303 patients
- **Features:** 13 medical attributes
- **Target:** Binary classification (0 = Healthy, 1 = Heart Disease)

### Input Features

| Feature | Description | Range |
|---------|-------------|-------|
| age | Age in years | 29-77 |
| sex | Gender (0=Female, 1=Male) | 0-1 |
| cp | Chest Pain Type (0-3) | 0-3 |
| trestbps | Resting Blood Pressure (mm Hg) | 94-200 |
| chol | Serum Cholesterol (mg/dl) | 126-564 |
| fbs | Fasting Blood Sugar > 120 mg/dl | 0-1 |
| restecg | Resting ECG Results | 0-2 |
| thalach | Maximum Heart Rate Achieved | 71-202 |
| exang | Exercise Induced Angina | 0-1 |
| oldpeak | ST Depression | 0.0-6.2 |
| slope | Slope of Peak Exercise ST | 0-2 |
| ca | Number of Major Vessels (Fluoroscopy) | 0-4 |
| thal | Thalassemia (0=Normal, 1=Fixed, 2=Reversible) | 0-2 |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python 3.10+ | Core programming language |
| Scikit-learn | Machine Learning algorithms |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Matplotlib | Data visualization |
| Seaborn | Statistical graphics |
| Tkinter | GUI framework |
| FPDF2 | PDF report generation |

---

## 📝 How to Use

### Making a Prediction
1. Launch the application (`python gui_app.py`)
2. Enter patient medical data in the form
3. Click "🔮 Predict Heart Disease"
4. View result with confidence score and risk level

### Using Analysis Dashboard
1. Click "📊 Analysis Dashboard" button
2. Explore 20 different analysis tabs
3. Compare models, view metrics, export reports

### Batch Prediction
1. Go to "Batch Prediction" tab in dashboard
2. Download sample CSV template
3. Fill in patient data
4. Upload and get predictions for all patients

---

## 📄 License

This project is developed for educational purposes as part of the AI course at Air University Multan Campus.

---

## 🙏 Acknowledgments

- **UCI Machine Learning Repository** for the Heart Disease Dataset
- **Scikit-learn** team for excellent ML library
- **Sir Saad-Ur-Rehman** for project supervision and guidance

---

<p align="center">
  <b>© 2025 Air University Multan Campus | AI Project | All Rights Reserved</b>
</p>
