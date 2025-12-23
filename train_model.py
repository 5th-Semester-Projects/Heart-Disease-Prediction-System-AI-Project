"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           HEART DISEASE PREDICTION SYSTEM - MODEL TRAINING                   ║
║══════════════════════════════════════════════════════════════════════════════║
║  This script trains multiple Machine Learning classification algorithms      ║
║  on the UCI Heart Disease Dataset and compares their performance.            ║
║                                                                              ║
║  Dataset: UCI Heart Disease Dataset (Cleveland)                              ║
║  Source: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset   ║
║  Original: UCI Machine Learning Repository                                   ║
║                                                                              ║
║  Authors: Muhammad Maauz Mansoor (233599)                                    ║
║           Muhammad Zain (233597)                                             ║
║           Zahid Zafar (233579)                                               ║
║                                                                              ║
║  Course: Artificial Intelligence                                             ║
║  Institution: Air University Multan Campus                                   ║
║  Date: December 2025                                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

HOW IT WORKS:
=============
1. DATA LOADING: Dataset is loaded from local file or downloaded from GitHub
   (Original source: UCI/Kaggle Heart Disease Dataset - Cleveland)

2. DATA PREPROCESSING:
   - Missing values are handled (dropped or filled)
   - Features are normalized using StandardScaler (mean=0, std=1)
   - Data is split into 80% training and 20% testing sets

3. MODEL TRAINING: 3 classification algorithms are trained:
   - Logistic Regression: Uses sigmoid function to predict probability
   - Decision Tree: Creates a tree of decisions based on feature thresholds
   - K-Nearest Neighbors: Classifies based on k closest training examples

4. EVALUATION: Each model is evaluated using:
   - Accuracy: (TP+TN)/(TP+TN+FP+FN) - Overall correctness
   - Precision: TP/(TP+FP) - How many predicted positives are correct
   - Recall: TP/(TP+FN) - How many actual positives are detected
   - F1-Score: Harmonic mean of precision and recall
   - Training Time: How fast the model trains

5. MODEL SELECTION: Best model is selected based on accuracy and saved for GUI
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix)
import pickle
import os
import time
import warnings
warnings.filterwarnings('ignore')


def print_header():
    """Print beautiful header"""
    print("\n")
    print("╔" + "═"*78 + "╗")
    print("║" + " "*20 + "🫀 HEART DISEASE PREDICTION SYSTEM" + " "*23 + "║")
    print("║" + " "*25 + "MODEL TRAINING MODULE" + " "*32 + "║")
    print("╠" + "═"*78 + "╣")
    print("║  Authors: Muhammad Maauz Mansoor, Muhammad Zain, Zahid Zafar" + " "*16 + "║")
    print("║  Course: Artificial Intelligence | Air University Multan Campus" + " "*12 + "║")
    print("║  Date: December 2025" + " "*57 + "║")
    print("╚" + "═"*78 + "╝")


def load_data():
    """Load UCI Heart Disease Dataset from Kaggle/UCI Repository"""
    print("\n" + "─"*80)
    print("📂 STEP 1: LOADING DATASET")
    print("─"*80)
    
    if os.path.exists('heart.csv'):
        df = pd.read_csv('heart.csv')
        print("✅ Dataset loaded from local file: heart.csv")
    else:
        url = "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv"
        try:
            print("⏳ Downloading UCI Heart Disease Dataset from online source...")
            df = pd.read_csv(url)
            df.to_csv('heart.csv', index=False)
            print("✅ Dataset downloaded and saved as heart.csv")
        except Exception as e:
            print(f"❌ Error downloading dataset: {e}")
            print("\n📋 MANUAL DOWNLOAD:")
            print("   URL: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset")
            return None
    
    print(f"\n📊 Dataset Information:")
    print(f"   • Source: UCI Heart Disease Dataset (Cleveland) via Kaggle")
    print(f"   • Total Samples: {len(df)}")
    print(f"   • Total Features: {len(df.columns)-1}")
    
    return df


def preprocess_data(df):
    """Preprocess and prepare data"""
    print("\n" + "─"*80)
    print("🔧 STEP 2: DATA PREPROCESSING")
    print("─"*80)
    
    print(f"\n📊 Dataset Shape: {df.shape}")
    
    # Handle missing values
    missing = df.isnull().sum().sum()
    print(f"📊 Missing Values: {missing}")
    if missing > 0:
        df = df.dropna()
    
    feature_columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    
    available_features = [col for col in feature_columns if col in df.columns]
    target_col = 'target' if 'target' in df.columns else df.columns[-1]
    
    X = df[available_features]
    y = (df[target_col] > 0).astype(int)
    
    print(f"\n📊 Target Distribution:")
    print(f"   • Healthy (0): {(y == 0).sum()} ({(y == 0).sum()/len(y)*100:.1f}%)")
    print(f"   • Disease (1): {(y == 1).sum()} ({(y == 1).sum()/len(y)*100:.1f}%)")
    
    return X, y, available_features


def train_models(X_train, X_test, y_train, y_test):
    """Train 7 classification models and compare"""
    print("\n" + "─"*80)
    print("🤖 STEP 3: TRAINING 3 CLASSIFICATION ALGORITHMS")
    print("─"*80)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 3 Classification Algorithms (as per proposal)
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = {}
    best_model = None
    best_accuracy = 0
    best_model_name = ""
    
    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"🔹 {name}")
        print(f"{'='*60}")
        
        # Training time
        start = time.time()
        model.fit(X_train_scaled, y_train)
        train_time = time.time() - start
        
        # Prediction time
        start = time.time()
        y_pred = model.predict(X_test_scaled)
        pred_time = time.time() - start
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        # Cross-validation
        cv = cross_val_score(model, X_train_scaled, y_train, cv=5)
        
        results[name] = {
            'accuracy': acc, 'precision': prec, 'recall': rec, 'f1_score': f1,
            'confusion_matrix': cm, 'training_time': train_time,
            'prediction_time': pred_time, 'cv_score': cv.mean(), 'cv_std': cv.std(),
            'model': model
        }
        
        print(f"   Accuracy:       {acc*100:6.2f}%")
        print(f"   Precision:      {prec*100:6.2f}%")
        print(f"   Recall:         {rec*100:6.2f}%")
        print(f"   F1-Score:       {f1*100:6.2f}%")
        print(f"   CV Score:       {cv.mean()*100:6.2f}% (±{cv.std()*100:.2f}%)")
        print(f"   Training Time:  {train_time*1000:8.3f} ms")
        print(f"   Prediction:     {pred_time*1000:8.3f} ms")
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_model_name = name
    
    return results, best_model, best_model_name, scaler


def print_comparison(results):
    """Print final comparison report"""
    print("\n" + "═"*80)
    print("                    📊 FINAL MODEL COMPARISON REPORT")
    print("═"*80)
    
    # Sort by accuracy
    sorted_res = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    print("\n┌─────────────────────────┬──────────┬───────────┬──────────┬──────────┐")
    print("│ Model                   │ Accuracy │ Precision │  Recall  │ F1-Score │")
    print("├─────────────────────────┼──────────┼───────────┼──────────┼──────────┤")
    
    for i, (name, m) in enumerate(sorted_res):
        medal = "🥇" if i==0 else "🥈" if i==1 else "🥉" if i==2 else "  "
        print(f"│{medal}{name:22s} │ {m['accuracy']*100:6.2f}%  │  {m['precision']*100:6.2f}%  │ {m['recall']*100:6.2f}%  │ {m['f1_score']*100:6.2f}%  │")
    
    print("└─────────────────────────┴──────────┴───────────┴──────────┴──────────┘")
    
    # Speed comparison
    print("\n" + "─"*80)
    print("                         ⏱️ SPEED COMPARISON")
    print("─"*80)
    
    speed_sorted = sorted(results.items(), key=lambda x: x[1]['training_time'])
    
    print("\n┌─────────────────────────┬─────────────────┬──────────────────┐")
    print("│ Model                   │  Training Time  │  Prediction Time │")
    print("├─────────────────────────┼─────────────────┼──────────────────┤")
    
    for name, m in speed_sorted:
        print(f"│ {name:23s} │  {m['training_time']*1000:10.3f} ms  │   {m['prediction_time']*1000:10.3f} ms  │")
    
    print("└─────────────────────────┴─────────────────┴──────────────────┘")
    
    # Winners
    print("\n" + "═"*80)
    print("                              🏆 WINNERS")
    print("═"*80)
    print(f"\n   🎯 MOST ACCURATE: {sorted_res[0][0]} ({sorted_res[0][1]['accuracy']*100:.2f}%)")
    print(f"   ⚡ FASTEST:       {speed_sorted[0][0]} ({speed_sorted[0][1]['training_time']*1000:.3f} ms)")


def save_model(model, scaler, features, model_name, results):
    """Save all models and data"""
    print("\n" + "─"*80)
    print("💾 STEP 4: SAVING MODELS")
    print("─"*80)
    
    with open('heart_disease_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('feature_columns.pkl', 'wb') as f:
        pickle.dump(features, f)
    
    model_info = {
        'model_name': model_name,
        'feature_columns': features,
        'all_results': {n: {k: v for k, v in r.items() if k != 'model'} for n, r in results.items()}
    }
    with open('model_info.pkl', 'wb') as f:
        pickle.dump(model_info, f)
    
    all_models = {n: r['model'] for n, r in results.items()}
    with open('all_models.pkl', 'wb') as f:
        pickle.dump(all_models, f)
    
    print("   ✅ All models and data saved successfully!")


def main():
    print_header()
    
    df = load_data()
    if df is None:
        return
    
    X, y, features = preprocess_data(df)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n📊 Train: {len(X_train)} | Test: {len(X_test)}")
    
    results, best_model, best_name, scaler = train_models(X_train, X_test, y_train, y_test)
    print_comparison(results)
    save_model(best_model, scaler, features, best_name, results)
    
    print("\n" + "╔" + "═"*78 + "╗")
    print("║" + " "*25 + "✅ TRAINING COMPLETE!" + " "*32 + "║")
    print("║" + " "*12 + "Now run: python gui_app.py" + " "*39 + "║")
    print("╚" + "═"*78 + "╝\n")


if __name__ == "__main__":
    main()
