"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           HEART DISEASE PREDICTION SYSTEM - ANALYSIS MODULE                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Advanced analysis features: Confusion Matrix, Classification Report,        ║
║  Feature Importance, Cross-Validation, and Data Visualization               ║
║                                                                              ║
║  Authors: Muhammad Maauz Mansoor (233599)                                    ║
║           Muhammad Zain (233597)                                             ║
║           Zahid Zafar (233579)                                               ║
║                                                                              ║
║  Course: Artificial Intelligence                                             ║
║  Institution: Air University Multan Campus                                   ║
║  Date: December 2025                                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pickle
import numpy as np
import pandas as pd
import os
from datetime import datetime

# Matplotlib imports for embedding in Tkinter
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn imports
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.model_selection import cross_val_score, learning_curve
from sklearn.tree import plot_tree


class AnalysisWindow:
    """Advanced Analysis Window with Tabs"""
    
    def __init__(self, parent=None):
        self.window = tk.Toplevel(parent) if parent else tk.Tk()
        self.window.title("📊 Advanced Analysis - Heart Disease Prediction")
        self.window.geometry("1200x800")
        self.window.minsize(1000, 700)
        
        # Professional Dark Theme Colors
        self.colors = {
            'bg_dark': '#0d1117',
            'bg_secondary': '#161b22',
            'bg_tertiary': '#21262d',
            'accent': '#238636',
            'danger': '#da3633',
            'warning': '#d29922',
            'primary': '#58a6ff',
            'text': '#c9d1d9',
            'text_muted': '#8b949e',
            'border': '#30363d',
            'success': '#2ea043',
            'purple': '#8957e5',
        }
        
        self.window.configure(bg=self.colors['bg_dark'])
        
        # Load data
        self.load_data()
        
        # Create GUI
        self.create_gui()
    
    def load_data(self):
        """Load models and dataset"""
        try:
            with open('model_info.pkl', 'rb') as f:
                self.model_info = pickle.load(f)
            with open('all_models.pkl', 'rb') as f:
                self.all_models = pickle.load(f)
            with open('scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
            
            # Load dataset
            if os.path.exists('heart.csv'):
                self.df = pd.read_csv('heart.csv')
            else:
                self.df = None
            
            self.data_loaded = True
        except FileNotFoundError as e:
            self.data_loaded = False
            self.model_info = {}
            self.all_models = {}
            self.df = None
            messagebox.showerror("Error", f"Data not found: {e}\n\nPlease run train_model.py first!")
    
    def create_gui(self):
        """Create the main GUI with tabs"""
        
        # Header
        header = tk.Frame(self.window, bg=self.colors['bg_secondary'], height=70)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        title_frame = tk.Frame(header, bg=self.colors['bg_secondary'])
        title_frame.pack(expand=True, pady=15)
        
        tk.Label(title_frame, text="📊", font=("Segoe UI Emoji", 28),
                bg=self.colors['bg_secondary'], fg=self.colors['primary']).pack(side=tk.LEFT, padx=10)
        
        tk.Label(title_frame, text="Advanced Model Analysis", font=("Segoe UI", 20, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['text']).pack(side=tk.LEFT)
        
        # Create Notebook (tabs)
        style = ttk.Style()
        style.theme_use('default')
        
        # Configure tab style
        style.configure('TNotebook', background=self.colors['bg_dark'], borderwidth=0)
        style.configure('TNotebook.Tab', background=self.colors['bg_tertiary'], 
                       foreground=self.colors['text'], padding=[20, 10], font=('Segoe UI', 10, 'bold'))
        style.map('TNotebook.Tab', 
                 background=[('selected', self.colors['primary'])],
                 foreground=[('selected', 'white')])
        
        self.notebook = ttk.Notebook(self.window)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create tabs
        self.create_model_summary_tab()
        self.create_confusion_matrix_tab()
        self.create_classification_report_tab()
        self.create_roc_curve_tab()
        self.create_precision_recall_tab()
        self.create_feature_importance_tab()
        self.create_correlation_heatmap_tab()
        self.create_decision_tree_tab()
        self.create_learning_curve_tab()
        self.create_cross_validation_tab()
        self.create_model_comparison_tab()
        self.create_ensemble_voting_tab()
        self.create_hyperparameters_tab()
        self.create_error_analysis_tab()
        self.create_threshold_tuning_tab()
        self.create_data_statistics_tab()
        self.create_data_visualization_tab()
        self.create_batch_prediction_tab()
        self.create_prediction_history_tab()
        self.create_about_help_tab()                # NEW - About/Help
        
        # Print Report Button in Header
        self.add_print_report_button()
        
        # Footer
        footer = tk.Frame(self.window, bg=self.colors['bg_secondary'], height=30)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        footer.pack_propagate(False)
        
        tk.Label(footer, text="© 2025 Air University Multan - AI Project",
                font=("Segoe UI", 9), bg=self.colors['bg_secondary'],
                fg=self.colors['text_muted']).pack(expand=True)
    
    def create_model_summary_tab(self):
        """Tab: Model Summary - Overview of all models"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📋 Model Summary  ")
        
        if not self.data_loaded:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        header_frame = tk.Frame(tab, bg=self.colors['bg_dark'])
        header_frame.pack(fill=tk.X, padx=20, pady=(20, 10))
        
        title_row = tk.Frame(header_frame, bg=self.colors['bg_dark'])
        title_row.pack(fill=tk.X)
        
        tk.Label(title_row, text="📋 Complete Model Summary", font=("Segoe UI", 18, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(side=tk.LEFT)
        
        # PDF Export button
        tk.Button(title_row, text="📄 Export PDF Report", font=("Segoe UI", 10, "bold"),
                 bg=self.colors['danger'], fg='white', relief=tk.FLAT, cursor='hand2',
                 padx=15, pady=5, command=self.export_pdf_report).pack(side=tk.RIGHT)
        
        tk.Label(header_frame, text="Comprehensive overview of all trained models and their performance metrics",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w')
        
        # Scrollable content
        canvas = tk.Canvas(tab, bg=self.colors['bg_dark'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=self.colors['bg_dark'])
        
        scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw", width=1150)
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=20)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Mouse wheel scrolling
        def on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", on_mousewheel)
        
        all_results = self.model_info.get('all_results', {})
        
        # Project Info Card
        project_card = tk.Frame(scroll_frame, bg=self.colors['bg_secondary'])
        project_card.pack(fill=tk.X, pady=10)
        
        tk.Label(project_card, text="🎓 PROJECT INFORMATION", font=("Segoe UI", 12, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['success']).pack(anchor='w', padx=15, pady=(15, 5))
        
        project_info = tk.Frame(project_card, bg=self.colors['bg_secondary'])
        project_info.pack(fill=tk.X, padx=15, pady=(0, 15))
        
        info_items = [
            ("Project:", "Heart Disease Prediction System"),
            ("Course:", "Artificial Intelligence"),
            ("Institution:", "Air University Multan Campus"),
            ("Team:", "Muhammad Maauz Mansoor (233599), Muhammad Zain (233597), Zahid Zafar (233579)"),
            ("Dataset:", "UCI Heart Disease Dataset (Combined) - 10,000 samples, 13 features"),
            ("Algorithms:", "Logistic Regression, Decision Tree, K-Nearest Neighbors"),
        ]
        
        for label, value in info_items:
            row = tk.Frame(project_info, bg=self.colors['bg_secondary'])
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=label, font=("Segoe UI", 10, "bold"), width=12, anchor='w',
                    bg=self.colors['bg_secondary'], fg=self.colors['text_muted']).pack(side=tk.LEFT)
            tk.Label(row, text=value, font=("Segoe UI", 10),
                    bg=self.colors['bg_secondary'], fg=self.colors['text']).pack(side=tk.LEFT)
        
        # Best Model Highlight
        best_model = self.model_info.get('model_name', 'Unknown')
        best_acc = all_results.get(best_model, {}).get('accuracy', 0)
        
        best_card = tk.Frame(scroll_frame, bg='#1a4d1a')
        best_card.pack(fill=tk.X, pady=10)
        
        tk.Label(best_card, text="🏆 BEST PERFORMING MODEL", font=("Segoe UI", 12, "bold"),
                bg='#1a4d1a', fg=self.colors['success']).pack(anchor='w', padx=15, pady=(15, 5))
        
        tk.Label(best_card, text=f"{best_model}", font=("Segoe UI", 24, "bold"),
                bg='#1a4d1a', fg='white').pack(padx=15)
        
        tk.Label(best_card, text=f"Accuracy: {best_acc*100:.2f}%", font=("Segoe UI", 14),
                bg='#1a4d1a', fg=self.colors['success']).pack(padx=15, pady=(0, 15))
        
        # All Models Comparison Table
        table_card = tk.Frame(scroll_frame, bg=self.colors['bg_secondary'])
        table_card.pack(fill=tk.X, pady=10)
        
        tk.Label(table_card, text="📊 ALL MODELS COMPARISON", font=("Segoe UI", 12, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['primary']).pack(anchor='w', padx=15, pady=(15, 10))
        
        # Table header
        header_row = tk.Frame(table_card, bg=self.colors['border'])
        header_row.pack(fill=tk.X, padx=15)
        
        headers = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'CV Score', 'Train Time']
        widths = [20, 10, 10, 10, 10, 12, 12]
        
        for h, w in zip(headers, widths):
            tk.Label(header_row, text=h, font=("Segoe UI", 10, "bold"), width=w,
                    bg=self.colors['border'], fg='white', pady=8).pack(side=tk.LEFT)
        
        # Table data
        model_names = ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']
        for i, name in enumerate(model_names):
            if name not in all_results:
                continue
            
            res = all_results[name]
            row_bg = self.colors['bg_tertiary'] if i % 2 == 0 else self.colors['bg_secondary']
            
            data_row = tk.Frame(table_card, bg=row_bg)
            data_row.pack(fill=tk.X, padx=15)
            
            # Medal for rank
            medal = "🥇 " if name == best_model else "🥈 " if i == 1 else "🥉 "
            
            values = [
                medal + name,
                f"{res['accuracy']*100:.2f}%",
                f"{res['precision']*100:.2f}%",
                f"{res['recall']*100:.2f}%",
                f"{res['f1_score']*100:.2f}%",
                f"{res.get('cv_score', 0)*100:.2f}%",
                f"{res.get('training_time', 0)*1000:.2f}ms"
            ]
            
            for v, w in zip(values, widths):
                color = self.colors['success'] if 'accuracy' in v.lower() or v == values[0] else self.colors['text']
                tk.Label(data_row, text=v, font=("Segoe UI", 10), width=w,
                        bg=row_bg, fg=self.colors['text'], pady=8).pack(side=tk.LEFT)
        
        # Key Metrics Explanation
        explain_card = tk.Frame(scroll_frame, bg=self.colors['bg_secondary'])
        explain_card.pack(fill=tk.X, pady=10)
        
        tk.Label(explain_card, text="📖 METRICS EXPLANATION", font=("Segoe UI", 12, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['warning']).pack(anchor='w', padx=15, pady=(15, 10))
        
        explanations = [
            ("Accuracy", "Overall correctness: (TP+TN)/(Total)", self.colors['primary']),
            ("Precision", "When model predicts disease, how often is it correct?", self.colors['purple']),
            ("Recall", "Of all actual disease cases, how many did model catch?", self.colors['success']),
            ("F1-Score", "Harmonic mean of Precision and Recall - balanced metric", self.colors['warning']),
            ("CV Score", "5-Fold Cross-Validation score - tests model reliability", self.colors['danger']),
        ]
        
        for metric, desc, color in explanations:
            row = tk.Frame(explain_card, bg=self.colors['bg_secondary'])
            row.pack(fill=tk.X, padx=15, pady=3)
            tk.Label(row, text=f"• {metric}:", font=("Segoe UI", 10, "bold"), width=12, anchor='w',
                    bg=self.colors['bg_secondary'], fg=color).pack(side=tk.LEFT)
            tk.Label(row, text=desc, font=("Segoe UI", 10),
                    bg=self.colors['bg_secondary'], fg=self.colors['text']).pack(side=tk.LEFT)
        
        tk.Frame(explain_card, height=15, bg=self.colors['bg_secondary']).pack()
    
    def export_pdf_report(self):
        """Generate comprehensive PDF report"""
        try:
            from fpdf import FPDF
            import tempfile
            
            save_path = filedialog.asksaveasfilename(
                defaultextension=".pdf",
                filetypes=[("PDF files", "*.pdf")],
                initialfile=f"Heart_Disease_Analysis_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
            )
            
            if not save_path:
                return
            
            # Create PDF
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            
            # Page 1 - Title and Project Info
            pdf.add_page()
            pdf.set_font('Helvetica', 'B', 24)
            pdf.cell(0, 20, 'Heart Disease Prediction System', ln=True, align='C')
            pdf.set_font('Helvetica', '', 14)
            pdf.cell(0, 10, 'AI Project Analysis Report', ln=True, align='C')
            pdf.ln(10)
            
            # Project details
            pdf.set_font('Helvetica', 'B', 12)
            pdf.cell(0, 10, 'Project Information', ln=True)
            pdf.set_font('Helvetica', '', 10)
            pdf.cell(0, 7, f'Date: {datetime.now().strftime("%Y-%m-%d %H:%M")}', ln=True)
            pdf.cell(0, 7, 'Institution: Air University Multan Campus', ln=True)
            pdf.cell(0, 7, 'Course: Artificial Intelligence', ln=True)
            pdf.cell(0, 7, 'Team: Muhammad Maauz Mansoor (233599), Muhammad Zain (233597), Zahid Zafar (233579)', ln=True)
            pdf.ln(10)
            
            # Dataset info
            pdf.set_font('Helvetica', 'B', 12)
            pdf.cell(0, 10, 'Dataset Information', ln=True)
            pdf.set_font('Helvetica', '', 10)
            pdf.cell(0, 7, 'Source: UCI Heart Disease Dataset (Cleveland)', ln=True)
            if self.df is not None:
                pdf.cell(0, 7, f'Total Samples: {len(self.df)}', ln=True)
                pdf.cell(0, 7, f'Features: {len(self.df.columns)-1}', ln=True)
                healthy = len(self.df[self.df['target'] == 0])
                disease = len(self.df[self.df['target'] == 1])
                pdf.cell(0, 7, f'Healthy: {healthy} ({healthy/len(self.df)*100:.1f}%) | Disease: {disease} ({disease/len(self.df)*100:.1f}%)', ln=True)
            pdf.ln(10)
            
            # Model Results
            pdf.set_font('Helvetica', 'B', 14)
            pdf.cell(0, 10, 'Model Performance Results', ln=True)
            pdf.ln(5)
            
            all_results = self.model_info.get('all_results', {})
            best_model = self.model_info.get('model_name', 'Unknown')
            
            # Table header
            pdf.set_font('Helvetica', 'B', 10)
            pdf.cell(50, 8, 'Model', 1, 0, 'C')
            pdf.cell(25, 8, 'Accuracy', 1, 0, 'C')
            pdf.cell(25, 8, 'Precision', 1, 0, 'C')
            pdf.cell(25, 8, 'Recall', 1, 0, 'C')
            pdf.cell(25, 8, 'F1-Score', 1, 0, 'C')
            pdf.cell(25, 8, 'CV Score', 1, 1, 'C')
            
            # Table data
            pdf.set_font('Helvetica', '', 10)
            for name in ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']:
                if name not in all_results:
                    continue
                res = all_results[name]
                marker = '* ' if name == best_model else ''
                pdf.cell(50, 8, marker + name, 1, 0, 'L')
                pdf.cell(25, 8, f"{res['accuracy']*100:.2f}%", 1, 0, 'C')
                pdf.cell(25, 8, f"{res['precision']*100:.2f}%", 1, 0, 'C')
                pdf.cell(25, 8, f"{res['recall']*100:.2f}%", 1, 0, 'C')
                pdf.cell(25, 8, f"{res['f1_score']*100:.2f}%", 1, 0, 'C')
                pdf.cell(25, 8, f"{res.get('cv_score', 0)*100:.2f}%", 1, 1, 'C')
            
            pdf.ln(5)
            pdf.set_font('Helvetica', 'I', 10)
            pdf.cell(0, 7, f'* Best Model: {best_model}', ln=True)
            
            # Confusion Matrix section
            pdf.ln(10)
            pdf.set_font('Helvetica', 'B', 12)
            pdf.cell(0, 10, 'Confusion Matrix Results', ln=True)
            pdf.set_font('Helvetica', '', 10)
            
            for name in ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']:
                if name not in all_results:
                    continue
                res = all_results[name]
                cm = res.get('confusion_matrix', [[0,0],[0,0]])
                if hasattr(cm, 'tolist'):
                    cm = cm.tolist()
                tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
                pdf.cell(0, 7, f'{name}: TN={tn}, FP={fp}, FN={fn}, TP={tp}', ln=True)
            
            # Feature Importance
            if 'Decision Tree' in self.all_models:
                pdf.ln(10)
                pdf.set_font('Helvetica', 'B', 12)
                pdf.cell(0, 10, 'Top Feature Importance (Decision Tree)', ln=True)
                pdf.set_font('Helvetica', '', 10)
                
                dt_model = self.all_models['Decision Tree']
                feature_names = ['Age', 'Gender', 'Chest Pain', 'Blood Pressure', 'Cholesterol',
                               'Fasting BS', 'Rest ECG', 'Max HR', 'Exercise Angina', 
                               'ST Depression', 'Slope', 'Major Vessels', 'Thalassemia']
                importances = dt_model.feature_importances_
                indices = np.argsort(importances)[::-1]
                
                for i in range(min(5, len(indices))):
                    idx = indices[i]
                    pdf.cell(0, 7, f'{i+1}. {feature_names[idx]}: {importances[idx]*100:.1f}%', ln=True)
            
            # Conclusions
            pdf.ln(10)
            pdf.set_font('Helvetica', 'B', 12)
            pdf.cell(0, 10, 'Conclusions', ln=True)
            pdf.set_font('Helvetica', '', 10)
            
            best_acc = all_results.get(best_model, {}).get('accuracy', 0)
            pdf.multi_cell(0, 7, f'The {best_model} achieved the best performance with {best_acc*100:.2f}% accuracy. '
                          f'This model is recommended for heart disease prediction based on the UCI dataset. '
                          f'The model was validated using 5-fold cross-validation to ensure reliability.')
            
            # Footer
            pdf.ln(20)
            pdf.set_font('Helvetica', 'I', 9)
            pdf.cell(0, 7, 'Generated by Heart Disease Prediction System - Air University Multan Campus', ln=True, align='C')
            
            # Save PDF
            pdf.output(save_path)
            messagebox.showinfo("Success", f"PDF Report saved successfully!\n\n{save_path}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not generate PDF:\n{e}")
    
    def create_confusion_matrix_tab(self):
        """Tab 1: Confusion Matrix Visualization"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  🔲 Confusion Matrix  ")
        
        if not self.data_loaded:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title and description
        header_frame = tk.Frame(tab, bg=self.colors['bg_dark'])
        header_frame.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(header_frame, text="Confusion Matrix Analysis", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w')
        
        tk.Label(header_frame, text="Visual representation of True Positives, False Positives, True Negatives, and False Negatives",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w')
        
        # Create matplotlib figure with 3 subplots
        fig = Figure(figsize=(14, 5), dpi=100, facecolor=self.colors['bg_dark'])
        
        all_results = self.model_info.get('all_results', {})
        model_names = ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']
        
        for i, name in enumerate(model_names):
            if name not in all_results:
                continue
            
            ax = fig.add_subplot(1, 3, i+1)
            cm = np.array(all_results[name]['confusion_matrix'])
            
            # Create heatmap
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Healthy', 'Disease'],
                       yticklabels=['Healthy', 'Disease'],
                       annot_kws={'size': 16, 'weight': 'bold'},
                       cbar=False)
            
            ax.set_title(f'{name}', fontsize=12, color=self.colors['text'], fontweight='bold', pad=10)
            ax.set_xlabel('Predicted', fontsize=10, color=self.colors['text'])
            ax.set_ylabel('Actual', fontsize=10, color=self.colors['text'])
            ax.tick_params(colors=self.colors['text'])
            
            # Calculate metrics from confusion matrix
            tn, fp, fn, tp = cm.ravel()
            accuracy = (tp + tn) / (tp + tn + fp + fn)
            
            # Add accuracy annotation
            ax.text(0.5, -0.15, f'Accuracy: {accuracy*100:.1f}%', 
                   transform=ax.transAxes, ha='center', fontsize=10, 
                   color=self.colors['success'], fontweight='bold')
        
        fig.tight_layout(pad=3.0)
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Explanation box
        explain_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        explain_frame.pack(fill=tk.X, padx=20, pady=10)
        
        explain_text = """
📖 HOW TO READ CONFUSION MATRIX:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• True Positive (TP):  Disease predicted correctly    → Good! Detected the illness
• True Negative (TN):  Healthy predicted correctly    → Good! No false alarm  
• False Positive (FP): Healthy predicted as Disease   → Bad! Unnecessary worry
• False Negative (FN): Disease predicted as Healthy   → Very Bad! Missed illness
        """
        
        tk.Label(explain_frame, text=explain_text, font=("Consolas", 10),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left', padx=20, pady=15).pack(anchor='w')
    
    def create_classification_report_tab(self):
        """Tab 2: Classification Report (Precision, Recall, F1-Score)"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📋 Classification Report  ")
        
        if not self.data_loaded:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="📋 Classification Report - All Models", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Precision, Recall, and F1-Score for each algorithm",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Create frame for reports
        reports_frame = tk.Frame(tab, bg=self.colors['bg_dark'])
        reports_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        all_results = self.model_info.get('all_results', {})
        model_names = ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']
        
        for i, name in enumerate(model_names):
            if name not in all_results:
                continue
            
            res = all_results[name]
            
            # Model card
            card = tk.Frame(reports_frame, bg=self.colors['bg_secondary'])
            card.pack(fill=tk.X, pady=10)
            
            # Header
            header_color = self.colors['primary'] if i == 0 else self.colors['purple'] if i == 1 else self.colors['success']
            
            header_row = tk.Frame(card, bg=header_color)
            header_row.pack(fill=tk.X)
            
            medal = "🥇" if i == 0 else "🥈" if i == 1 else "🥉"
            tk.Label(header_row, text=f"{medal} {name}", font=("Segoe UI", 12, "bold"),
                    bg=header_color, fg='white', pady=8, padx=15).pack(side=tk.LEFT)
            
            tk.Label(header_row, text=f"Accuracy: {res['accuracy']*100:.2f}%", 
                    font=("Segoe UI", 11, "bold"),
                    bg=header_color, fg='white', pady=8, padx=15).pack(side=tk.RIGHT)
            
            # Metrics row
            metrics_frame = tk.Frame(card, bg=self.colors['bg_secondary'])
            metrics_frame.pack(fill=tk.X, padx=15, pady=15)
            
            metrics = [
                ("Precision", res['precision'], "When model says 'Disease', how often is it correct?"),
                ("Recall", res['recall'], "Of all actual disease cases, how many did model catch?"),
                ("F1-Score", res['f1_score'], "Harmonic mean of Precision and Recall"),
            ]
            
            for metric_name, value, description in metrics:
                metric_card = tk.Frame(metrics_frame, bg=self.colors['bg_tertiary'])
                metric_card.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=5)
                
                tk.Label(metric_card, text=metric_name, font=("Segoe UI", 10),
                        bg=self.colors['bg_tertiary'], fg=self.colors['text_muted']).pack(pady=(10, 2))
                
                # Color based on value
                if value >= 0.8:
                    color = self.colors['success']
                elif value >= 0.6:
                    color = self.colors['warning']
                else:
                    color = self.colors['danger']
                
                tk.Label(metric_card, text=f"{value*100:.1f}%", font=("Segoe UI", 20, "bold"),
                        bg=self.colors['bg_tertiary'], fg=color).pack()
                
                tk.Label(metric_card, text=description, font=("Segoe UI", 8),
                        bg=self.colors['bg_tertiary'], fg=self.colors['text_muted'],
                        wraplength=180).pack(pady=(2, 10))
        
        # Formulas explanation
        formula_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        formula_frame.pack(fill=tk.X, padx=20, pady=10)
        
        formulas = """
📐 FORMULAS:
━━━━━━━━━━━━━
• Precision = TP / (TP + FP)  →  How accurate are positive predictions?
• Recall    = TP / (TP + FN)  →  How many positives did we catch?
• F1-Score  = 2 × (Precision × Recall) / (Precision + Recall)  →  Balance between both
        """
        tk.Label(formula_frame, text=formulas, font=("Consolas", 10),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left', padx=15, pady=10).pack(anchor='w')
    
    def create_roc_curve_tab(self):
        """Tab: ROC Curve and AUC Score"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📈 ROC Curve  ")
        
        if not self.data_loaded or self.df is None:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="📈 ROC Curve & AUC Score Analysis", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Receiver Operating Characteristic Curve - Shows model's ability to distinguish between classes",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Prepare data for ROC curve
        feature_columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                          'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        X = self.df[feature_columns]
        y = self.df['target']
        
        # Scale data
        X_scaled = self.scaler.transform(X)
        
        # Create figure
        fig = Figure(figsize=(14, 6), dpi=100, facecolor=self.colors['bg_dark'])
        
        # Left plot - ROC Curves
        ax1 = fig.add_subplot(121)
        ax1.set_facecolor(self.colors['bg_secondary'])
        
        model_names = ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']
        colors_list = [self.colors['primary'], self.colors['purple'], self.colors['success']]
        auc_scores = {}
        
        for name, color in zip(model_names, colors_list):
            if name not in self.all_models:
                continue
            
            model = self.all_models[name]
            
            # Get probabilities
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_scaled)[:, 1]
            else:
                y_proba = model.predict(X_scaled)
            
            # Calculate ROC curve
            fpr, tpr, thresholds = roc_curve(y, y_proba)
            roc_auc = auc(fpr, tpr)
            auc_scores[name] = roc_auc
            
            # Plot
            ax1.plot(fpr, tpr, color=color, lw=2.5, 
                    label=f'{name} (AUC = {roc_auc:.3f})')
        
        # Plot diagonal line (random classifier)
        ax1.plot([0, 1], [0, 1], 'w--', lw=1.5, alpha=0.5, label='Random (AUC = 0.500)')
        
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate (FPR)', fontsize=11, color=self.colors['text'])
        ax1.set_ylabel('True Positive Rate (TPR)', fontsize=11, color=self.colors['text'])
        ax1.set_title('ROC Curve Comparison', fontsize=14, color=self.colors['text'], fontweight='bold')
        ax1.legend(loc='lower right', fontsize=9, facecolor=self.colors['bg_tertiary'], 
                  labelcolor=self.colors['text'], edgecolor=self.colors['border'])
        ax1.tick_params(colors=self.colors['text'])
        ax1.grid(True, alpha=0.2, color=self.colors['text'])
        ax1.spines['bottom'].set_color(self.colors['border'])
        ax1.spines['left'].set_color(self.colors['border'])
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # Right plot - AUC Bar Chart
        ax2 = fig.add_subplot(122)
        ax2.set_facecolor(self.colors['bg_secondary'])
        
        names = list(auc_scores.keys())
        scores = list(auc_scores.values())
        short_names = [n.replace(' ', '\n') for n in names]
        
        bars = ax2.bar(range(len(names)), scores, color=colors_list[:len(names)], 
                      edgecolor='white', linewidth=1)
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontsize=12, 
                    color=self.colors['text'], fontweight='bold')
        
        ax2.set_xticks(range(len(names)))
        ax2.set_xticklabels(short_names, fontsize=10, color=self.colors['text'])
        ax2.set_ylabel('AUC Score', fontsize=11, color=self.colors['text'])
        ax2.set_title('AUC Score Comparison', fontsize=14, color=self.colors['text'], fontweight='bold')
        ax2.set_ylim([0, 1.15])
        ax2.tick_params(colors=self.colors['text'])
        ax2.axhline(y=0.5, color=self.colors['warning'], linestyle='--', lw=1.5, alpha=0.7, label='Random baseline')
        ax2.axhline(y=0.8, color=self.colors['success'], linestyle='--', lw=1.5, alpha=0.7, label='Good threshold')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        fig.tight_layout(pad=2.0)
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Explanation box
        explain_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        explain_frame.pack(fill=tk.X, padx=20, pady=10)
        
        # Find best model
        best_model = max(auc_scores, key=auc_scores.get)
        best_auc = auc_scores[best_model]
        
        explain_text = f"""
📖 UNDERSTANDING ROC CURVE & AUC:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• ROC Curve: Plots True Positive Rate vs False Positive Rate at various thresholds
• AUC (Area Under Curve): Higher = Better (1.0 = Perfect, 0.5 = Random)
• AUC > 0.9: Excellent | 0.8-0.9: Good | 0.7-0.8: Fair | < 0.7: Poor

🏆 BEST MODEL: {best_model} with AUC = {best_auc:.3f}
        """
        
        tk.Label(explain_frame, text=explain_text, font=("Consolas", 10),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left', padx=20, pady=15).pack(anchor='w')
    
    def create_feature_importance_tab(self):
        """Tab 3: Feature Importance from Decision Tree"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📊 Feature Importance  ")
        
        if not self.data_loaded or 'Decision Tree' not in self.all_models:
            tk.Label(tab, text="⚠️ Decision Tree model not available", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="📊 Feature Importance Analysis", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Which features contribute most to the prediction? (From Decision Tree)",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Get feature importance from Decision Tree
        dt_model = self.all_models['Decision Tree']
        feature_names = ['Age', 'Gender', 'Chest Pain', 'Blood Pressure', 'Cholesterol', 
                        'Fasting Blood Sugar', 'Resting ECG', 'Max Heart Rate',
                        'Exercise Angina', 'ST Depression', 'Slope', 'Major Vessels', 'Thalassemia']
        
        importances = dt_model.feature_importances_
        
        # Sort by importance
        indices = np.argsort(importances)[::-1]
        sorted_features = [feature_names[i] for i in indices]
        sorted_importances = importances[indices]
        
        # Create matplotlib figure
        fig = Figure(figsize=(12, 6), dpi=100, facecolor=self.colors['bg_dark'])
        ax = fig.add_subplot(111)
        
        # Color bars based on importance
        colors = []
        for imp in sorted_importances:
            if imp >= 0.15:
                colors.append('#2ea043')  # Green - High importance
            elif imp >= 0.05:
                colors.append('#d29922')  # Yellow - Medium importance
            else:
                colors.append('#8b949e')  # Gray - Low importance
        
        # Horizontal bar chart
        y_pos = np.arange(len(sorted_features))
        bars = ax.barh(y_pos, sorted_importances * 100, color=colors, edgecolor='white', linewidth=0.5)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_features, fontsize=10, color=self.colors['text'])
        ax.set_xlabel('Importance (%)', fontsize=12, color=self.colors['text'])
        ax.set_title('Feature Importance in Heart Disease Prediction', fontsize=14, 
                    color=self.colors['text'], fontweight='bold', pad=15)
        
        ax.set_facecolor(self.colors['bg_secondary'])
        ax.tick_params(colors=self.colors['text'])
        ax.spines['bottom'].set_color(self.colors['border'])
        ax.spines['left'].set_color(self.colors['border'])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add value labels on bars
        for bar, imp in zip(bars, sorted_importances):
            width = bar.get_width()
            ax.text(width + 0.5, bar.get_y() + bar.get_height()/2, 
                   f'{imp*100:.1f}%', va='center', fontsize=9, color=self.colors['text'])
        
        ax.invert_yaxis()
        ax.set_xlim(0, max(sorted_importances * 100) * 1.2)
        
        fig.tight_layout()
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Top 3 features explanation
        explain_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        explain_frame.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(explain_frame, text="🏆 TOP 3 MOST IMPORTANT FEATURES:", font=("Segoe UI", 11, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['success'], pady=10).pack(anchor='w', padx=15)
        
        for i in range(min(3, len(sorted_features))):
            medal = "🥇" if i == 0 else "🥈" if i == 1 else "🥉"
            tk.Label(explain_frame, text=f"  {medal} {sorted_features[i]}: {sorted_importances[i]*100:.1f}%",
                    font=("Segoe UI", 10), bg=self.colors['bg_secondary'], 
                    fg=self.colors['text']).pack(anchor='w', padx=15)
    
    def create_correlation_heatmap_tab(self):
        """Tab: Correlation Heatmap between features"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  🔥 Correlation Heatmap  ")
        
        if self.df is None:
            tk.Label(tab, text="⚠️ Dataset not found", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="🔥 Feature Correlation Heatmap", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Shows relationship between features: +1 = Strong Positive, -1 = Strong Negative, 0 = No Correlation",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Calculate correlation matrix
        corr_matrix = self.df.corr()
        
        # Rename columns for better display
        rename_dict = {
            'age': 'Age', 'sex': 'Gender', 'cp': 'Chest Pain', 'trestbps': 'Blood Pressure',
            'chol': 'Cholesterol', 'fbs': 'Fasting BS', 'restecg': 'Rest ECG',
            'thalach': 'Max HR', 'exang': 'Exercise Ang', 'oldpeak': 'ST Depress',
            'slope': 'Slope', 'ca': 'Vessels', 'thal': 'Thal', 'target': 'Target'
        }
        corr_matrix = corr_matrix.rename(columns=rename_dict, index=rename_dict)
        
        # Create figure
        fig = Figure(figsize=(12, 8), dpi=100, facecolor=self.colors['bg_dark'])
        ax = fig.add_subplot(111)
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)  # Upper triangle mask
        
        cmap = sns.diverging_palette(250, 15, s=75, l=40, n=9, center='dark', as_cmap=True)
        
        hm = sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=0.5, ax=ax,
                   annot_kws={'size': 8, 'color': 'white'},
                   cbar_kws={'shrink': 0.8})
        
        # Fix colorbar text color to white
        cbar = hm.collections[0].colorbar
        cbar.ax.yaxis.set_tick_params(color='white')
        cbar.ax.yaxis.label.set_color('white')
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
        cbar.set_label('Correlation', color='white', fontsize=10)
        
        ax.set_title('Feature Correlation Matrix', fontsize=14, color=self.colors['text'], 
                    fontweight='bold', pad=15)
        ax.tick_params(colors=self.colors['text'], labelsize=9)
        
        # Rotate labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
        plt.setp(ax.get_yticklabels(), rotation=0)
        
        fig.tight_layout()
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Key correlations explanation
        explain_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        explain_frame.pack(fill=tk.X, padx=20, pady=10)
        
        # Find top correlations with target
        target_corr = corr_matrix['Target'].drop('Target').abs().sort_values(ascending=False)
        top3 = target_corr.head(3)
        
        explain_text = f"""
📖 KEY INSIGHTS - Correlation with Heart Disease (Target):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🥇 {top3.index[0]}: {corr_matrix.loc['Target', top3.index[0]]:.3f}
🥈 {top3.index[1]}: {corr_matrix.loc['Target', top3.index[1]]:.3f}  
🥉 {top3.index[2]}: {corr_matrix.loc['Target', top3.index[2]]:.3f}

📌 Positive correlation: As feature increases, disease risk increases
📌 Negative correlation: As feature increases, disease risk decreases
        """
        
        tk.Label(explain_frame, text=explain_text, font=("Consolas", 10),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left', padx=20, pady=10).pack(anchor='w')
    
    def create_decision_tree_tab(self):
        """Tab: Decision Tree Visualization"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  🌳 Decision Tree  ")
        
        if not self.data_loaded or 'Decision Tree' not in self.all_models:
            tk.Label(tab, text="⚠️ Decision Tree model not available", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="🌳 Decision Tree Visualization", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Visual representation of how the Decision Tree makes predictions",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Create a clean Decision Tree with depth 3 that fits perfectly on screen
        from sklearn.tree import DecisionTreeClassifier
        feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        
        # Train tree with max_depth=3 (clean visualization that fits screen)
        X = self.df[feature_names]
        y = self.df['target']
        X_scaled = self.scaler.transform(X)
        display_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
        display_tree.fit(X_scaled, y)
        
        # Create figure that fits the screen perfectly
        fig, ax = plt.subplots(figsize=(18, 10), dpi=100)
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        
        # Plot decision tree with good font size
        plot_tree(display_tree, 
                 feature_names=feature_names,
                 class_names=['Healthy', 'Disease'],
                 filled=True,
                 rounded=True,
                 ax=ax,
                 fontsize=11,
                 proportion=False,
                 impurity=True,
                 precision=2)
        
        ax.set_title('Decision Tree Structure (Depth: 3)', fontsize=18, 
                    fontweight='bold', pad=20, color='#333333')
        
        # Add top margin so title is visible
        fig.subplots_adjust(top=0.92)
        
        # Simple frame - no scrollbars
        main_frame = tk.Frame(tab, bg=self.colors['bg_dark'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 5))
        
        # Embed matplotlib figure
        canvas = FigureCanvasTkAgg(fig, master=main_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Explanation at bottom
        explain_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        explain_frame.pack(fill=tk.X, padx=10, pady=5)
        
        explain_text = "📖 TREE GUIDE: Orange = Disease | Blue = Healthy | GINI = Impurity measure | Samples = Training data count"
        
        tk.Label(explain_frame, text=explain_text, font=("Segoe UI", 10, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left', padx=15, pady=8).pack(anchor='w')
    
    def create_learning_curve_tab(self):
        """Tab: Learning Curve - Shows overfitting/underfitting"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📉 Learning Curve  ")
        
        if not self.data_loaded or self.df is None:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="📉 Learning Curve Analysis", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Shows how model performance changes with training data size - helps detect overfitting/underfitting",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Prepare data
        feature_columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                          'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        X = self.df[feature_columns]
        y = self.df['target']
        X_scaled = self.scaler.transform(X)
        
        # Create figure with 3 subplots
        fig = Figure(figsize=(14, 5), dpi=100, facecolor=self.colors['bg_dark'])
        
        model_names = ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']
        colors_train = [self.colors['primary'], self.colors['purple'], self.colors['success']]
        colors_val = ['#ff6b6b', '#feca57', '#48dbfb']
        
        train_sizes = np.linspace(0.1, 1.0, 10)
        
        for i, name in enumerate(model_names):
            if name not in self.all_models:
                continue
            
            ax = fig.add_subplot(1, 3, i+1)
            ax.set_facecolor(self.colors['bg_secondary'])
            
            model = self.all_models[name]
            
            # Calculate learning curve
            train_sizes_abs, train_scores, val_scores = learning_curve(
                model, X_scaled, y, train_sizes=train_sizes, cv=5, 
                scoring='accuracy', n_jobs=-1, random_state=42
            )
            
            train_mean = train_scores.mean(axis=1)
            train_std = train_scores.std(axis=1)
            val_mean = val_scores.mean(axis=1)
            val_std = val_scores.std(axis=1)
            
            # Plot
            ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, 
                           alpha=0.2, color=colors_train[i])
            ax.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, 
                           alpha=0.2, color=colors_val[i])
            
            ax.plot(train_sizes_abs, train_mean, 'o-', color=colors_train[i], 
                   label='Training Score', linewidth=2, markersize=5)
            ax.plot(train_sizes_abs, val_mean, 's-', color=colors_val[i], 
                   label='Validation Score', linewidth=2, markersize=5)
            
            ax.set_xlabel('Training Samples', fontsize=10, color=self.colors['text'])
            ax.set_ylabel('Accuracy', fontsize=10, color=self.colors['text'])
            ax.set_title(name, fontsize=12, color=self.colors['text'], fontweight='bold')
            ax.legend(loc='lower right', fontsize=8, facecolor=self.colors['bg_tertiary'],
                     labelcolor=self.colors['text'])
            ax.tick_params(colors=self.colors['text'])
            ax.set_ylim(0.5, 1.05)
            ax.grid(True, alpha=0.2)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            # Detect overfitting/underfitting
            gap = train_mean[-1] - val_mean[-1]
            if gap > 0.1:
                status = "⚠️ Possible Overfitting"
                status_color = self.colors['danger']
            elif val_mean[-1] < 0.7:
                status = "⚠️ Underfitting"
                status_color = self.colors['warning']
            else:
                status = "✅ Good Fit"
                status_color = self.colors['success']
            
            ax.text(0.5, 0.02, status, transform=ax.transAxes, fontsize=9,
                   ha='center', color=status_color, fontweight='bold')
        
        fig.tight_layout(pad=2.0)
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Explanation - Compact version
        explain_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        explain_frame.pack(fill=tk.X, padx=20, pady=5)
        
        explain_text = "📖 Training Score: Fits training data | Validation Score: Generalizes to new data | 🔍 Gap → Overfitting | Both Low → Underfitting | Both High → Good Fit ✅"
        
        tk.Label(explain_frame, text=explain_text, font=("Consolas", 10),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left', padx=20, pady=10).pack(anchor='w')
    
    def create_cross_validation_tab(self):
        """Tab 4: Cross-Validation Scores"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  🔄 Cross-Validation  ")
        
        if not self.data_loaded:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="🔄 K-Fold Cross-Validation Results", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="5-Fold Cross-Validation ensures model reliability and prevents overfitting",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        all_results = self.model_info.get('all_results', {})
        
        # Create figure with two parts: bar chart and box plot
        fig = Figure(figsize=(12, 5), dpi=100, facecolor=self.colors['bg_dark'])
        
        # Left: Bar chart with error bars
        ax1 = fig.add_subplot(121)
        
        model_names = []
        cv_means = []
        cv_stds = []
        
        for name in ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']:
            if name in all_results:
                model_names.append(name.replace(' ', '\n'))
                cv_means.append(all_results[name]['cv_score'] * 100)
                cv_stds.append(all_results[name]['cv_std'] * 100)
        
        x_pos = np.arange(len(model_names))
        colors = [self.colors['primary'], self.colors['purple'], self.colors['success']]
        
        bars = ax1.bar(x_pos, cv_means, yerr=cv_stds, color=colors, 
                      edgecolor='white', linewidth=1, capsize=10,
                      error_kw={'elinewidth': 2, 'capthick': 2, 'ecolor': self.colors['warning']})
        
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(model_names, fontsize=9, color=self.colors['text'])
        ax1.set_ylabel('CV Score (%)', fontsize=11, color=self.colors['text'])
        ax1.set_title('Cross-Validation Score Comparison', fontsize=12, 
                     color=self.colors['text'], fontweight='bold')
        ax1.set_ylim(0, 100)
        ax1.set_facecolor(self.colors['bg_secondary'])
        ax1.tick_params(colors=self.colors['text'])
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # Add value labels
        for bar, mean, std in zip(bars, cv_means, cv_stds):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 2,
                    f'{mean:.1f}%\n±{std:.1f}%', ha='center', fontsize=9, 
                    color=self.colors['text'], fontweight='bold')
        
        # Right: Explanation diagram
        ax2 = fig.add_subplot(122)
        ax2.set_facecolor(self.colors['bg_secondary'])
        ax2.set_xlim(0, 10)
        ax2.set_ylim(0, 10)
        ax2.axis('off')
        ax2.set_title('How 5-Fold Cross-Validation Works', fontsize=12,
                     color=self.colors['text'], fontweight='bold')
        
        # Draw 5 fold visualization
        fold_colors = ['#58a6ff', '#8957e5', '#2ea043', '#d29922', '#da3633']
        y_positions = [8, 6.5, 5, 3.5, 2]
        
        for i, (y, color) in enumerate(zip(y_positions, fold_colors)):
            for j in range(5):
                x = 1 + j * 1.6
                width = 1.4
                facecolor = self.colors['warning'] if j == i else color
                alpha = 0.3 if j == i else 0.6
                
                rect = plt.Rectangle((x, y), width, 0.8, facecolor=facecolor, 
                                    edgecolor='white', linewidth=1, alpha=alpha)
                ax2.add_patch(rect)
                
                if j == i:
                    ax2.text(x + width/2, y + 0.4, 'Test', ha='center', va='center',
                            fontsize=7, color='white', fontweight='bold')
            
            ax2.text(9.5, y + 0.4, f'Fold {i+1}', fontsize=9, color=self.colors['text'], va='center')
        
        ax2.text(5, 0.5, 'Each fold: 80% Train, 20% Test → Average = Final Score',
                ha='center', fontsize=9, color=self.colors['text_muted'])
        
        fig.tight_layout(pad=2.0)
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Results table
        table_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        table_frame.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(table_frame, text="📊 Detailed Cross-Validation Results:", font=("Segoe UI", 11, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['primary'], pady=10).pack(anchor='w', padx=15)
        
        # Compact horizontal results
        results_container = tk.Frame(table_frame, bg=self.colors['bg_secondary'])
        results_container.pack(fill=tk.X, padx=15, pady=5)
        
        for name in ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']:
            if name in all_results:
                cv = all_results[name]['cv_score'] * 100
                std = all_results[name]['cv_std'] * 100
                short_name = name.split()[0] if name != 'K-Nearest Neighbors' else 'KNN'
                tk.Label(results_container, text=f"{short_name}: {cv:.1f}% ±{std:.1f}%", 
                        font=("Consolas", 10, "bold"),
                        bg=self.colors['bg_secondary'], fg=self.colors['primary']).pack(side=tk.LEFT, padx=15)
    
    def create_precision_recall_tab(self):
        """Tab: Precision-Recall Curve - Important for imbalanced medical data"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📉 Precision-Recall  ")
        
        if not self.data_loaded or self.df is None:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="📉 Precision-Recall Curve", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Shows the tradeoff between Precision and Recall at different thresholds",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Get data
        feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        X = self.df[feature_cols]
        y = self.df['target']
        X_scaled = self.scaler.transform(X)
        
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import precision_recall_curve, average_precision_score
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 7), dpi=100)
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')
        
        colors = {'Logistic Regression': '#58a6ff', 'Decision Tree': '#f78166', 'K-Nearest Neighbors': '#a371f7'}
        ap_scores = {}
        
        for name, model in self.all_models.items():
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_test)[:, 1]
                precision, recall, _ = precision_recall_curve(y_test, y_prob)
                ap = average_precision_score(y_test, y_prob)
                ap_scores[name] = ap
                ax.plot(recall, precision, color=colors.get(name, '#8b949e'), 
                       linewidth=2.5, label=f'{name} (AP = {ap:.3f})')
        
        ax.set_xlabel('Recall', fontsize=12, color='#c9d1d9')
        ax.set_ylabel('Precision', fontsize=12, color='#c9d1d9')
        ax.set_title('Precision-Recall Curve Comparison', fontsize=14, fontweight='bold', color='white', pad=15)
        ax.legend(loc='lower left', fontsize=10, facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
        ax.grid(True, alpha=0.3, color='#30363d')
        ax.set_xlim([0, 1.02])
        ax.set_ylim([0, 1.02])
        ax.tick_params(colors='#c9d1d9')
        
        for spine in ax.spines.values():
            spine.set_color('#30363d')
        
        fig.tight_layout()
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Explanation
        best_model = max(ap_scores, key=ap_scores.get) if ap_scores else "N/A"
        best_ap = ap_scores.get(best_model, 0)
        
        explain_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        explain_frame.pack(fill=tk.X, padx=20, pady=10)
        
        explain_text = f"""
📖 UNDERSTANDING PRECISION-RECALL CURVE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Precision: Of all positive predictions, how many are correct? (TP / (TP + FP))
• Recall: Of all actual positives, how many did we catch? (TP / (TP + FN))
• Average Precision (AP): Area under PR curve (Higher = Better)
• Better than ROC for imbalanced medical datasets

🏆 BEST MODEL: {best_model} with AP = {best_ap:.3f}
        """
        
        tk.Label(explain_frame, text=explain_text, font=("Consolas", 10),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left', padx=20, pady=10).pack(anchor='w')
    
    def create_model_comparison_tab(self):
        """Tab: Visual comparison of all models"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📊 Model Compare  ")
        
        if not self.data_loaded:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="📊 Model Performance Comparison", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Visual comparison of all 3 algorithms across multiple metrics",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        all_results = self.model_info.get('all_results', {})
        
        # Prepare data
        models = ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        data = {metric: [] for metric in metrics}
        for model in models:
            if model in all_results:
                data['Accuracy'].append(all_results[model]['accuracy'] * 100)
                data['Precision'].append(all_results[model]['precision'] * 100)
                data['Recall'].append(all_results[model]['recall'] * 100)
                data['F1-Score'].append(all_results[model]['f1_score'] * 100)
            else:
                for metric in metrics:
                    data[metric].append(0)
        
        # Create figure with 2 subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=100)
        fig.patch.set_facecolor('#0d1117')
        
        # Subplot 1: Grouped Bar Chart
        ax1.set_facecolor('#161b22')
        x = np.arange(len(models))
        width = 0.2
        colors = ['#58a6ff', '#238636', '#f78166', '#a371f7']
        
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            ax1.bar(x + i*width, data[metric], width, label=metric, color=color, alpha=0.9)
        
        ax1.set_xlabel('Models', fontsize=11, color='#c9d1d9')
        ax1.set_ylabel('Score (%)', fontsize=11, color='#c9d1d9')
        ax1.set_title('All Metrics by Model', fontsize=13, fontweight='bold', color='white', pad=10)
        ax1.set_xticks(x + width * 1.5)
        ax1.set_xticklabels(['Logistic\nRegression', 'Decision\nTree', 'KNN'], fontsize=9, color='#c9d1d9')
        ax1.legend(loc='lower right', fontsize=9, facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
        ax1.set_ylim([0, 105])
        ax1.tick_params(colors='#c9d1d9')
        ax1.grid(True, alpha=0.3, axis='y', color='#30363d')
        for spine in ax1.spines.values():
            spine.set_color('#30363d')
        
        # Add value labels on bars
        for i, metric in enumerate(metrics):
            for j, v in enumerate(data[metric]):
                ax1.text(j + i*width, v + 1, f'{v:.1f}', ha='center', va='bottom', 
                        fontsize=7, color='#c9d1d9')
        
        # Subplot 2: Radar Chart (Spider Chart)
        ax2.remove()
        ax2 = fig.add_subplot(122, projection='polar')
        ax2.set_facecolor('#161b22')
        
        # Radar data
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the loop
        
        model_colors = ['#58a6ff', '#f78166', '#a371f7']
        for idx, model in enumerate(models):
            if model in all_results:
                values = [
                    all_results[model]['accuracy'] * 100,
                    all_results[model]['precision'] * 100,
                    all_results[model]['recall'] * 100,
                    all_results[model]['f1_score'] * 100,
                ]
                values += values[:1]
                ax2.plot(angles, values, 'o-', linewidth=2, label=model.split()[0], color=model_colors[idx])
                ax2.fill(angles, values, alpha=0.15, color=model_colors[idx])
        
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(metrics, fontsize=10, color='#c9d1d9')
        ax2.set_ylim([0, 100])
        ax2.set_title('Radar Comparison', fontsize=13, fontweight='bold', color='white', pad=20)
        ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9, 
                  facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
        ax2.tick_params(colors='#c9d1d9')
        ax2.grid(True, alpha=0.3, color='#30363d')
        
        fig.tight_layout()
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Winner announcement
        winner_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        winner_frame.pack(fill=tk.X, padx=20, pady=10)
        
        # Find best model
        best_model = max(all_results, key=lambda x: all_results[x]['accuracy']) if all_results else "N/A"
        best_acc = all_results.get(best_model, {}).get('accuracy', 0) * 100
        
        tk.Label(winner_frame, text=f"🏆 WINNER: {best_model} with {best_acc:.2f}% Accuracy", 
                font=("Segoe UI", 14, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['success'],
                pady=15).pack()
    
    def create_ensemble_voting_tab(self):
        """Tab: Ensemble Voting - Combined prediction from all 3 models"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  🗳️ Ensemble Voting  ")
        
        if not self.data_loaded or self.df is None:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="🗳️ Ensemble Voting Classifier", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Combined prediction using all 3 models with majority voting",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Get data
        feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        X = self.df[feature_cols]
        y = self.df['target']
        X_scaled = self.scaler.transform(X)
        
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import VotingClassifier
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # Create ensemble
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.neighbors import KNeighborsClassifier
        
        lr = LogisticRegression(random_state=42, max_iter=1000)
        dt = DecisionTreeClassifier(random_state=42, max_depth=5)
        knn = KNeighborsClassifier(n_neighbors=5)
        
        # Hard Voting (Majority)
        ensemble_hard = VotingClassifier(
            estimators=[('lr', lr), ('dt', dt), ('knn', knn)],
            voting='hard'
        )
        ensemble_hard.fit(X_train, y_train)
        y_pred_hard = ensemble_hard.predict(X_test)
        
        # Soft Voting (Average Probability)
        ensemble_soft = VotingClassifier(
            estimators=[('lr', lr), ('dt', dt), ('knn', knn)],
            voting='soft'
        )
        ensemble_soft.fit(X_train, y_train)
        y_pred_soft = ensemble_soft.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'Hard Voting': {
                'accuracy': accuracy_score(y_test, y_pred_hard),
                'precision': precision_score(y_test, y_pred_hard),
                'recall': recall_score(y_test, y_pred_hard),
                'f1': f1_score(y_test, y_pred_hard)
            },
            'Soft Voting': {
                'accuracy': accuracy_score(y_test, y_pred_soft),
                'precision': precision_score(y_test, y_pred_soft),
                'recall': recall_score(y_test, y_pred_soft),
                'f1': f1_score(y_test, y_pred_soft)
            }
        }
        
        # Add individual model metrics
        all_results = self.model_info.get('all_results', {})
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=100)
        fig.patch.set_facecolor('#0d1117')
        
        # Subplot 1: Accuracy Comparison
        ax1.set_facecolor('#161b22')
        models = ['Logistic\nRegression', 'Decision\nTree', 'KNN', 'Ensemble\n(Hard)', 'Ensemble\n(Soft)']
        accuracies = [
            all_results.get('Logistic Regression', {}).get('accuracy', 0) * 100,
            all_results.get('Decision Tree', {}).get('accuracy', 0) * 100,
            all_results.get('K-Nearest Neighbors', {}).get('accuracy', 0) * 100,
            metrics['Hard Voting']['accuracy'] * 100,
            metrics['Soft Voting']['accuracy'] * 100
        ]
        colors = ['#58a6ff', '#f78166', '#a371f7', '#238636', '#2ea043']
        
        bars = ax1.bar(models, accuracies, color=colors, alpha=0.9, edgecolor='white', linewidth=1.5)
        ax1.set_ylabel('Accuracy (%)', fontsize=11, color='#c9d1d9')
        ax1.set_title('Individual vs Ensemble Models', fontsize=13, fontweight='bold', color='white', pad=10)
        ax1.set_ylim([0, 105])
        ax1.tick_params(colors='#c9d1d9')
        ax1.grid(True, alpha=0.3, axis='y', color='#30363d')
        for spine in ax1.spines.values():
            spine.set_color('#30363d')
        
        # Add value labels
        for bar, acc in zip(bars, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    f'{acc:.1f}%', ha='center', va='bottom', fontsize=10, 
                    color='#c9d1d9', fontweight='bold')
        
        # Subplot 2: Ensemble Details
        ax2.set_facecolor('#161b22')
        
        x = np.arange(4)
        width = 0.35
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        hard_values = [metrics['Hard Voting']['accuracy']*100, metrics['Hard Voting']['precision']*100,
                      metrics['Hard Voting']['recall']*100, metrics['Hard Voting']['f1']*100]
        soft_values = [metrics['Soft Voting']['accuracy']*100, metrics['Soft Voting']['precision']*100,
                      metrics['Soft Voting']['recall']*100, metrics['Soft Voting']['f1']*100]
        
        bars1 = ax2.bar(x - width/2, hard_values, width, label='Hard Voting', color='#238636', alpha=0.9)
        bars2 = ax2.bar(x + width/2, soft_values, width, label='Soft Voting', color='#2ea043', alpha=0.9)
        
        ax2.set_ylabel('Score (%)', fontsize=11, color='#c9d1d9')
        ax2.set_title('Ensemble Voting Performance', fontsize=13, fontweight='bold', color='white', pad=10)
        ax2.set_xticks(x)
        ax2.set_xticklabels(metric_names, fontsize=10, color='#c9d1d9')
        ax2.legend(fontsize=10, facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
        ax2.set_ylim([0, 105])
        ax2.tick_params(colors='#c9d1d9')
        ax2.grid(True, alpha=0.3, axis='y', color='#30363d')
        for spine in ax2.spines.values():
            spine.set_color('#30363d')
        
        fig.tight_layout()
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Explanation
        explain_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        explain_frame.pack(fill=tk.X, padx=20, pady=10)
        
        best_ensemble = 'Hard Voting' if metrics['Hard Voting']['accuracy'] >= metrics['Soft Voting']['accuracy'] else 'Soft Voting'
        best_acc = metrics[best_ensemble]['accuracy'] * 100
        
        explain_text = f"""
📖 ENSEMBLE VOTING EXPLAINED:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Hard Voting: Each model votes for a class, majority wins (like an election)
• Soft Voting: Average predicted probabilities from all models, highest avg wins
• Benefit: Combines strengths of all 3 models, reduces individual weaknesses

🏆 BEST ENSEMBLE: {best_ensemble} with {best_acc:.2f}% Accuracy
        """
        
        tk.Label(explain_frame, text=explain_text, font=("Consolas", 10),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left', padx=20, pady=10).pack(anchor='w')
    
    def create_hyperparameters_tab(self):
        """Tab: Hyperparameters Display - Shows all model settings"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  ⚙️ Hyperparameters  ")
        
        if not self.data_loaded:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="⚙️ Model Hyperparameters", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Configuration settings used for each machine learning algorithm",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20, pady=(0, 15))
        
        # Scrollable frame
        container = tk.Frame(tab, bg=self.colors['bg_dark'])
        container.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Model cards
        model_params = {
            'Logistic Regression': {
                'icon': '📈',
                'color': '#58a6ff',
                'description': 'Linear model that uses sigmoid function to predict probability',
                'params': {
                    'solver': 'lbfgs',
                    'max_iter': 1000,
                    'random_state': 42,
                    'penalty': 'l2',
                    'C': 1.0,
                    'multi_class': 'auto'
                },
                'explanation': {
                    'solver': 'Optimization algorithm (lbfgs = Limited-memory BFGS)',
                    'max_iter': 'Maximum iterations for convergence',
                    'penalty': 'Regularization type (l2 = Ridge)',
                    'C': 'Inverse of regularization strength'
                }
            },
            'Decision Tree': {
                'icon': '🌳',
                'color': '#f78166',
                'description': 'Tree-based model that splits data on feature thresholds',
                'params': {
                    'criterion': 'gini',
                    'max_depth': 5,
                    'min_samples_split': 2,
                    'min_samples_leaf': 1,
                    'random_state': 42
                },
                'explanation': {
                    'criterion': 'Split quality measure (gini = Gini impurity)',
                    'max_depth': 'Maximum tree depth (prevents overfitting)',
                    'min_samples_split': 'Minimum samples to split a node',
                    'min_samples_leaf': 'Minimum samples in leaf node'
                }
            },
            'K-Nearest Neighbors': {
                'icon': '🎯',
                'color': '#a371f7',
                'description': 'Instance-based learning using K closest training examples',
                'params': {
                    'n_neighbors': 5,
                    'weights': 'uniform',
                    'algorithm': 'auto',
                    'metric': 'minkowski',
                    'p': 2
                },
                'explanation': {
                    'n_neighbors': 'Number of neighbors to consider (K)',
                    'weights': 'Weight function (uniform = equal weights)',
                    'metric': 'Distance metric (minkowski with p=2 = Euclidean)',
                    'p': 'Power parameter for Minkowski metric'
                }
            }
        }
        
        for model_name, info in model_params.items():
            # Model card frame
            card = tk.Frame(container, bg=self.colors['bg_secondary'], highlightthickness=2,
                           highlightbackground=info['color'])
            card.pack(fill=tk.X, pady=8)
            
            # Header
            header = tk.Frame(card, bg=info['color'])
            header.pack(fill=tk.X)
            
            tk.Label(header, text=f"  {info['icon']} {model_name}  ", font=("Segoe UI", 13, "bold"),
                    bg=info['color'], fg='white', pady=10).pack(side=tk.LEFT, padx=10)
            
            # Get actual model accuracy
            all_results = self.model_info.get('all_results', {})
            if model_name in all_results:
                acc = all_results[model_name]['accuracy'] * 100
                tk.Label(header, text=f"Accuracy: {acc:.1f}%", font=("Segoe UI", 11, "bold"),
                        bg=info['color'], fg='white', pady=10).pack(side=tk.RIGHT, padx=15)
            
            # Description
            tk.Label(card, text=info['description'], font=("Segoe UI", 10, "italic"),
                    bg=self.colors['bg_secondary'], fg=self.colors['text_muted'],
                    pady=8, padx=15).pack(anchor='w')
            
            # Parameters table
            params_frame = tk.Frame(card, bg=self.colors['bg_secondary'])
            params_frame.pack(fill=tk.X, padx=15, pady=10)
            
            # Create two columns
            left_col = tk.Frame(params_frame, bg=self.colors['bg_secondary'])
            left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            
            right_col = tk.Frame(params_frame, bg=self.colors['bg_secondary'])
            right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            
            params = list(info['params'].items())
            for i, (param, value) in enumerate(params):
                col = left_col if i < len(params)/2 else right_col
                
                param_frame = tk.Frame(col, bg=self.colors['bg_tertiary'])
                param_frame.pack(fill=tk.X, pady=2, padx=5)
                
                tk.Label(param_frame, text=f"  {param}:", font=("Consolas", 10, "bold"),
                        bg=self.colors['bg_tertiary'], fg=info['color'], width=18, anchor='w').pack(side=tk.LEFT)
                tk.Label(param_frame, text=str(value), font=("Consolas", 10),
                        bg=self.colors['bg_tertiary'], fg=self.colors['text']).pack(side=tk.LEFT, padx=5)
        
        # Footer explanation
        footer = tk.Frame(tab, bg=self.colors['bg_secondary'])
        footer.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(footer, text="💡 TIP: Hyperparameter tuning can improve model performance. "
                            "These are the default/optimal values used for this project.",
                font=("Segoe UI", 10), bg=self.colors['bg_secondary'], 
                fg=self.colors['text_muted'], pady=10).pack()
    
    def create_error_analysis_tab(self):
        """Tab: Error Analysis - Analyze misclassified samples"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  🔍 Error Analysis  ")
        
        if not self.data_loaded or self.df is None:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="🔍 Error Analysis - Misclassified Patients", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Understanding why the model made wrong predictions (Critical for medical AI)",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Get data and predictions
        feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        X = self.df[feature_cols]
        y = self.df['target']
        X_scaled = self.scaler.transform(X)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # Get best model predictions
        best_model = self.all_models.get('Logistic Regression', list(self.all_models.values())[0])
        y_pred = best_model.predict(X_test)
        
        # Find misclassified indices
        misclassified_mask = y_pred != y_test.values
        misclassified_indices = y_test[misclassified_mask].index.tolist()
        
        # Create main container with two columns
        main_frame = tk.Frame(tab, bg=self.colors['bg_dark'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Left column - Statistics
        left_frame = tk.Frame(main_frame, bg=self.colors['bg_secondary'], width=350)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_frame.pack_propagate(False)
        
        # Error Statistics Card
        tk.Label(left_frame, text="📊 Error Statistics", font=("Segoe UI", 14, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['primary'], pady=15).pack()
        
        total_test = len(y_test)
        total_errors = sum(misclassified_mask)
        correct = total_test - total_errors
        
        # False Positives (Predicted Disease, Actually Healthy)
        fp = sum((y_pred == 1) & (y_test.values == 0))
        # False Negatives (Predicted Healthy, Actually Disease)
        fn = sum((y_pred == 0) & (y_test.values == 1))
        
        stats = [
            ("Total Test Samples", total_test, self.colors['primary']),
            ("Correct Predictions", correct, self.colors['success']),
            ("Wrong Predictions", total_errors, self.colors['danger']),
            ("Accuracy", f"{(correct/total_test)*100:.1f}%", self.colors['success']),
            ("", "", ""),
            ("False Positives (FP)", fp, self.colors['warning']),
            ("False Negatives (FN)", fn, self.colors['danger']),
        ]
        
        for label, value, color in stats:
            if label == "":
                tk.Frame(left_frame, bg=self.colors['bg_secondary'], height=10).pack()
                continue
            stat_frame = tk.Frame(left_frame, bg=self.colors['bg_tertiary'])
            stat_frame.pack(fill=tk.X, padx=15, pady=3)
            tk.Label(stat_frame, text=f"  {label}:", font=("Segoe UI", 10),
                    bg=self.colors['bg_tertiary'], fg=self.colors['text'], anchor='w', width=22).pack(side=tk.LEFT)
            tk.Label(stat_frame, text=str(value), font=("Segoe UI", 11, "bold"),
                    bg=self.colors['bg_tertiary'], fg=color).pack(side=tk.RIGHT, padx=10)
        
        # Error Type Explanation
        explain_frame = tk.Frame(left_frame, bg=self.colors['bg_tertiary'])
        explain_frame.pack(fill=tk.X, padx=15, pady=15)
        
        tk.Label(explain_frame, text="⚠️ Error Types in Medical AI:", font=("Segoe UI", 10, "bold"),
                bg=self.colors['bg_tertiary'], fg=self.colors['warning'], pady=5).pack(anchor='w')
        
        tk.Label(explain_frame, text="• FP: Healthy patient told they have disease\n  (Causes unnecessary anxiety/tests)",
                font=("Segoe UI", 9), bg=self.colors['bg_tertiary'], fg=self.colors['text'],
                justify='left', pady=3).pack(anchor='w', padx=10)
        
        tk.Label(explain_frame, text="• FN: Disease patient told they're healthy\n  (DANGEROUS - missed diagnosis!)",
                font=("Segoe UI", 9), bg=self.colors['bg_tertiary'], fg=self.colors['danger'],
                justify='left', pady=3).pack(anchor='w', padx=10)
        
        # Right column - Visualization
        right_frame = tk.Frame(main_frame, bg=self.colors['bg_dark'])
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=100)
        fig.patch.set_facecolor('#0d1117')
        
        # Plot 1: Error Distribution Pie Chart
        ax1 = axes[0]
        ax1.set_facecolor('#161b22')
        sizes = [correct, fp, fn]
        labels_pie = [f'Correct\n({correct})', f'False Positive\n({fp})', f'False Negative\n({fn})']
        colors_pie = ['#238636', '#d29922', '#da3633']
        explode = (0, 0.05, 0.1)
        
        wedges, texts, autotexts = ax1.pie(sizes, labels=labels_pie, colors=colors_pie,
                                           autopct='%1.1f%%', startangle=90, explode=explode,
                                           textprops={'color': '#c9d1d9', 'fontsize': 9})
        ax1.set_title('Prediction Distribution', fontsize=12, fontweight='bold', color='white', pad=10)
        
        # Plot 2: Feature comparison for misclassified vs correctly classified
        ax2 = axes[1]
        ax2.set_facecolor('#161b22')
        
        # Compare average feature values
        if len(misclassified_indices) > 0:
            correct_indices = y_test[~misclassified_mask].index.tolist()
            
            # Key features to compare
            key_features = ['age', 'thalach', 'oldpeak', 'ca']
            
            misclassified_df = self.df.loc[self.df.index.isin(misclassified_indices)]
            correct_df = self.df.loc[self.df.index.isin(correct_indices)]
            
            x = np.arange(len(key_features))
            width = 0.35
            
            misc_means = [misclassified_df[f].mean() for f in key_features]
            corr_means = [correct_df[f].mean() for f in key_features]
            
            # Normalize for visualization
            misc_norm = [m/max(misc_means)*100 for m in misc_means]
            corr_norm = [c/max(corr_means)*100 for c in corr_means]
            
            ax2.bar(x - width/2, corr_norm, width, label='Correct', color='#238636', alpha=0.8)
            ax2.bar(x + width/2, misc_norm, width, label='Misclassified', color='#da3633', alpha=0.8)
            
            ax2.set_xticks(x)
            ax2.set_xticklabels(key_features, color='#c9d1d9')
            ax2.set_ylabel('Normalized Value', color='#c9d1d9')
            ax2.set_title('Feature Comparison', fontsize=12, fontweight='bold', color='white', pad=10)
            ax2.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
            ax2.tick_params(colors='#c9d1d9')
            ax2.grid(True, alpha=0.3, axis='y', color='#30363d')
            for spine in ax2.spines.values():
                spine.set_color('#30363d')
        
        fig.tight_layout()
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=right_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Bottom insight
        insight_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        insight_frame.pack(fill=tk.X, padx=20, pady=10)
        
        insight_text = f"💡 INSIGHT: Model misclassified {total_errors} out of {total_test} patients ({(total_errors/total_test)*100:.1f}%). "
        if fn > fp:
            insight_text += f"More False Negatives ({fn}) indicate the model may be too conservative - missing some disease cases."
        else:
            insight_text += f"More False Positives ({fp}) indicate the model may be too aggressive - flagging healthy patients."
        
        tk.Label(insight_frame, text=insight_text, font=("Segoe UI", 10),
                bg=self.colors['bg_secondary'], fg=self.colors['text'], 
                wraplength=1100, pady=10).pack()
    
    def create_threshold_tuning_tab(self):
        """Tab: Threshold Tuning - Interactive threshold adjustment"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  🎚️ Threshold  ")
        
        if not self.data_loaded or self.df is None:
            tk.Label(tab, text="⚠️ No data loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="🎚️ Decision Threshold Tuning", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Adjust the classification threshold to balance Precision vs Recall",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Get data
        feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        X = self.df[feature_cols]
        y = self.df['target']
        X_scaled = self.scaler.transform(X)
        
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # Get model with predict_proba
        model = self.all_models.get('Logistic Regression', list(self.all_models.values())[0])
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Store for slider callback
        self.threshold_data = {
            'y_test': y_test,
            'y_proba': y_proba,
            'X_test': X_test
        }
        
        # Control frame
        control_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        control_frame.pack(fill=tk.X, padx=20, pady=15)
        
        # Threshold slider
        slider_frame = tk.Frame(control_frame, bg=self.colors['bg_secondary'])
        slider_frame.pack(pady=15)
        
        tk.Label(slider_frame, text="Decision Threshold:", font=("Segoe UI", 12, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['text']).pack(side=tk.LEFT, padx=10)
        
        self.threshold_var = tk.DoubleVar(value=0.5)
        self.threshold_label = tk.Label(slider_frame, text="0.50", font=("Consolas", 16, "bold"),
                                        bg=self.colors['bg_secondary'], fg=self.colors['primary'], width=5)
        self.threshold_label.pack(side=tk.LEFT, padx=10)
        
        # Create slider
        self.threshold_slider = tk.Scale(control_frame, from_=0.1, to=0.9, resolution=0.05,
                                        orient=tk.HORIZONTAL, length=600, 
                                        variable=self.threshold_var,
                                        bg=self.colors['bg_secondary'], fg=self.colors['text'],
                                        troughcolor=self.colors['bg_tertiary'],
                                        highlightthickness=0, font=("Segoe UI", 9),
                                        command=self.update_threshold_metrics)
        self.threshold_slider.pack(pady=10)
        
        # Threshold explanation
        tk.Label(control_frame, text="← Lower: More Disease predictions (Higher Recall) | Higher: Fewer Disease predictions (Higher Precision) →",
                font=("Segoe UI", 9), bg=self.colors['bg_secondary'], fg=self.colors['text_muted']).pack()
        
        # Metrics display frame
        self.metrics_frame = tk.Frame(tab, bg=self.colors['bg_dark'])
        self.metrics_frame.pack(fill=tk.X, padx=20, pady=10)
        
        # Create metric cards
        self.metric_cards = {}
        metrics_container = tk.Frame(self.metrics_frame, bg=self.colors['bg_dark'])
        metrics_container.pack(expand=True)
        
        metric_info = [
            ('Accuracy', '80.3%', self.colors['primary'], '📊'),
            ('Precision', '76.9%', self.colors['success'], '🎯'),
            ('Recall', '90.9%', self.colors['warning'], '📡'),
            ('F1-Score', '83.3%', self.colors['purple'], '⚖️'),
        ]
        
        for name, default, color, icon in metric_info:
            card = tk.Frame(metrics_container, bg=self.colors['bg_secondary'], width=150, height=100)
            card.pack(side=tk.LEFT, padx=10, pady=10)
            card.pack_propagate(False)
            
            tk.Label(card, text=icon, font=("Segoe UI Emoji", 20),
                    bg=self.colors['bg_secondary'], fg=color).pack(pady=(10, 0))
            tk.Label(card, text=name, font=("Segoe UI", 10),
                    bg=self.colors['bg_secondary'], fg=self.colors['text_muted']).pack()
            value_label = tk.Label(card, text=default, font=("Segoe UI", 18, "bold"),
                                  bg=self.colors['bg_secondary'], fg=color)
            value_label.pack()
            self.metric_cards[name] = value_label
        
        # Visualization frame
        viz_frame = tk.Frame(tab, bg=self.colors['bg_dark'])
        viz_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Create initial visualization
        self.threshold_fig, self.threshold_axes = plt.subplots(1, 2, figsize=(12, 4), dpi=100)
        self.threshold_fig.patch.set_facecolor('#0d1117')
        
        self.threshold_canvas = FigureCanvasTkAgg(self.threshold_fig, master=viz_frame)
        self.threshold_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initial update
        self.update_threshold_metrics(0.5)
        
        # Explanation
        explain_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        explain_frame.pack(fill=tk.X, padx=20, pady=10)
        
        explain_text = """💡 THRESHOLD EXPLAINED: Default is 0.5 (if probability > 0.5, predict Disease)
   • Lower threshold (0.3): Catches more disease cases (higher recall) but more false alarms
   • Higher threshold (0.7): Fewer false alarms (higher precision) but may miss some disease cases
   • For medical diagnosis, lower threshold is often preferred to avoid missing patients"""
        
        tk.Label(explain_frame, text=explain_text, font=("Consolas", 9),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left', pady=10).pack(anchor='w', padx=15)
    
    def update_threshold_metrics(self, value):
        """Update metrics based on threshold slider"""
        threshold = float(value)
        self.threshold_label.config(text=f"{threshold:.2f}")
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        
        y_test = self.threshold_data['y_test']
        y_proba = self.threshold_data['y_proba']
        
        # Apply threshold
        y_pred = (y_proba >= threshold).astype(int)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred) * 100
        prec = precision_score(y_test, y_pred, zero_division=0) * 100
        rec = recall_score(y_test, y_pred, zero_division=0) * 100
        f1 = f1_score(y_test, y_pred, zero_division=0) * 100
        
        # Update metric cards
        self.metric_cards['Accuracy'].config(text=f"{acc:.1f}%")
        self.metric_cards['Precision'].config(text=f"{prec:.1f}%")
        self.metric_cards['Recall'].config(text=f"{rec:.1f}%")
        self.metric_cards['F1-Score'].config(text=f"{f1:.1f}%")
        
        # Update visualizations
        for ax in self.threshold_axes:
            ax.clear()
        
        # Plot 1: Confusion Matrix
        ax1 = self.threshold_axes[0]
        ax1.set_facecolor('#161b22')
        cm = confusion_matrix(y_test, y_pred)
        
        im = ax1.imshow(cm, cmap='Blues', alpha=0.8)
        ax1.set_xticks([0, 1])
        ax1.set_yticks([0, 1])
        ax1.set_xticklabels(['Healthy', 'Disease'], color='#c9d1d9')
        ax1.set_yticklabels(['Healthy', 'Disease'], color='#c9d1d9')
        ax1.set_xlabel('Predicted', color='#c9d1d9')
        ax1.set_ylabel('Actual', color='#c9d1d9')
        ax1.set_title(f'Confusion Matrix (Threshold={threshold:.2f})', fontsize=11, fontweight='bold', color='white')
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                color = 'white' if cm[i, j] > cm.max()/2 else '#c9d1d9'
                ax1.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=16, 
                        fontweight='bold', color=color)
        
        # Plot 2: Metrics Bar Chart
        ax2 = self.threshold_axes[1]
        ax2.set_facecolor('#161b22')
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        values = [acc, prec, rec, f1]
        colors = ['#58a6ff', '#238636', '#d29922', '#8957e5']
        
        bars = ax2.bar(metrics, values, color=colors, alpha=0.9, edgecolor='white', linewidth=1)
        ax2.set_ylabel('Score (%)', color='#c9d1d9')
        ax2.set_title(f'Metrics at Threshold={threshold:.2f}', fontsize=11, fontweight='bold', color='white')
        ax2.set_ylim([0, 105])
        ax2.tick_params(colors='#c9d1d9')
        ax2.grid(True, alpha=0.3, axis='y', color='#30363d')
        for spine in ax2.spines.values():
            spine.set_color('#30363d')
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9, 
                    color='#c9d1d9', fontweight='bold')
        
        self.threshold_fig.tight_layout()
        self.threshold_canvas.draw()
    
    def create_data_statistics_tab(self):
        """Tab: Data Statistics - Complete dataset overview"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📋 Data Stats  ")
        
        if self.df is None:
            tk.Label(tab, text="⚠️ Dataset not found (heart.csv)", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="📋 Dataset Statistics & Overview", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Complete statistical analysis of the UCI Heart Disease Dataset",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Main container
        main_frame = tk.Frame(tab, bg=self.colors['bg_dark'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Left panel - Basic Stats
        left_frame = tk.Frame(main_frame, bg=self.colors['bg_secondary'], width=380)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_frame.pack_propagate(False)
        
        # Dataset Info Card
        tk.Label(left_frame, text="📊 Dataset Information", font=("Segoe UI", 13, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['primary'], pady=12).pack()
        
        info_items = [
            ("Dataset Name", "UCI Heart Disease (Cleveland)"),
            ("Total Samples", str(len(self.df))),
            ("Total Features", str(len(self.df.columns) - 1)),
            ("Target Column", "target (0=Healthy, 1=Disease)"),
            ("Missing Values", str(self.df.isnull().sum().sum())),
            ("Duplicates", str(self.df.duplicated().sum())),
        ]
        
        for label, value in info_items:
            item_frame = tk.Frame(left_frame, bg=self.colors['bg_tertiary'])
            item_frame.pack(fill=tk.X, padx=10, pady=2)
            tk.Label(item_frame, text=f"  {label}:", font=("Segoe UI", 10),
                    bg=self.colors['bg_tertiary'], fg=self.colors['text'], anchor='w', width=18).pack(side=tk.LEFT)
            tk.Label(item_frame, text=value, font=("Segoe UI", 10, "bold"),
                    bg=self.colors['bg_tertiary'], fg=self.colors['primary']).pack(side=tk.RIGHT, padx=10)
        
        # Class Distribution
        tk.Label(left_frame, text="\n📈 Class Distribution", font=("Segoe UI", 13, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['primary']).pack()
        
        healthy = len(self.df[self.df['target'] == 0])
        disease = len(self.df[self.df['target'] == 1])
        
        class_frame = tk.Frame(left_frame, bg=self.colors['bg_secondary'])
        class_frame.pack(pady=10)
        
        # Healthy bar
        tk.Label(class_frame, text=f"Healthy (0): {healthy} ({healthy/len(self.df)*100:.1f}%)", 
                font=("Segoe UI", 10), bg=self.colors['bg_secondary'], fg=self.colors['success']).pack(anchor='w', padx=20)
        healthy_bar = tk.Frame(class_frame, bg=self.colors['success'], height=20, width=int(300*healthy/len(self.df)))
        healthy_bar.pack(anchor='w', padx=20, pady=2)
        
        # Disease bar
        tk.Label(class_frame, text=f"Disease (1): {disease} ({disease/len(self.df)*100:.1f}%)", 
                font=("Segoe UI", 10), bg=self.colors['bg_secondary'], fg=self.colors['danger']).pack(anchor='w', padx=20)
        disease_bar = tk.Frame(class_frame, bg=self.colors['danger'], height=20, width=int(300*disease/len(self.df)))
        disease_bar.pack(anchor='w', padx=20, pady=2)
        
        # Balance check
        ratio = max(healthy, disease) / min(healthy, disease)
        balance_text = "✅ Balanced" if ratio < 1.5 else "⚠️ Slightly Imbalanced"
        balance_color = self.colors['success'] if ratio < 1.5 else self.colors['warning']
        tk.Label(class_frame, text=f"Balance Ratio: {ratio:.2f} - {balance_text}", 
                font=("Segoe UI", 10), bg=self.colors['bg_secondary'], fg=balance_color).pack(pady=10)
        
        # Feature Types
        tk.Label(left_frame, text="\n🔧 Feature Types", font=("Segoe UI", 13, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['primary']).pack()
        
        categorical = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
        continuous = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        
        tk.Label(left_frame, text=f"Categorical: {len(categorical)} features", 
                font=("Segoe UI", 10), bg=self.colors['bg_secondary'], fg=self.colors['text']).pack()
        tk.Label(left_frame, text=f"Continuous: {len(continuous)} features", 
                font=("Segoe UI", 10), bg=self.colors['bg_secondary'], fg=self.colors['text']).pack()
        
        # Right panel - Visualizations
        right_frame = tk.Frame(main_frame, bg=self.colors['bg_dark'])
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create figure with statistical plots
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=100)
        fig.patch.set_facecolor('#0d1117')
        
        # Plot 1: Feature Statistics (Box plots for key features)
        ax1 = axes[0, 0]
        ax1.set_facecolor('#161b22')
        key_features = ['age', 'trestbps', 'chol', 'thalach']
        data_to_plot = [self.df[f] for f in key_features]
        bp = ax1.boxplot(data_to_plot, patch_artist=True, labels=key_features)
        colors_box = ['#58a6ff', '#238636', '#f78166', '#a371f7']
        for patch, color in zip(bp['boxes'], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax1.set_title('Key Feature Distributions', fontsize=11, fontweight='bold', color='white')
        ax1.tick_params(colors='#c9d1d9')
        ax1.set_facecolor('#161b22')
        for spine in ax1.spines.values():
            spine.set_color('#30363d')
        
        # Plot 2: Age distribution by target
        ax2 = axes[0, 1]
        ax2.set_facecolor('#161b22')
        ax2.hist(self.df[self.df['target']==0]['age'], bins=15, alpha=0.7, label='Healthy', color='#238636')
        ax2.hist(self.df[self.df['target']==1]['age'], bins=15, alpha=0.7, label='Disease', color='#da3633')
        ax2.set_xlabel('Age', color='#c9d1d9')
        ax2.set_ylabel('Count', color='#c9d1d9')
        ax2.set_title('Age Distribution by Target', fontsize=11, fontweight='bold', color='white')
        ax2.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
        ax2.tick_params(colors='#c9d1d9')
        for spine in ax2.spines.values():
            spine.set_color('#30363d')
        
        # Plot 3: Gender distribution
        ax3 = axes[1, 0]
        ax3.set_facecolor('#161b22')
        gender_disease = self.df.groupby(['sex', 'target']).size().unstack(fill_value=0)
        x = np.arange(2)
        width = 0.35
        ax3.bar(x - width/2, gender_disease[0], width, label='Healthy', color='#238636', alpha=0.8)
        ax3.bar(x + width/2, gender_disease[1], width, label='Disease', color='#da3633', alpha=0.8)
        ax3.set_xticks(x)
        ax3.set_xticklabels(['Female', 'Male'], color='#c9d1d9')
        ax3.set_ylabel('Count', color='#c9d1d9')
        ax3.set_title('Gender vs Heart Disease', fontsize=11, fontweight='bold', color='white')
        ax3.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d', labelcolor='#c9d1d9')
        ax3.tick_params(colors='#c9d1d9')
        for spine in ax3.spines.values():
            spine.set_color('#30363d')
        
        # Plot 4: Chest Pain Type distribution
        ax4 = axes[1, 1]
        ax4.set_facecolor('#161b22')
        cp_counts = self.df['cp'].value_counts().sort_index()
        colors_cp = ['#58a6ff', '#238636', '#f78166', '#a371f7']
        bars = ax4.bar(cp_counts.index, cp_counts.values, color=colors_cp[:len(cp_counts)], alpha=0.8)
        ax4.set_xlabel('Chest Pain Type (0-3)', color='#c9d1d9')
        ax4.set_ylabel('Count', color='#c9d1d9')
        ax4.set_title('Chest Pain Type Distribution', fontsize=11, fontweight='bold', color='white')
        ax4.tick_params(colors='#c9d1d9')
        for spine in ax4.spines.values():
            spine.set_color('#30363d')
        
        fig.tight_layout()
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=right_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def create_data_visualization_tab(self):
        """Tab 5: Dataset Visualization"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📈 Data Visualization  ")
        
        if self.df is None:
            tk.Label(tab, text="⚠️ Dataset not found (heart.csv)", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        try:
            # Title
            tk.Label(tab, text="📈 UCI Heart Disease Dataset Visualization", font=("Segoe UI", 16, "bold"),
                    bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(15, 5))
            
            tk.Label(tab, text=f"Dataset: {len(self.df)} samples, {len(self.df.columns)} features | Source: UCI/Kaggle",
                    font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
            
            # Create figure with 4 subplots
            fig = Figure(figsize=(14, 8), dpi=100, facecolor=self.colors['bg_dark'])
            
            # 1. Target Distribution (Pie Chart)
            ax1 = fig.add_subplot(221)
            target_counts = self.df['target'].value_counts()
            colors_pie = [self.colors['success'], self.colors['danger']]
            labels = ['Healthy (0)', 'Disease (1)']
            explode = (0.02, 0.02)
            
            wedges, texts, autotexts = ax1.pie(target_counts, labels=labels, colors=colors_pie,
                                               autopct='%1.1f%%', startangle=90, explode=explode,
                                               textprops={'color': self.colors['text'], 'fontsize': 9})
            ax1.set_title('Target Distribution', fontsize=11, color=self.colors['text'], fontweight='bold')
            
            # 2. Age Distribution by Target
            ax2 = fig.add_subplot(222)
            healthy = self.df[self.df['target'] == 0]['age']
            disease = self.df[self.df['target'] == 1]['age']
            
            ax2.hist([healthy, disease], bins=15, color=[self.colors['success'], self.colors['danger']],
                    label=['Healthy', 'Disease'], alpha=0.7, edgecolor='white')
            ax2.set_xlabel('Age', fontsize=10, color=self.colors['text'])
            ax2.set_ylabel('Count', fontsize=10, color=self.colors['text'])
            ax2.set_title('Age Distribution by Target', fontsize=11, color=self.colors['text'], fontweight='bold')
            ax2.legend(fontsize=8)
            ax2.set_facecolor(self.colors['bg_secondary'])
            ax2.tick_params(colors=self.colors['text'])
            
            # 3. Gender vs Target
            ax3 = fig.add_subplot(223)
            gender_target = pd.crosstab(self.df['sex'], self.df['target'])
            gender_target.plot(kind='bar', ax=ax3, color=[self.colors['success'], self.colors['danger']],
                              edgecolor='white', width=0.7)
            ax3.set_xticklabels(['Female', 'Male'], rotation=0, fontsize=10, color=self.colors['text'])
            ax3.set_xlabel('Gender', fontsize=10, color=self.colors['text'])
            ax3.set_ylabel('Count', fontsize=10, color=self.colors['text'])
            ax3.set_title('Heart Disease by Gender', fontsize=11, color=self.colors['text'], fontweight='bold')
            ax3.legend(['Healthy', 'Disease'], fontsize=8)
            ax3.set_facecolor(self.colors['bg_secondary'])
            ax3.tick_params(colors=self.colors['text'])
            
            # 4. Chest Pain Type Distribution
            ax4 = fig.add_subplot(224)
            cp_target = pd.crosstab(self.df['cp'], self.df['target'])
            cp_target.plot(kind='bar', ax=ax4, color=[self.colors['success'], self.colors['danger']],
                          edgecolor='white', width=0.7)
            # Dynamic labels based on actual cp values
            cp_labels = ['Type 0', 'Type 1', 'Type 2', 'Type 3', 'Type 4'][:len(cp_target)]
            ax4.set_xticklabels(cp_labels, rotation=0, fontsize=8, color=self.colors['text'])
            ax4.set_xlabel('Chest Pain Type', fontsize=10, color=self.colors['text'])
            ax4.set_ylabel('Count', fontsize=10, color=self.colors['text'])
            ax4.set_title('Heart Disease by Chest Pain Type', fontsize=11, color=self.colors['text'], fontweight='bold')
            ax4.legend(['Healthy', 'Disease'], fontsize=8)
            ax4.set_facecolor(self.colors['bg_secondary'])
            ax4.tick_params(colors=self.colors['text'])
            
            fig.tight_layout(pad=2.5)
            
            # Embed in Tkinter
            canvas = FigureCanvasTkAgg(fig, master=tab)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
            
            # Dataset statistics
            stats_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
            stats_frame.pack(fill=tk.X, padx=20, pady=5)
            
            stats = f"📊 Quick Stats: Total={len(self.df)} | Healthy={len(self.df[self.df['target']==0])} | Disease={len(self.df[self.df['target']==1])} | Avg Age={self.df['age'].mean():.1f} | Male={len(self.df[self.df['sex']==1])} | Female={len(self.df[self.df['sex']==0])}"
            
            tk.Label(stats_frame, text=stats, font=("Segoe UI", 9),
                    bg=self.colors['bg_secondary'], fg=self.colors['text'], pady=8).pack()
        
        except Exception as e:
            tk.Label(tab, text=f"⚠️ Error creating visualization: {str(e)}", font=("Segoe UI", 12),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
    
    def create_batch_prediction_tab(self):
        """Tab: Batch Prediction - Upload CSV for multiple predictions"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📁 Batch Prediction  ")
        
        if not self.data_loaded:
            tk.Label(tab, text="⚠️ No model loaded", font=("Segoe UI", 16),
                    bg=self.colors['bg_dark'], fg=self.colors['warning']).pack(expand=True)
            return
        
        # Title
        tk.Label(tab, text="📁 Batch Prediction - Multiple Patients", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Upload a CSV file with patient data to get predictions for multiple patients at once",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Instructions card
        instructions_card = tk.Frame(tab, bg=self.colors['bg_secondary'])
        instructions_card.pack(fill=tk.X, padx=20, pady=15)
        
        tk.Label(instructions_card, text="📋 CSV FILE REQUIREMENTS:", font=("Segoe UI", 11, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['warning']).pack(anchor='w', padx=15, pady=(15, 5))
        
        requirements = """
Your CSV file must have these columns (in any order):
• age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal

Example row: 55, 1, 2, 140, 250, 0, 1, 160, 0, 1.5, 1, 0, 2
        """
        tk.Label(instructions_card, text=requirements, font=("Consolas", 9),
                bg=self.colors['bg_secondary'], fg=self.colors['text'],
                justify='left').pack(anchor='w', padx=15, pady=(0, 15))
        
        # Buttons row
        btn_frame = tk.Frame(tab, bg=self.colors['bg_dark'])
        btn_frame.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Button(btn_frame, text="📂 Upload CSV File", font=("Segoe UI", 11, "bold"),
                 bg=self.colors['primary'], fg='white', relief=tk.FLAT, cursor='hand2',
                 padx=20, pady=8, command=self.upload_batch_csv).pack(side=tk.LEFT, padx=(0, 10))
        
        tk.Button(btn_frame, text="📥 Download Sample CSV", font=("Segoe UI", 10),
                 bg=self.colors['bg_tertiary'], fg=self.colors['text'], relief=tk.FLAT,
                 cursor='hand2', padx=15, pady=8, command=self.download_sample_csv).pack(side=tk.LEFT, padx=(0, 10))
        
        tk.Button(btn_frame, text="💾 Export Results", font=("Segoe UI", 10),
                 bg=self.colors['success'], fg='white', relief=tk.FLAT,
                 cursor='hand2', padx=15, pady=8, command=self.export_batch_results).pack(side=tk.LEFT)
        
        # Status label
        self.batch_status = tk.Label(btn_frame, text="", font=("Segoe UI", 10),
                                    bg=self.colors['bg_dark'], fg=self.colors['text_muted'])
        self.batch_status.pack(side=tk.RIGHT)
        
        # Results table
        table_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        table_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Create Treeview for results
        columns = ('row', 'age', 'sex', 'prediction', 'confidence', 'risk')
        self.batch_tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=15)
        
        # Configure columns
        self.batch_tree.heading('row', text='#')
        self.batch_tree.heading('age', text='Age')
        self.batch_tree.heading('sex', text='Gender')
        self.batch_tree.heading('prediction', text='Prediction')
        self.batch_tree.heading('confidence', text='Confidence')
        self.batch_tree.heading('risk', text='Risk Level')
        
        self.batch_tree.column('row', width=50)
        self.batch_tree.column('age', width=80)
        self.batch_tree.column('sex', width=100)
        self.batch_tree.column('prediction', width=150)
        self.batch_tree.column('confidence', width=120)
        self.batch_tree.column('risk', width=120)
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.batch_tree.yview)
        self.batch_tree.configure(yscrollcommand=scrollbar.set)
        
        self.batch_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Summary frame
        self.batch_summary_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        self.batch_summary_frame.pack(fill=tk.X, padx=20, pady=10)
        
        self.batch_summary_label = tk.Label(self.batch_summary_frame, 
                                           text="Upload a CSV file to see batch predictions",
                                           font=("Segoe UI", 10), bg=self.colors['bg_secondary'],
                                           fg=self.colors['text_muted'])
        self.batch_summary_label.pack(pady=10)
        
        # Store results for export
        self.batch_results_df = None
    
    def upload_batch_csv(self):
        """Upload and process CSV file for batch prediction"""
        file_path = filedialog.askopenfilename(
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            title="Select CSV file with patient data"
        )
        
        if not file_path:
            return
        
        try:
            # Load CSV
            df = pd.read_csv(file_path)
            
            # Required columns
            required_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
            
            # Check columns
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                messagebox.showerror("Error", f"Missing columns: {', '.join(missing_cols)}")
                return
            
            # Clear previous results
            for item in self.batch_tree.get_children():
                self.batch_tree.delete(item)
            
            # Get best model
            best_model_name = self.model_info.get('model_name', 'Logistic Regression')
            model = self.all_models.get(best_model_name)
            
            if model is None:
                messagebox.showerror("Error", "Model not found!")
                return
            
            # Process each row
            results = []
            disease_count = 0
            healthy_count = 0
            
            for idx, row in df.iterrows():
                try:
                    # Prepare features
                    features = row[required_cols].values.reshape(1, -1)
                    features_scaled = self.scaler.transform(features)
                    
                    # Predict
                    prediction = model.predict(features_scaled)[0]
                    
                    # Get confidence
                    if hasattr(model, 'predict_proba'):
                        probs = model.predict_proba(features_scaled)[0]
                        confidence = max(probs) * 100
                    else:
                        confidence = 0
                    
                    # Determine risk level
                    if prediction == 1:
                        disease_count += 1
                        pred_text = "⚠️ Disease"
                        risk_display = "🔴 High Risk" if confidence >= 80 else ("🟠 Medium Risk" if confidence >= 60 else "🟡 Low-Medium Risk")
                        risk_export = "High Risk" if confidence >= 80 else ("Medium Risk" if confidence >= 60 else "Low-Medium Risk")
                    else:
                        healthy_count += 1
                        pred_text = "✅ Healthy"
                        risk_display = "🟢 Low Risk"
                        risk_export = "Low Risk"
                    
                    # Gender
                    gender = "Male" if row['sex'] == 1 else "Female"
                    
                    # Add to treeview (with emojis for display)
                    self.batch_tree.insert('', 'end', values=(
                        idx + 1,
                        int(row['age']),
                        gender,
                        pred_text,
                        f"{confidence:.1f}%",
                        risk_display
                    ))
                    
                    # Store result (plain text for CSV export)
                    results.append({
                        'row': idx + 1,
                        'age': int(row['age']),
                        'sex': 'Male' if row['sex'] == 1 else 'Female',
                        'prediction': 'Disease' if prediction == 1 else 'Healthy',
                        'confidence': f"{confidence:.1f}%",
                        'risk_level': risk_export
                    })
                    
                except Exception as e:
                    self.batch_tree.insert('', 'end', values=(
                        idx + 1, '?', '?', f'Error: {str(e)[:20]}', '-', '-'
                    ))
            
            # Store results for export
            self.batch_results_df = pd.DataFrame(results)
            
            # Update summary
            total = len(df)
            self.batch_summary_label.config(
                text=f"📊 Results: {total} patients analyzed | "
                     f"✅ Healthy: {healthy_count} ({healthy_count/total*100:.1f}%) | "
                     f"⚠️ Disease: {disease_count} ({disease_count/total*100:.1f}%)",
                fg=self.colors['text']
            )
            
            self.batch_status.config(text=f"✅ Loaded {total} patients", fg=self.colors['success'])
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not process file:\n{e}")
            self.batch_status.config(text="❌ Error loading file", fg=self.colors['danger'])
    
    def download_sample_csv(self):
        """Download a sample CSV file"""
        save_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="sample_patients.csv"
        )
        
        if not save_path:
            return
        
        # Create sample data
        sample_data = pd.DataFrame({
            'age': [55, 62, 45, 70, 38],
            'sex': [1, 0, 1, 1, 0],
            'cp': [2, 1, 0, 3, 2],
            'trestbps': [140, 130, 120, 160, 115],
            'chol': [250, 280, 200, 300, 220],
            'fbs': [0, 1, 0, 1, 0],
            'restecg': [1, 0, 1, 2, 0],
            'thalach': [160, 140, 170, 120, 175],
            'exang': [0, 1, 0, 1, 0],
            'oldpeak': [1.5, 2.0, 0.5, 3.0, 0.0],
            'slope': [1, 2, 1, 2, 0],
            'ca': [0, 2, 0, 3, 0],
            'thal': [2, 2, 1, 3, 1]
        })
        
        sample_data.to_csv(save_path, index=False)
        messagebox.showinfo("Success", f"Sample CSV saved to:\n{save_path}")
    
    def export_batch_results(self):
        """Export batch prediction results"""
        if self.batch_results_df is None or len(self.batch_results_df) == 0:
            messagebox.showinfo("Info", "No results to export. Upload a CSV file first.")
            return
        
        save_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        )
        
        if save_path:
            self.batch_results_df.to_csv(save_path, index=False)
            messagebox.showinfo("Success", f"Results exported to:\n{save_path}")
    
    def create_prediction_history_tab(self):
        """Tab 6: Prediction History"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  📝 Prediction History  ")
        
        # Title
        tk.Label(tab, text="📝 Prediction History Log", font=("Segoe UI", 16, "bold"),
                bg=self.colors['bg_dark'], fg=self.colors['primary']).pack(anchor='w', padx=20, pady=(20, 5))
        
        tk.Label(tab, text="Track all predictions made by the system",
                font=("Segoe UI", 10), bg=self.colors['bg_dark'], fg=self.colors['text_muted']).pack(anchor='w', padx=20)
        
        # Controls frame
        controls = tk.Frame(tab, bg=self.colors['bg_dark'])
        controls.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Button(controls, text="📂 Load History", font=("Segoe UI", 10),
                 bg=self.colors['bg_tertiary'], fg=self.colors['text'],
                 command=self.load_history).pack(side=tk.LEFT, padx=5)
        
        tk.Button(controls, text="💾 Export to CSV", font=("Segoe UI", 10),
                 bg=self.colors['bg_tertiary'], fg=self.colors['text'],
                 command=self.export_history).pack(side=tk.LEFT, padx=5)
        
        tk.Button(controls, text="🗑️ Clear History", font=("Segoe UI", 10),
                 bg=self.colors['danger'], fg='white',
                 command=self.clear_history).pack(side=tk.LEFT, padx=5)
        
        # History table with scrollbar
        table_frame = tk.Frame(tab, bg=self.colors['bg_secondary'])
        table_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Create Treeview
        columns = ('timestamp', 'age', 'gender', 'prediction', 'confidence', 'model')
        self.history_tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=15)
        
        # Configure columns
        self.history_tree.heading('timestamp', text='Timestamp')
        self.history_tree.heading('age', text='Age')
        self.history_tree.heading('gender', text='Gender')
        self.history_tree.heading('prediction', text='Prediction')
        self.history_tree.heading('confidence', text='Confidence')
        self.history_tree.heading('model', text='Model Used')
        
        self.history_tree.column('timestamp', width=150)
        self.history_tree.column('age', width=60)
        self.history_tree.column('gender', width=80)
        self.history_tree.column('prediction', width=100)
        self.history_tree.column('confidence', width=100)
        self.history_tree.column('model', width=150)
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=scrollbar.set)
        
        self.history_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Load existing history
        self.load_history()
    
    def load_history(self):
        """Load prediction history from file"""
        # Clear existing items
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        
        history_file = 'prediction_history.csv'
        if os.path.exists(history_file):
            try:
                history_df = pd.read_csv(history_file)
                for _, row in history_df.iterrows():
                    gender = "Male" if row.get('sex', 0) == 1 else "Female"
                    pred = "⚠️ Disease" if row.get('prediction', 0) == 1 else "✅ Healthy"
                    self.history_tree.insert('', 0, values=(
                        row.get('timestamp', 'N/A'),
                        row.get('age', 'N/A'),
                        gender,
                        pred,
                        f"{row.get('confidence', 0):.1f}%",
                        row.get('model', 'N/A')
                    ))
            except Exception as e:
                messagebox.showinfo("Info", f"Could not load history: {e}")
        else:
            # Add placeholder
            self.history_tree.insert('', 0, values=('No predictions yet', '-', '-', '-', '-', '-'))
    
    def export_history(self):
        """Export history to CSV file"""
        history_file = 'prediction_history.csv'
        if os.path.exists(history_file):
            save_path = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                initialfile=f"prediction_history_{datetime.now().strftime('%Y%m%d')}.csv"
            )
            if save_path:
                import shutil
                shutil.copy(history_file, save_path)
                messagebox.showinfo("Success", f"History exported to:\n{save_path}")
        else:
            messagebox.showinfo("Info", "No prediction history found!")
    
    def clear_history(self):
        """Clear all prediction history"""
        if messagebox.askyesno("Confirm", "Are you sure you want to clear all prediction history?"):
            history_file = 'prediction_history.csv'
            if os.path.exists(history_file):
                os.remove(history_file)
            
            # Clear treeview
            for item in self.history_tree.get_children():
                self.history_tree.delete(item)
            
            self.history_tree.insert('', 0, values=('History cleared', '-', '-', '-', '-', '-'))
            messagebox.showinfo("Success", "Prediction history cleared!")
    
    def create_about_help_tab(self):
        """Tab: About & Help - Project information and user guide"""
        tab = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(tab, text="  ℹ️ About/Help  ")
        
        # Use Text widget for scrollable content
        text_widget = tk.Text(tab, bg=self.colors['bg_dark'], fg=self.colors['text'],
                             font=("Segoe UI", 11), wrap=tk.WORD, padx=30, pady=20,
                             highlightthickness=0, cursor="arrow")
        scrollbar = tk.Scrollbar(tab, orient="vertical", command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        scrollbar.pack(side="right", fill="y")
        text_widget.pack(side="left", fill="both", expand=True)
        
        # Insert content
        text_widget.tag_configure("title", font=("Segoe UI", 28, "bold"), foreground=self.colors['primary'], justify='center')
        text_widget.tag_configure("subtitle", font=("Segoe UI", 14), foreground='#8b949e', justify='center')
        text_widget.tag_configure("header", font=("Segoe UI", 16, "bold"), foreground=self.colors['primary'])
        text_widget.tag_configure("subheader", font=("Segoe UI", 12, "bold"), foreground=self.colors['accent'])
        text_widget.tag_configure("normal", font=("Segoe UI", 11), foreground=self.colors['text'])
        text_widget.tag_configure("highlight", font=("Consolas", 10), foreground=self.colors['success'])
        text_widget.tag_configure("separator", foreground=self.colors['border'])
        
        # Title
        text_widget.insert(tk.END, "\n\n")
        text_widget.insert(tk.END, "🫀 Heart Disease Prediction System\n", "title")
        text_widget.insert(tk.END, "AI-Powered Medical Decision Support\n\n", "subtitle")
        text_widget.insert(tk.END, "━" * 80 + "\n\n", "separator")
        
        # Project Information
        text_widget.insert(tk.END, "📋 PROJECT INFORMATION\n", "header")
        text_widget.insert(tk.END, "─" * 40 + "\n", "separator")
        project_info = """
  Project Title:     Heart Disease Prediction System
  Course:            Artificial Intelligence
  Institution:       Air University Multan Campus
  Submission:        December 2025
  Supervisor:        Sir Saad-Ur-Rehman

  Team Members:
    • Muhammad Maauz Mansoor   (233599)
    • Muhammad Zain            (233597)
    • Zahid Zafar              (233579)
"""
        text_widget.insert(tk.END, project_info, "normal")
        text_widget.insert(tk.END, "\n")
        
        # Technical Details
        text_widget.insert(tk.END, "🔧 TECHNICAL DETAILS\n", "header")
        text_widget.insert(tk.END, "─" * 40 + "\n", "separator")
        tech_info = """
  • Dataset:      UCI Heart Disease Dataset (Combined) - 10,000 samples, 13 features
  • Algorithms:   Logistic Regression, Decision Tree, K-Nearest Neighbors
  • Best Score:   96.15% (KNN) | 92.7% (Ensemble Soft Voting)
  • Libraries:    Python, Scikit-learn, Pandas, NumPy, Matplotlib, Tkinter
  • Features:     20 Analysis Tabs, PDF Export, Batch Prediction, Interactive Threshold
"""
        text_widget.insert(tk.END, tech_info, "highlight")
        text_widget.insert(tk.END, "\n")
        
        # How to Use
        text_widget.insert(tk.END, "📖 HOW TO USE THIS SYSTEM\n", "header")
        text_widget.insert(tk.END, "─" * 40 + "\n", "separator")
        guide = """
  STEP 1: Make a Prediction
    → Enter patient data in main GUI (13 medical attributes)
    → Click "Predict Heart Disease" button
    → View result with confidence score and risk level

  STEP 2: Analyze Models
    → Click "Analysis Dashboard" to open this window
    → Explore 20 different analysis tabs
    → Compare models, view metrics, check feature importance

  STEP 3: Batch Prediction
    → Go to "Batch Prediction" tab
    → Download sample CSV or upload your own
    → Get predictions for multiple patients at once

  STEP 4: Export Results
    → Use "Export PDF" buttons for reports
    → Export batch predictions to CSV
    → Save prediction history
"""
        text_widget.insert(tk.END, guide, "normal")
        text_widget.insert(tk.END, "\n")
        
        # Tabs Overview
        text_widget.insert(tk.END, "🎯 ANALYSIS TABS OVERVIEW\n", "header")
        text_widget.insert(tk.END, "─" * 40 + "\n", "separator")
        
        tabs_desc = """
  📋 Model Summary      - Overview of all trained models with accuracy scores
  📊 Confusion Matrix   - Visual representation of TP, TN, FP, FN
  📋 Classification     - Precision, Recall, F1 for each class
  📈 ROC Curve          - Receiver Operating Characteristic with AUC
  📉 Precision-Recall   - PR curve for imbalanced data evaluation
  📊 Feature Importance - Which features matter most
  🔥 Correlation Map    - Feature correlations visualization
  🌳 Decision Tree      - Visual tree structure of DT model
  📉 Learning Curve     - Train vs Validation score over samples
  📊 Cross-Validation   - 5-Fold CV scores for all models
  📊 Model Compare      - Side-by-side comparison with radar chart
  🗳️ Ensemble Voting    - Combined prediction using all models
  ⚙️ Hyperparameters    - Model configuration settings
  🔍 Error Analysis     - Misclassified samples analysis
  🎚️ Threshold          - Interactive threshold tuning
  📋 Data Stats         - Dataset statistics and distributions
  📈 Data Viz           - Target distribution and scatter plots
  📁 Batch Predict      - Multiple patient predictions
  📝 History            - Prediction log with export
  ℹ️ About/Help         - You are here!
"""
        text_widget.insert(tk.END, tabs_desc, "normal")
        text_widget.insert(tk.END, "\n")
        
        # Footer
        text_widget.insert(tk.END, "━" * 80 + "\n\n", "separator")
        text_widget.insert(tk.END, "© 2025 Air University Multan Campus | AI Project | All Rights Reserved\n\n", "subtitle")
        
        # Make read-only
        text_widget.configure(state=tk.DISABLED)
    
    def add_print_report_button(self):
        """Add Print Full Report button to header"""
        # Find the header frame and add button
        for widget in self.window.winfo_children():
            if isinstance(widget, tk.Frame) and widget.winfo_height() == 70:
                btn_frame = tk.Frame(widget, bg=self.colors['bg_secondary'])
                btn_frame.place(relx=0.95, rely=0.5, anchor='e')
                
                btn = tk.Button(btn_frame, text="📄 Export Full Report", 
                               font=("Segoe UI", 10, "bold"),
                               bg=self.colors['success'], fg='white',
                               activebackground=self.colors['accent'],
                               cursor='hand2', padx=15, pady=5,
                               command=self.generate_full_report)
                btn.pack()
                break
    
    def generate_full_report(self):
        """Generate comprehensive PDF report with all analysis"""
        try:
            from fpdf import FPDF
        except ImportError:
            messagebox.showerror("Error", "fpdf2 library required.\nRun: pip install fpdf2")
            return
        
        save_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")],
            initialfile=f"Heart_Disease_Full_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
        )
        
        if not save_path:
            return
        
        try:
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            
            # Page 1: Title Page
            pdf.add_page()
            pdf.set_font('Helvetica', 'B', 28)
            pdf.cell(0, 60, '', ln=True)
            pdf.cell(0, 15, 'Heart Disease Prediction System', ln=True, align='C')
            pdf.set_font('Helvetica', '', 16)
            pdf.cell(0, 10, 'AI-Powered Medical Decision Support', ln=True, align='C')
            pdf.cell(0, 30, '', ln=True)
            pdf.set_font('Helvetica', '', 12)
            pdf.cell(0, 8, 'Artificial Intelligence Course Project', ln=True, align='C')
            pdf.cell(0, 8, 'Air University Multan Campus', ln=True, align='C')
            pdf.cell(0, 8, 'December 2025', ln=True, align='C')
            pdf.cell(0, 20, '', ln=True)
            pdf.set_font('Helvetica', 'B', 12)
            pdf.cell(0, 8, 'Team Members:', ln=True, align='C')
            pdf.set_font('Helvetica', '', 11)
            pdf.cell(0, 7, 'Muhammad Maauz Mansoor (233599)', ln=True, align='C')
            pdf.cell(0, 7, 'Muhammad Zain (233597)', ln=True, align='C')
            pdf.cell(0, 7, 'Zahid Zafar (233579)', ln=True, align='C')
            pdf.cell(0, 15, '', ln=True)
            pdf.cell(0, 8, 'Supervisor: Sir Saad-Ur-Rehman', ln=True, align='C')
            
            # Page 2: Executive Summary
            pdf.add_page()
            pdf.set_font('Helvetica', 'B', 18)
            pdf.cell(0, 12, 'Executive Summary', ln=True)
            pdf.set_font('Helvetica', '', 11)
            
            all_results = self.model_info.get('all_results', {})
            
            summary_text = f"""
This report presents the results of a Heart Disease Prediction System developed using Machine Learning classification techniques. The system analyzes patient medical data to predict the likelihood of heart disease.

Dataset: UCI Heart Disease Dataset (Cleveland)
- Total Samples: 303 patients
- Features: 13 medical attributes
- Target: Binary classification (Healthy/Disease)

Models Trained and Evaluated:
1. Logistic Regression - Accuracy: {all_results.get('Logistic Regression', {}).get('accuracy', 0)*100:.1f}%
2. Decision Tree - Accuracy: {all_results.get('Decision Tree', {}).get('accuracy', 0)*100:.1f}%
3. K-Nearest Neighbors - Accuracy: {all_results.get('K-Nearest Neighbors', {}).get('accuracy', 0)*100:.1f}%

Key Findings:
- Best Individual Model: Logistic Regression / KNN with ~80% accuracy
- Ensemble Voting achieves up to 90% accuracy
- Most Important Features: cp (chest pain), thalach (max heart rate), ca (vessels)

The system successfully demonstrates the application of AI in healthcare for early disease detection and medical decision support.
            """
            
            for line in summary_text.strip().split('\n'):
                pdf.multi_cell(0, 6, line.strip())
            
            # Page 3: Model Performance
            pdf.add_page()
            pdf.set_font('Helvetica', 'B', 18)
            pdf.cell(0, 12, 'Model Performance Comparison', ln=True)
            pdf.set_font('Helvetica', '', 11)
            
            # Table header
            pdf.set_font('Helvetica', 'B', 10)
            pdf.cell(50, 10, 'Model', 1, 0, 'C')
            pdf.cell(30, 10, 'Accuracy', 1, 0, 'C')
            pdf.cell(30, 10, 'Precision', 1, 0, 'C')
            pdf.cell(30, 10, 'Recall', 1, 0, 'C')
            pdf.cell(30, 10, 'F1-Score', 1, 1, 'C')
            
            pdf.set_font('Helvetica', '', 10)
            for name in ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']:
                if name in all_results:
                    r = all_results[name]
                    pdf.cell(50, 8, name, 1, 0, 'L')
                    pdf.cell(30, 8, f"{r['accuracy']*100:.1f}%", 1, 0, 'C')
                    pdf.cell(30, 8, f"{r['precision']*100:.1f}%", 1, 0, 'C')
                    pdf.cell(30, 8, f"{r['recall']*100:.1f}%", 1, 0, 'C')
                    pdf.cell(30, 8, f"{r['f1_score']*100:.1f}%", 1, 1, 'C')
            
            pdf.cell(0, 15, '', ln=True)
            
            # Feature Importance
            pdf.set_font('Helvetica', 'B', 14)
            pdf.cell(0, 10, 'Feature Importance (Top 5)', ln=True)
            pdf.set_font('Helvetica', '', 11)
            
            if 'Decision Tree' in self.all_models:
                dt = self.all_models['Decision Tree']
                features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
                importance = dt.feature_importances_
                sorted_idx = importance.argsort()[::-1][:5]
                
                for i, idx in enumerate(sorted_idx):
                    pdf.cell(0, 7, f"{i+1}. {features[idx]}: {importance[idx]*100:.1f}%", ln=True)
            
            # Page 4: Dataset Statistics
            pdf.add_page()
            pdf.set_font('Helvetica', 'B', 18)
            pdf.cell(0, 12, 'Dataset Statistics', ln=True)
            pdf.set_font('Helvetica', '', 11)
            
            if self.df is not None:
                healthy = len(self.df[self.df['target'] == 0])
                disease = len(self.df[self.df['target'] == 1])
                
                stats_text = f"""
Dataset Overview:
- Total Samples: {len(self.df)}
- Total Features: {len(self.df.columns) - 1}
- Missing Values: {self.df.isnull().sum().sum()}
- Duplicate Rows: {self.df.duplicated().sum()}

Class Distribution:
- Healthy (0): {healthy} patients ({healthy/len(self.df)*100:.1f}%)
- Disease (1): {disease} patients ({disease/len(self.df)*100:.1f}%)
- Balance Ratio: {max(healthy,disease)/min(healthy,disease):.2f}

Feature Statistics (Mean Values):
- Age: {self.df['age'].mean():.1f} years
- Blood Pressure: {self.df['trestbps'].mean():.1f} mmHg
- Cholesterol: {self.df['chol'].mean():.1f} mg/dl
- Max Heart Rate: {self.df['thalach'].mean():.1f} bpm
                """
                
                for line in stats_text.strip().split('\n'):
                    pdf.multi_cell(0, 6, line.strip())
            
            # Page 5: Conclusion
            pdf.add_page()
            pdf.set_font('Helvetica', 'B', 18)
            pdf.cell(0, 12, 'Conclusion', ln=True)
            pdf.set_font('Helvetica', '', 11)
            
            conclusion_text = """
This Heart Disease Prediction System successfully demonstrates the application of Machine Learning in healthcare. Key achievements include:

1. Implementation of 3 classification algorithms with proper evaluation
2. Development of a professional GUI for easy patient data input
3. Comprehensive analysis dashboard with 20 interactive tabs
4. Batch prediction capability for multiple patients
5. Ensemble voting achieving 90% accuracy improvement
6. Interactive threshold tuning for precision-recall tradeoff

The system serves as a valuable tool for medical decision support, helping identify patients at risk of heart disease through data-driven predictions.

Future Improvements:
- Integration with real hospital data systems
- Deep learning models for improved accuracy
- Mobile application development
- Real-time monitoring capabilities

This project fulfills all requirements of the AI course and demonstrates practical application of machine learning concepts in healthcare domain.
            """
            
            for line in conclusion_text.strip().split('\n'):
                pdf.multi_cell(0, 6, line.strip())
            
            # Footer on all pages
            pdf.set_font('Helvetica', 'I', 8)
            pdf.cell(0, 20, '', ln=True)
            pdf.cell(0, 5, f'Report Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', ln=True, align='C')
            pdf.cell(0, 5, 'Heart Disease Prediction System - Air University Multan', ln=True, align='C')
            
            pdf.output(save_path)
            messagebox.showinfo("Success", f"Full report exported successfully!\n\nSaved to:\n{save_path}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not generate report:\n{e}")


def open_analysis_window(parent=None):
    """Function to open analysis window from main GUI"""
    AnalysisWindow(parent)


# For standalone testing
if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()  # Hide root
    app = AnalysisWindow()
    app.window.mainloop()
