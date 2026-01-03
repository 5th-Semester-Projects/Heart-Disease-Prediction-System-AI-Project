"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           HEART DISEASE PREDICTION SYSTEM - GUI APPLICATION                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Professional GUI with proper input validation and model comparison          ║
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
from tkinter import ttk, messagebox
import pickle
import numpy as np
import pandas as pd
import os
from datetime import datetime


class HeartDiseasePredictionApp:
    """Main GUI Application Class"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🫀 Heart Disease Prediction System - AI Project")
        self.root.geometry("1100x750")
        self.root.minsize(1000, 700)
        
        # Professional Dark Theme Colors
        self.colors = {
            'bg_dark': '#0d1117',           # GitHub dark background
            'bg_secondary': '#161b22',       # Card background
            'bg_tertiary': '#21262d',        # Input background
            'accent': '#238636',             # Green accent (healthy)
            'danger': '#da3633',             # Red (disease)
            'warning': '#d29922',            # Yellow warning
            'primary': '#58a6ff',            # Blue primary
            'text': '#c9d1d9',               # Light text
            'text_muted': '#8b949e',         # Muted text
            'border': '#30363d',             # Border color
            'success': '#2ea043',            # Success green
            'purple': '#8957e5',             # Purple accent
        }
        
        self.root.configure(bg=self.colors['bg_dark'])
        
        # Input validation ranges (based on combined UCI datasets - 10,000 records)
        self.validation_rules = {
            'age': {'min': 29, 'max': 77, 'type': 'int', 'label': 'Age'},
            'sex': {'min': 0, 'max': 1, 'type': 'int', 'label': 'Gender'},
            'cp': {'min': 0, 'max': 4, 'type': 'int', 'label': 'Chest Pain Type'},
            'trestbps': {'min': 90, 'max': 200, 'type': 'int', 'label': 'Blood Pressure'},
            'chol': {'min': 120, 'max': 600, 'type': 'int', 'label': 'Cholesterol'},
            'fbs': {'min': 0, 'max': 1, 'type': 'int', 'label': 'Fasting Blood Sugar'},
            'restecg': {'min': 0, 'max': 2, 'type': 'int', 'label': 'Resting ECG'},
            'thalach': {'min': 70, 'max': 210, 'type': 'int', 'label': 'Max Heart Rate'},
            'exang': {'min': 0, 'max': 1, 'type': 'int', 'label': 'Exercise Angina'},
            'oldpeak': {'min': 0, 'max': 6.5, 'type': 'float', 'label': 'ST Depression'},
            'slope': {'min': 0, 'max': 3, 'type': 'int', 'label': 'Slope'},
            'ca': {'min': 0, 'max': 4, 'type': 'int', 'label': 'Major Vessels'},
            'thal': {'min': 0, 'max': 7, 'type': 'int', 'label': 'Thalassemia'},
        }
        
        self.load_models()
        self.create_gui()
    
    def load_models(self):
        """Load trained models and data"""
        try:
            with open('heart_disease_model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            with open('scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
            with open('model_info.pkl', 'rb') as f:
                self.model_info = pickle.load(f)
            with open('all_models.pkl', 'rb') as f:
                self.all_models = pickle.load(f)
            self.model_loaded = True
        except FileNotFoundError:
            self.model_loaded = False
            self.model = None
            self.scaler = None
            self.model_info = {'model_name': 'Not Loaded', 'all_results': {}}
            self.all_models = {}
    
    def create_gui(self):
        """Create the main GUI"""
        
        # ═══════════════════════════════════════════════════════════════════
        # HEADER
        # ═══════════════════════════════════════════════════════════════════
        header = tk.Frame(self.root, bg=self.colors['bg_secondary'], height=100)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        # Logo and Title
        title_frame = tk.Frame(header, bg=self.colors['bg_secondary'])
        title_frame.pack(expand=True)
        
        tk.Label(title_frame, text="🫀", font=("Segoe UI Emoji", 36),
                 bg=self.colors['bg_secondary'], fg=self.colors['danger']).pack(side=tk.LEFT, padx=10)
        
        title_text = tk.Frame(title_frame, bg=self.colors['bg_secondary'])
        title_text.pack(side=tk.LEFT)
        
        tk.Label(title_text, text="Heart Disease Prediction System",
                 font=("Segoe UI", 22, "bold"), bg=self.colors['bg_secondary'],
                 fg=self.colors['text']).pack(anchor='w')
        
        tk.Label(title_text, text="AI-Powered Medical Diagnosis • Air University Multan Campus",
                 font=("Segoe UI", 10), bg=self.colors['bg_secondary'],
                 fg=self.colors['text_muted']).pack(anchor='w')
        
        # Model status badge
        if self.model_loaded:
            status_text = f"✓ Model: {self.model_info.get('model_name', 'Unknown')}"
            status_color = self.colors['success']
        else:
            status_text = "⚠ Model not loaded - Run train_model.py first!"
            status_color = self.colors['warning']
        
        tk.Label(header, text=status_text, font=("Segoe UI", 9, "bold"),
                 bg=status_color, fg='white', padx=10, pady=3).place(relx=0.98, rely=0.5, anchor='e')
        
        # ═══════════════════════════════════════════════════════════════════
        # MAIN CONTENT
        # ═══════════════════════════════════════════════════════════════════
        main_container = tk.Frame(self.root, bg=self.colors['bg_dark'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=15)
        
        # Left Panel - Patient Input
        left_panel = tk.Frame(main_container, bg=self.colors['bg_secondary'], width=400)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        self.create_input_panel(left_panel)
        
        # Right Panel - Results & Comparison
        right_panel = tk.Frame(main_container, bg=self.colors['bg_dark'])
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.create_result_panel(right_panel)
        
        # ═══════════════════════════════════════════════════════════════════
        # FOOTER
        # ═══════════════════════════════════════════════════════════════════
        footer = tk.Frame(self.root, bg=self.colors['bg_secondary'], height=45)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        footer.pack_propagate(False)
        
        # Footer left - Analysis button
        footer_left = tk.Frame(footer, bg=self.colors['bg_secondary'])
        footer_left.pack(side=tk.LEFT, padx=15, pady=8)
        
        tk.Button(footer_left, text="📊 Open Analysis Dashboard", font=("Segoe UI", 9, "bold"),
                 bg=self.colors['purple'], fg='white', relief=tk.FLAT, cursor='hand2',
                 padx=15, command=self.open_analysis).pack(side=tk.LEFT)
        
        # Footer center - Credits
        tk.Label(footer, text="© 2025 Muhammad Maauz Mansoor • Muhammad Zain • Zahid Zafar | AI Project - Air University Multan",
                 font=("Segoe UI", 9), bg=self.colors['bg_secondary'],
                 fg=self.colors['text_muted']).pack(expand=True)
    
    def open_analysis(self):
        """Open the advanced analysis window"""
        try:
            from analysis_window import AnalysisWindow
            AnalysisWindow(self.root)
        except ImportError as e:
            messagebox.showerror("Error", f"Could not open analysis window:\n{e}")
    
    def create_input_panel(self, parent):
        """Create patient data input panel with validation"""
        
        # Header
        header = tk.Frame(parent, bg=self.colors['bg_secondary'])
        header.pack(fill=tk.X, padx=15, pady=(15, 5))
        
        tk.Label(header, text="📋 Patient Information", font=("Segoe UI", 14, "bold"),
                 bg=self.colors['bg_secondary'], fg=self.colors['primary']).pack(anchor='w')
        
        tk.Label(header, text="Enter medical data for heart disease prediction",
                 font=("Segoe UI", 9), bg=self.colors['bg_secondary'],
                 fg=self.colors['text_muted']).pack(anchor='w')
        
        # Scrollable input area
        canvas_frame = tk.Frame(parent, bg=self.colors['bg_secondary'])
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        canvas = tk.Canvas(canvas_frame, bg=self.colors['bg_secondary'], 
                          highlightthickness=0, width=360)
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        
        scroll_frame = tk.Frame(canvas, bg=self.colors['bg_secondary'])
        scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw", width=360)
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Input fields definition with full labels and tooltips
        fields_info = [
            ('age', 'Age (Years)', '29-77', 'Patient age in years (29-77)'),
            ('sex', 'Gender', '0=F, 1=M', '0 = Female\n1 = Male'),
            ('cp', 'Chest Pain Type', '0-3', '0 = Typical Angina\n1 = Atypical Angina\n2 = Non-anginal Pain\n3 = Asymptomatic'),
            ('trestbps', 'Resting BP (mm Hg)', '94-200', 'Resting Blood Pressure\nin mm Hg (94-200)'),
            ('chol', 'Cholesterol (mg/dl)', '126-564', 'Serum Cholesterol\nin mg/dl (126-564)'),
            ('fbs', 'Fasting Blood Sugar', '0-1', '0 = FBS <= 120 mg/dl\n1 = FBS > 120 mg/dl'),
            ('restecg', 'Resting ECG', '0-2', '0 = Normal\n1 = ST-T Wave Abnormality\n2 = Left Ventricular Hypertrophy'),
            ('thalach', 'Max Heart Rate', '71-202', 'Maximum Heart Rate\nAchieved (71-202 bpm)'),
            ('exang', 'Exercise Angina', '0-1', '0 = No Angina\n1 = Exercise Induced Angina'),
            ('oldpeak', 'ST Depression', '0-6.2', 'ST Depression induced\nby exercise (0.0 - 6.2)'),
            ('slope', 'ST Slope', '0-2', '0 = Upsloping\n1 = Flat\n2 = Downsloping'),
            ('ca', 'Major Vessels (0-4)', '0-4', 'Number of Major Vessels\nColored by Fluoroscopy\n(0, 1, 2, 3, or 4)'),
            ('thal', 'Thalassemia', '0-3', '0 = Normal\n1 = Fixed Defect\n2 = Reversible Defect\n3 = Other'),
        ]
        
        self.entries = {}
        self.error_labels = {}
        
        for field_name, label, range_text, tooltip in fields_info:
            self.create_input_field(scroll_frame, field_name, label, range_text, tooltip)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Enable mouse wheel scrolling
        def on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", on_mousewheel)
        
        # Buttons
        btn_frame = tk.Frame(parent, bg=self.colors['bg_secondary'])
        btn_frame.pack(fill=tk.X, padx=15, pady=15)
        
        # Predict Button
        predict_btn = tk.Button(btn_frame, text="🔍 PREDICT DISEASE",
                               font=("Segoe UI", 12, "bold"),
                               bg=self.colors['primary'], fg='white',
                               activebackground='#4090e0', activeforeground='white',
                               relief=tk.FLAT, cursor='hand2', height=2,
                               command=self.predict)
        predict_btn.pack(fill=tk.X, pady=(0, 8))
        
        # Secondary buttons row
        btn_row = tk.Frame(btn_frame, bg=self.colors['bg_secondary'])
        btn_row.pack(fill=tk.X)
        
        tk.Button(btn_row, text="📝 Sample Data", font=("Segoe UI", 10),
                 bg=self.colors['bg_tertiary'], fg=self.colors['text'],
                 activebackground=self.colors['border'], relief=tk.FLAT,
                 cursor='hand2', command=self.load_sample).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0,4))
        
        tk.Button(btn_row, text="🔄 Clear All", font=("Segoe UI", 10),
                 bg=self.colors['bg_tertiary'], fg=self.colors['text'],
                 activebackground=self.colors['border'], relief=tk.FLAT,
                 cursor='hand2', command=self.clear_all).pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(4,0))
    
    def create_input_field(self, parent, field_name, label, range_text, tooltip):
        """Create a single input field with validation indicator"""
        
        frame = tk.Frame(parent, bg=self.colors['bg_secondary'])
        frame.pack(fill=tk.X, pady=4, padx=5)
        
        # Label row
        label_row = tk.Frame(frame, bg=self.colors['bg_secondary'])
        label_row.pack(fill=tk.X)
        
        main_label = tk.Label(label_row, text=label, font=("Segoe UI", 10),
                bg=self.colors['bg_secondary'], fg=self.colors['text'])
        main_label.pack(side=tk.LEFT)
        
        # Info icon with tooltip
        info_btn = tk.Label(label_row, text=" ⓘ", font=("Segoe UI", 9),
                           bg=self.colors['bg_secondary'], fg=self.colors['primary'],
                           cursor='question_arrow')
        info_btn.pack(side=tk.LEFT)
        self.create_tooltip(info_btn, tooltip)
        
        tk.Label(label_row, text=f"[{range_text}]", font=("Segoe UI", 8),
                bg=self.colors['bg_secondary'], fg=self.colors['text_muted']).pack(side=tk.RIGHT)
        
        # Input row
        input_row = tk.Frame(frame, bg=self.colors['bg_secondary'])
        input_row.pack(fill=tk.X, pady=(2, 0))
        
        entry = tk.Entry(input_row, font=("Consolas", 11), width=20,
                        bg=self.colors['bg_tertiary'], fg=self.colors['text'],
                        insertbackground=self.colors['text'], relief=tk.FLAT,
                        highlightthickness=2, highlightbackground=self.colors['border'],
                        highlightcolor=self.colors['primary'])
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5)
        
        # Validation status indicator
        status_label = tk.Label(input_row, text="●", font=("Segoe UI", 12),
                               bg=self.colors['bg_secondary'], fg=self.colors['text_muted'])
        status_label.pack(side=tk.RIGHT, padx=(5, 0))
        
        # Error message label
        error_label = tk.Label(frame, text="", font=("Segoe UI", 8),
                              bg=self.colors['bg_secondary'], fg=self.colors['danger'])
        error_label.pack(anchor='w')
        
        self.entries[field_name] = entry
        self.error_labels[field_name] = (error_label, status_label)
        
        # Bind validation on focus out
        entry.bind('<FocusOut>', lambda e, fn=field_name: self.validate_field(fn))
        entry.bind('<KeyRelease>', lambda e, fn=field_name: self.validate_field(fn))
    
    def create_tooltip(self, widget, text):
        """Create a tooltip that shows on mouse hover"""
        def show_tooltip(event):
            tooltip = tk.Toplevel(widget)
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root+15}+{event.y_root+10}")
            
            # Tooltip frame with border
            tooltip_frame = tk.Frame(tooltip, bg='#58a6ff', padx=1, pady=1)
            tooltip_frame.pack()
            
            inner_frame = tk.Frame(tooltip_frame, bg='#1c2128', padx=8, pady=6)
            inner_frame.pack()
            
            label = tk.Label(inner_frame, text=text, font=("Segoe UI", 9),
                            bg='#1c2128', fg='#e6edf3', justify=tk.LEFT)
            label.pack()
            
            widget.tooltip = tooltip
            
        def hide_tooltip(event):
            if hasattr(widget, 'tooltip'):
                widget.tooltip.destroy()
        
        widget.bind("<Enter>", show_tooltip)
        widget.bind("<Leave>", hide_tooltip)
    
    def validate_field(self, field_name):
        """Validate a single field and update UI"""
        entry = self.entries[field_name]
        error_label, status_label = self.error_labels[field_name]
        rules = self.validation_rules[field_name]
        
        value = entry.get().strip()
        
        if value == "":
            error_label.config(text="")
            status_label.config(fg=self.colors['text_muted'])
            entry.config(highlightbackground=self.colors['border'])
            return True
        
        try:
            if rules['type'] == 'int':
                num_value = int(value)
            else:
                num_value = float(value)
            
            if num_value < rules['min'] or num_value > rules['max']:
                error_label.config(text=f"Must be {rules['min']}-{rules['max']}")
                status_label.config(fg=self.colors['danger'])
                entry.config(highlightbackground=self.colors['danger'])
                return False
            else:
                error_label.config(text="")
                status_label.config(fg=self.colors['success'])
                entry.config(highlightbackground=self.colors['success'])
                return True
                
        except ValueError:
            type_name = "integer" if rules['type'] == 'int' else "number"
            error_label.config(text=f"Enter valid {type_name}")
            status_label.config(fg=self.colors['danger'])
            entry.config(highlightbackground=self.colors['danger'])
            return False
    
    def validate_all_fields(self):
        """Validate all fields and return values if valid"""
        errors = []
        values = []
        field_order = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        
        for field in field_order:
            entry = self.entries[field]
            rules = self.validation_rules[field]
            value = entry.get().strip()
            
            if value == "":
                errors.append(f"• {rules['label']} is required")
                self.error_labels[field][0].config(text="Required")
                self.error_labels[field][1].config(fg=self.colors['warning'])
                entry.config(highlightbackground=self.colors['warning'])
                continue
            
            if not self.validate_field(field):
                errors.append(f"• {rules['label']} is invalid")
                continue
            
            try:
                if rules['type'] == 'int':
                    values.append(float(int(value)))
                else:
                    values.append(float(value))
            except:
                errors.append(f"• {rules['label']} is invalid")
        
        if errors:
            return None, errors
        
        # Create DataFrame with feature names to avoid sklearn warning
        import pandas as pd
        df = pd.DataFrame([values], columns=field_order)
        return df, None
    
    def create_result_panel(self, parent):
        """Create results and comparison panel"""
        
        # Result Card
        result_card = tk.Frame(parent, bg=self.colors['bg_secondary'])
        result_card.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(result_card, text="📊 Prediction Result", font=("Segoe UI", 14, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['primary']).pack(anchor='w', padx=15, pady=(15, 10))
        
        self.result_display = tk.Frame(result_card, bg=self.colors['bg_tertiary'])
        self.result_display.pack(fill=tk.X, padx=15, pady=(0, 15))
        
        self.result_icon = tk.Label(self.result_display, text="❓",
                                   font=("Segoe UI Emoji", 48),
                                   bg=self.colors['bg_tertiary'], fg=self.colors['text_muted'])
        self.result_icon.pack(pady=15)
        
        self.result_text = tk.Label(self.result_display, text="Enter patient data\nand click PREDICT",
                                   font=("Segoe UI", 16), bg=self.colors['bg_tertiary'],
                                   fg=self.colors['text_muted'], justify='center')
        self.result_text.pack(pady=(0, 10))
        
        self.confidence_text = tk.Label(self.result_display, text="",
                                       font=("Segoe UI", 11),
                                       bg=self.colors['bg_tertiary'], fg=self.colors['text_muted'])
        self.confidence_text.pack(pady=(0, 15))
        
        # Live Prediction Comparison Card
        compare_card = tk.Frame(parent, bg=self.colors['bg_secondary'])
        compare_card.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(compare_card, text="⚡ Live Algorithm Comparison", font=("Segoe UI", 14, "bold"),
                bg=self.colors['bg_secondary'], fg=self.colors['purple']).pack(anchor='w', padx=15, pady=(15, 5))
        
        tk.Label(compare_card, text="Real-time prediction from each algorithm", font=("Segoe UI", 9),
                bg=self.colors['bg_secondary'], fg=self.colors['text_muted']).pack(anchor='w', padx=15, pady=(0, 10))
        
        # Live comparison table
        table_frame = tk.Frame(compare_card, bg=self.colors['bg_tertiary'])
        table_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 15))
        
        # Headers
        headers = ['Algorithm', 'Prediction', 'Confidence', 'Time (ms)', 'Status']
        header_row = tk.Frame(table_frame, bg=self.colors['border'])
        header_row.pack(fill=tk.X)
        
        widths = [18, 12, 10, 10, 8]
        for i, h in enumerate(headers):
            tk.Label(header_row, text=h, font=("Segoe UI", 9, "bold"),
                    bg=self.colors['border'], fg=self.colors['text'],
                    width=widths[i], pady=8).pack(side=tk.LEFT, expand=True)
        
        # Data rows frame
        self.comparison_frame = tk.Frame(table_frame, bg=self.colors['bg_tertiary'])
        self.comparison_frame.pack(fill=tk.BOTH, expand=True)
        
        self.init_comparison_table()
    
    def init_comparison_table(self):
        """Initialize empty comparison table"""
        for widget in self.comparison_frame.winfo_children():
            widget.destroy()
        
        if not self.all_models:
            tk.Label(self.comparison_frame, text="Run train_model.py first",
                    font=("Segoe UI", 10), bg=self.colors['bg_tertiary'],
                    fg=self.colors['text_muted']).pack(pady=20)
            return
        
        self.live_rows = {}
        model_names = ['Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors']
        
        for i, name in enumerate(model_names):
            if name not in self.all_models:
                continue
                
            row = tk.Frame(self.comparison_frame, bg=self.colors['bg_tertiary'] if i % 2 == 0 else self.colors['bg_secondary'])
            row.pack(fill=tk.X)
            
            # Model name
            tk.Label(row, text=f"  {name}", font=("Segoe UI", 9),
                    bg=row['bg'], fg=self.colors['text'], width=18, anchor='w').pack(side=tk.LEFT, padx=2, pady=8)
            
            # Prediction (will update)
            pred_label = tk.Label(row, text="—", font=("Consolas", 9, "bold"),
                                 bg=row['bg'], fg=self.colors['text_muted'], width=12)
            pred_label.pack(side=tk.LEFT, expand=True)
            
            # Confidence (will update)
            conf_label = tk.Label(row, text="—", font=("Consolas", 9),
                                 bg=row['bg'], fg=self.colors['text_muted'], width=10)
            conf_label.pack(side=tk.LEFT, expand=True)
            
            # Time (will update)
            time_label = tk.Label(row, text="—", font=("Consolas", 9),
                                 bg=row['bg'], fg=self.colors['text_muted'], width=10)
            time_label.pack(side=tk.LEFT, expand=True)
            
            # Status (will update)
            status_label = tk.Label(row, text="⏳", font=("Segoe UI", 10),
                                   bg=row['bg'], fg=self.colors['text_muted'], width=8)
            status_label.pack(side=tk.LEFT, expand=True)
            
            self.live_rows[name] = {
                'row': row,
                'pred': pred_label,
                'conf': conf_label,
                'time': time_label,
                'status': status_label
            }
    
    def update_live_comparison(self, input_scaled):
        """Run prediction on all models and update live comparison"""
        import time
        
        results = []
        fastest_time = float('inf')
        fastest_model = ""
        
        for name, labels in self.live_rows.items():
            if name not in self.all_models:
                continue
            
            model = self.all_models[name]
            
            # Measure prediction time
            start = time.perf_counter()
            prediction = model.predict(input_scaled)[0]
            pred_time = (time.perf_counter() - start) * 1000  # Convert to ms
            
            # Get confidence
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(input_scaled)[0]
                confidence = max(probs) * 100
            else:
                confidence = 0
            
            # Track fastest
            if pred_time < fastest_time:
                fastest_time = pred_time
                fastest_model = name
            
            results.append({
                'name': name,
                'prediction': prediction,
                'confidence': confidence,
                'time': pred_time
            })
            
            # Update labels
            row_bg = labels['row']['bg']
            
            # Prediction result
            if prediction == 1:
                labels['pred'].config(text="⚠️ DISEASE", fg=self.colors['danger'], bg=row_bg)
            else:
                labels['pred'].config(text="✅ HEALTHY", fg=self.colors['success'], bg=row_bg)
            
            # Confidence
            labels['conf'].config(text=f"{confidence:.1f}%", fg=self.colors['text'], bg=row_bg)
            
            # Time
            labels['time'].config(text=f"{pred_time:.3f}", fg=self.colors['primary'], bg=row_bg)
            
            # Status - will update after all done
            labels['status'].config(text="✓", fg=self.colors['success'], bg=row_bg)
        
        # Mark fastest model
        if fastest_model and fastest_model in self.live_rows:
            self.live_rows[fastest_model]['status'].config(text="🚀", fg=self.colors['warning'])
            self.live_rows[fastest_model]['time'].config(fg=self.colors['warning'])
        
        return results
    
    def predict(self):
        """Make prediction with validation and live comparison"""
        if not self.model_loaded:
            messagebox.showerror("Error", "Model not loaded!\n\nPlease run train_model.py first.")
            return
        
        # Validate all inputs
        input_data, errors = self.validate_all_fields()
        
        if errors:
            error_msg = "Please fix the following errors:\n\n" + "\n".join(errors[:5])
            if len(errors) > 5:
                error_msg += f"\n... and {len(errors)-5} more"
            messagebox.showwarning("Validation Error", error_msg)
            return
        
        try:
            # Scale input
            input_scaled = self.scaler.transform(input_data)
            
            # Run live comparison on all models
            live_results = self.update_live_comparison(input_scaled)
            
            # Use best model for main result
            prediction = self.model.predict(input_scaled)[0]
            
            # Get probability from best model
            if hasattr(self.model, 'predict_proba'):
                probs = self.model.predict_proba(input_scaled)[0]
                confidence = max(probs) * 100
                conf_text = f"Confidence: {confidence:.1f}%"
            else:
                conf_text = ""
            
            # Count votes from all models
            disease_votes = sum(1 for r in live_results if r['prediction'] == 1)
            healthy_votes = len(live_results) - disease_votes
            vote_text = f"\nVotes: {disease_votes} Disease, {healthy_votes} Healthy"
            
            # Update display
            if prediction == 1:
                self.result_display.config(bg='#3d1515')
                self.result_icon.config(text="⚠️", bg='#3d1515', fg=self.colors['danger'])
                self.result_text.config(text="HEART DISEASE\nDETECTED", bg='#3d1515', fg=self.colors['danger'])
                self.confidence_text.config(text=conf_text + vote_text, bg='#3d1515', fg='#ff8888')
            else:
                self.result_display.config(bg='#153d15')
                self.result_icon.config(text="✅", bg='#153d15', fg=self.colors['success'])
                self.result_text.config(text="NO HEART DISEASE\nDETECTED", bg='#153d15', fg=self.colors['success'])
                self.confidence_text.config(text=conf_text + vote_text, bg='#153d15', fg='#88ff88')
            
            # Save prediction to history
            self.save_prediction_to_history(input_data, prediction, confidence if hasattr(self.model, 'predict_proba') else 0)
                
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Error: {str(e)}")
    
    def load_sample(self):
        """Load sample patient data"""
        sample = {
            'age': '55', 'sex': '1', 'cp': '2', 'trestbps': '140',
            'chol': '250', 'fbs': '0', 'restecg': '1', 'thalach': '160',
            'exang': '0', 'oldpeak': '1.5', 'slope': '1', 'ca': '0', 'thal': '2'
        }
        
        for field, value in sample.items():
            self.entries[field].delete(0, tk.END)
            self.entries[field].insert(0, value)
            self.validate_field(field)
    
    def save_prediction_to_history(self, input_data, prediction, confidence):
        """Save each prediction to history file for tracking"""
        try:
            history_file = 'prediction_history.csv'
            
            # Get input values
            input_values = input_data.iloc[0].to_dict()
            
            # Create new record
            record = {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'age': input_values.get('age', ''),
                'sex': input_values.get('sex', ''),
                'cp': input_values.get('cp', ''),
                'trestbps': input_values.get('trestbps', ''),
                'chol': input_values.get('chol', ''),
                'fbs': input_values.get('fbs', ''),
                'restecg': input_values.get('restecg', ''),
                'thalach': input_values.get('thalach', ''),
                'exang': input_values.get('exang', ''),
                'oldpeak': input_values.get('oldpeak', ''),
                'slope': input_values.get('slope', ''),
                'ca': input_values.get('ca', ''),
                'thal': input_values.get('thal', ''),
                'prediction': int(prediction),
                'confidence': confidence,
                'model': self.model_info.get('model_name', 'Unknown')
            }
            
            # Append to CSV
            if os.path.exists(history_file):
                history_df = pd.read_csv(history_file)
                history_df = pd.concat([history_df, pd.DataFrame([record])], ignore_index=True)
            else:
                history_df = pd.DataFrame([record])
            
            history_df.to_csv(history_file, index=False)
            
        except Exception as e:
            print(f"Warning: Could not save to history: {e}")
    
    def clear_all(self):
        """Clear all inputs and results"""
        for field in self.entries:
            self.entries[field].delete(0, tk.END)
            self.error_labels[field][0].config(text="")
            self.error_labels[field][1].config(fg=self.colors['text_muted'])
            self.entries[field].config(highlightbackground=self.colors['border'])
        
        # Reset result display
        self.result_display.config(bg=self.colors['bg_tertiary'])
        self.result_icon.config(text="❓", bg=self.colors['bg_tertiary'], fg=self.colors['text_muted'])
        self.result_text.config(text="Enter patient data\nand click PREDICT",
                               bg=self.colors['bg_tertiary'], fg=self.colors['text_muted'])
        self.confidence_text.config(text="", bg=self.colors['bg_tertiary'])
        
        # Reset live comparison table
        self.init_comparison_table()


class SplashScreen:
    """Professional Splash Screen with Fade Effect"""
    
    def __init__(self, root):
        self.root = root
        self.splash = tk.Toplevel(root)
        self.splash.title("")
        
        # Get screen dimensions
        screen_width = self.splash.winfo_screenwidth()
        screen_height = self.splash.winfo_screenheight()
        
        # Splash window size
        width = 700
        height = 500
        x = (screen_width - width) // 2
        y = (screen_height - height) // 2
        
        self.splash.geometry(f"{width}x{height}+{x}+{y}")
        self.splash.overrideredirect(True)  # Remove window decorations
        self.splash.attributes('-topmost', True)
        
        # Colors
        self.bg_color = '#0d1117'
        self.primary = '#58a6ff'
        self.success = '#238636'
        self.text = '#c9d1d9'
        self.danger = '#da3633'
        
        self.splash.configure(bg=self.bg_color)
        
        # Main container
        container = tk.Frame(self.splash, bg=self.bg_color)
        container.pack(expand=True, fill=tk.BOTH, padx=40, pady=40)
        
        # Heart Icon (using text emoji)
        self.heart_label = tk.Label(container, text="🫀", font=("Segoe UI Emoji", 72),
                                    bg=self.bg_color, fg=self.danger)
        self.heart_label.pack(pady=(20, 10))
        
        # Title
        tk.Label(container, text="Heart Disease Prediction System", 
                font=("Segoe UI", 28, "bold"),
                bg=self.bg_color, fg=self.text).pack(pady=(10, 5))
        
        # Subtitle
        tk.Label(container, text="AI-Powered Medical Decision Support", 
                font=("Segoe UI", 14),
                bg=self.bg_color, fg=self.primary).pack(pady=(0, 20))
        
        # Divider
        tk.Frame(container, bg=self.primary, height=2).pack(fill=tk.X, padx=50, pady=10)
        
        # Team Info
        team_frame = tk.Frame(container, bg=self.bg_color)
        team_frame.pack(pady=15)
        
        tk.Label(team_frame, text="Developed By:", font=("Segoe UI", 11),
                bg=self.bg_color, fg='#8b949e').pack()
        
        tk.Label(team_frame, text="Muhammad Maauz Mansoor  •  Muhammad Zain  •  Zahid Zafar", 
                font=("Segoe UI", 12, "bold"),
                bg=self.bg_color, fg=self.text).pack(pady=5)
        
        # Institution
        tk.Label(container, text="Air University Multan Campus", 
                font=("Segoe UI", 12),
                bg=self.bg_color, fg=self.success).pack(pady=(10, 5))
        
        tk.Label(container, text="Artificial Intelligence | December 2025", 
                font=("Segoe UI", 10),
                bg=self.bg_color, fg='#8b949e').pack()
        
        # Loading bar frame
        self.loading_frame = tk.Frame(container, bg='#21262d', height=6)
        self.loading_frame.pack(fill=tk.X, padx=80, pady=(30, 10))
        
        self.loading_bar = tk.Frame(self.loading_frame, bg=self.primary, height=6, width=0)
        self.loading_bar.place(x=0, y=0)
        
        # Loading text
        self.loading_text = tk.Label(container, text="Initializing...", 
                                     font=("Segoe UI", 10),
                                     bg=self.bg_color, fg='#8b949e')
        self.loading_text.pack()
        
        # Start animation
        self.loading_width = 0
        self.max_width = 540  # Loading bar max width
        self.animate_loading()
    
    def animate_loading(self):
        """Animate loading bar"""
        loading_messages = [
            (0, "Initializing..."),
            (15, "Loading ML Models..."),
            (35, "Preparing GUI Components..."),
            (55, "Loading Dataset..."),
            (75, "Configuring Analysis Tools..."),
            (90, "Almost Ready..."),
            (100, "Welcome!"),
        ]
        
        if self.loading_width < self.max_width:
            self.loading_width += 8
            self.loading_bar.config(width=self.loading_width)
            
            # Update loading text
            percent = int((self.loading_width / self.max_width) * 100)
            for threshold, msg in loading_messages:
                if percent >= threshold:
                    self.loading_text.config(text=msg)
            
            self.splash.after(30, self.animate_loading)
        else:
            # Loading complete - start fade out
            self.splash.after(500, self.fade_out)
    
    def fade_out(self):
        """Fade out splash screen"""
        try:
            alpha = self.splash.attributes('-alpha')
            if alpha > 0:
                alpha -= 0.08
                self.splash.attributes('-alpha', alpha)
                self.splash.after(30, self.fade_out)
            else:
                self.splash.destroy()
                self.root.deiconify()  # Show main window
                self.root.attributes('-alpha', 1.0)
        except:
            self.splash.destroy()
            self.root.deiconify()


def main():
    root = tk.Tk()
    root.withdraw()  # Hide main window initially
    
    # Set icon (optional)
    try:
        root.iconbitmap('heart.ico')
    except:
        pass
    
    # Show splash screen
    splash = SplashScreen(root)
    
    # Create main app (hidden)
    app = HeartDiseasePredictionApp(root)
    
    root.mainloop()


if __name__ == "__main__":
    main()
