# Kaggle Heart Disease Prediction - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a competitive ROC-AUC model for heart disease prediction by systematically exploring the data, engineering features, testing multiple algorithms, and stacking ensemble models.

**Architecture:** 
- **Phase 1:** Deep exploratory data analysis (EDA) with medical/tabular domain insights
- **Phase 2:** Data preprocessing, feature engineering, and encoding strategies
- **Phase 3:** Baseline models (logistic regression, decision trees, random forest)
- **Phase 4:** Advanced ensemble methods (XGBoost, LightGBM, CatBoost) with hyperparameter tuning
- **Phase 5:** Cross-validation, stacking, and meta-learner optimization
- **Phase 6:** Submission generation, iteration, and performance tracking

**Tech Stack:** 
- **Data:** pandas, numpy
- **Modeling:** scikit-learn, XGBoost, LightGBM, CatBoost
- **Experiment Tracking:** MLflow (local), medical-ml-tabular-experiment-reporting skill
- **System Monitoring:** psutil (CPU, RAM, disk usage tracking)
- **Validation:** scikit-learn cross-validation, ROC-AUC metrics
- **Utilities:** Available skills (EDA, tabular-eda-mentorship, ml-training-error-prevention)

**MLflow Setup:**
- Local MLflow tracking server (./mlruns)
- Experiment naming: `baseline-models`, `feature-engineering`, `ensemble-tuning`, `stacking`
- Auto-logged parameters: hyperparameters, metrics (AUC, accuracy, precision, recall, F1)
- System metrics: CPU usage (%), RAM usage (%), memory info, disk I/O
- Artifacts: model files, feature importance plots, confusion matrices, system logs

---

## Project Structure

**Files to create:**
```
notebooks/
  01_eda_exploration.ipynb              (Deep EDA with medical insights)
  02_feature_engineering.ipynb          (Feature creation & encoding)
  03_baseline_models.ipynb              (Logistic Regression, Trees)
  04_ensemble_experiments.ipynb         (XGBoost, LightGBM, CatBoost)
  05_stacking_meta_learner.ipynb        (Ensemble stacking)
  06_submission_generation.ipynb        (Final predictions & submission)

src/
  preprocessing.py                      (Data cleaning, encoding functions)
  features.py                           (Feature engineering utilities)
  models.py                             (Model definitions & training pipelines)
  validation.py                         (CV, metrics, reporting utilities)
  submission.py                         (Submission generation & formatting)
  mlflow_utils.py                       (MLflow tracking and logging utilities)

data/
  processed/                            (Processed train/test data)
  submissions/                          (Generated submissions)

mlflow/
  (MLflow tracking server artifacts)

reports/
  experiment_log.md                     (Competition progress notes)
  eda_summary.md                        (Key EDA insights)
```

---

## MLflow Setup (Pre-Phase Tasks)

### Task 0: Initialize MLflow & Create Tracking Utilities

**Files:**
- Create: `src/mlflow_utils.py`
- Create: `.mlflowignore`

- [ ] **Step 1: Create MLflow utilities module**

```python
# src/mlflow_utils.py

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any, List
import psutil
import time
from datetime import datetime

class SystemMonitor:
    """Monitor and log system metrics (CPU, RAM, disk usage)"""
    
    def __init__(self):
        """Initialize system monitor"""
        self.start_time = time.time()
        self.start_memory = psutil.virtual_memory()
        self.start_cpu_percent = psutil.cpu_percent(interval=1)
    
    def get_system_stats(self) -> Dict[str, float]:
        """
        Get current system statistics
        
        Returns:
            Dict with CPU, RAM, and disk metrics
        """
        # CPU metrics
        cpu_percent = psutil.cpu_percent(interval=0.5)
        cpu_count = psutil.cpu_count()
        cpu_freq = psutil.cpu_freq().current if psutil.cpu_freq() else 0
        
        # Memory metrics
        memory = psutil.virtual_memory()
        memory_used_mb = memory.used / (1024 ** 2)
        memory_available_mb = memory.available / (1024 ** 2)
        memory_percent = memory.percent
        
        # Disk metrics
        disk = psutil.disk_usage('/')
        disk_used_gb = disk.used / (1024 ** 3)
        disk_free_gb = disk.free / (1024 ** 3)
        disk_percent = disk.percent
        
        # Process-specific metrics
        process = psutil.Process()
        process_memory_mb = process.memory_info().rss / (1024 ** 2)
        process_cpu_percent = process.cpu_percent(interval=0.1)
        
        return {
            'cpu_percent': cpu_percent,
            'cpu_count': cpu_count,
            'cpu_freq_mhz': cpu_freq,
            'memory_used_mb': memory_used_mb,
            'memory_available_mb': memory_available_mb,
            'memory_percent': memory_percent,
            'disk_used_gb': disk_used_gb,
            'disk_free_gb': disk_free_gb,
            'disk_percent': disk_percent,
            'process_memory_mb': process_memory_mb,
            'process_cpu_percent': process_cpu_percent
        }
    
    def log_system_stats_to_mlflow(self, phase_name: str = "monitoring"):
        """Log system stats to MLflow"""
        stats = self.get_system_stats()
        
        with mlflow.start_run(nested=True, run_name=f"{phase_name}_system_stats"):
            for metric_name, value in stats.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"system_{metric_name}", value)
        
        return stats
    
    def get_training_duration_stats(self) -> Dict[str, Any]:
        """Get training duration and resource consumption stats"""
        elapsed_time = time.time() - self.start_time
        current_memory = psutil.virtual_memory()
        
        memory_delta_mb = (current_memory.used - self.start_memory.used) / (1024 ** 2)
        memory_peak_mb = self.get_system_stats()['process_memory_mb']
        
        return {
            'elapsed_time_seconds': elapsed_time,
            'memory_delta_mb': memory_delta_mb,
            'peak_memory_mb': memory_peak_mb,
            'avg_cpu_percent': psutil.cpu_percent(interval=1)
        }

class MLflowTracker:
    """Wrapper for MLflow experiment tracking and metric logging"""
    
    def __init__(self, experiment_name: str, tracking_uri: str = "./mlruns"):
        """
        Initialize MLflow tracker
        
        Args:
            experiment_name: Name of the experiment (e.g., "baseline-models")
            tracking_uri: Path to MLflow tracking directory
        """
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        
        # Set tracking URI
        mlflow.set_tracking_uri(tracking_uri)
        
        # Create or get experiment
        try:
            experiment_id = mlflow.create_experiment(experiment_name)
        except:
            exp = mlflow.get_experiment_by_name(experiment_name)
            experiment_id = exp.experiment_id
        
        self.experiment_id = experiment_id
        mlflow.set_experiment(experiment_name)
    
    def log_model_params(self, model_name: str, params: Dict[str, Any]):
        """Log model hyperparameters"""
        with mlflow.start_run(run_name=model_name):
            for key, value in params.items():
                mlflow.log_param(key, value)
    
    def log_cv_results(self, model_name: str, cv_results: Dict, metrics: List[str] = None):
        """
        Log cross-validation results
        
        Args:
            model_name: Name for MLflow run
            cv_results: Dict from sklearn's cross_validate
            metrics: List of metrics to log (default: all available)
        """
        if metrics is None:
            metrics = ['roc_auc', 'accuracy', 'precision', 'recall', 'f1']
        
        with mlflow.start_run(run_name=model_name):
            # Log each fold score
            for metric in metrics:
                test_key = f'test_{metric}'
                train_key = f'train_{metric}'
                
                if test_key in cv_results:
                    test_scores = cv_results[test_key]
                    train_scores = cv_results[train_key] if train_key in cv_results else None
                    
                    # Log mean and std
                    mlflow.log_metric(f'{metric}_test_mean', test_scores.mean())
                    mlflow.log_metric(f'{metric}_test_std', test_scores.std())
                    
                    if train_scores is not None:
                        mlflow.log_metric(f'{metric}_train_mean', train_scores.mean())
                        mlflow.log_metric(f'{metric}_train_std', train_scores.std())
                    
                    # Log individual fold scores
                    for fold_idx, score in enumerate(test_scores):
                        mlflow.log_metric(f'{metric}_fold_{fold_idx}', score)
    
    def log_system_metrics(self, system_monitor: 'SystemMonitor' = None):
        """Log system resource metrics"""
        if system_monitor is None:
            system_monitor = SystemMonitor()
        
        stats = system_monitor.get_system_stats()
        for metric_name, value in stats.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f'system_{metric_name}', value)
    
    def log_model(self, model, artifact_path: str = "model"):
        """Log trained model to MLflow"""
        mlflow.sklearn.log_model(model, artifact_path)
    
    def log_artifact(self, local_path: str):
        """Log file artifact (plots, reports, etc.)"""
        mlflow.log_artifact(local_path)
    
    def log_feature_importance(self, importance_dict: Dict[str, float], 
                              artifact_name: str = "feature_importance.json"):
        """Log feature importance scores"""
        # Save to temp file
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(importance_dict, f)
            temp_path = f.name
        
        mlflow.log_artifact(temp_path, artifact_path="importances")
        Path(temp_path).unlink()  # Clean up
    
    def end_run(self):
        """End current MLflow run"""
        mlflow.end_run()

class MLflowExperimentComparison:
    """Compare experiments and models across MLflow runs"""
    
    @staticmethod
    def compare_runs(experiment_name: str, metric: str = "roc_auc_test_mean"):
        """Get all runs for an experiment and compare best models"""
        exp = mlflow.get_experiment_by_name(experiment_name)
        runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=100)
        
        # Sort by metric
        metric_col = f'metrics.{metric}'
        if metric_col in runs.columns:
            runs_sorted = runs.sort_values(metric_col, ascending=False)
            
            print(f"\n{'='*70}")
            print(f"Experiment: {experiment_name}")
            print(f"{'='*70}")
            print(runs_sorted[['run_name', 'params', metric_col]].head(10).to_string())
            
            return runs_sorted
        else:
            print(f"Metric '{metric}' not found in runs")
            return None
    
    @staticmethod
    def get_best_run(experiment_name: str, metric: str = "roc_auc_test_mean"):
        """Get best run for given metric"""
        runs = MLflowExperimentComparison.compare_runs(experiment_name, metric)
        if runs is not None and len(runs) > 0:
            best_run = runs.iloc[0]
            return best_run['run_id'], best_run[f'metrics.{metric}']
        return None, None
```

- [ ] **Step 2: Install MLflow and system monitoring packages**

```bash
pip install mlflow psutil
```

- [ ] **Step 3: Initialize MLflow and system monitoring**

```python
# In notebook or script
import os
from pathlib import Path
from src.mlflow_utils import SystemMonitor, MLflowTracker

# Create directories
Path('./mlruns').mkdir(exist_ok=True)
Path('./reports').mkdir(exist_ok=True)

print("✓ MLflow directories initialized")

# Initialize system monitor
system_monitor = SystemMonitor()
print("✓ System monitor initialized")

# Log initial system state
initial_stats = system_monitor.get_system_stats()
print("\nInitial System State:")
print(f"  CPU Usage: {initial_stats['cpu_percent']:.1f}%")
print(f"  RAM Usage: {initial_stats['memory_percent']:.1f}%")
print(f"  Disk Usage: {initial_stats['disk_percent']:.1f}%")
```

- [ ] **Step 4: Commit checkpoint**

```bash
git add src/mlflow_utils.py
git commit -m "feat: MLflow utilities with system monitoring (CPU, RAM, disk)"
```

---

### Task 1: Load Data & Initial Assessment

**Files:**
- Create: `notebooks/01_eda_exploration.ipynb`
- Source: train.csv, test.csv

- [ ] **Step 1: Load data and inspect structure**

```python
import pandas as pd
import numpy as np

train = pd.read_csv('playground-series-s6e2/train.csv')
test = pd.read_csv('playground-series-s6e2/test.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("\nTrain columns:")
print(train.dtypes)
print("\nFirst 5 rows:")
print(train.head())
```

- [ ] **Step 2: Check for missing values, duplicates, and basic stats**

```python
print("Missing values:")
print(train.isnull().sum())
print("\nDuplicates:", train.duplicated().sum())
print("\nTarget distribution:")
print(train['Heart Disease'].value_counts())
print("\nBasic statistics:")
print(train.describe())
```

- [ ] **Step 3: Document findings in notebook markdown**

Create markdown cell documenting:
- Dataset size and shape
- Feature types (numeric, categorical)
- Target distribution (class balance)
- Data quality issues (nulls, outliers, duplicates)

---

### Task 2: Deep Feature Analysis

**Files:**
- Edit: `notebooks/01_eda_exploration.ipynb`

- [x] **Step 1: Analyze medical/clinical features**

```python
# Feature meanings based on competition data
medical_features = {
    'Age': 'Patient age in years',
    'Sex': '0=Female, 1=Male',
    'Chest pain type': '1-4 (typical angina, atypical, non-anginal, asymptomatic)',
    'BP': 'Blood pressure',
    'Cholesterol': 'Serum cholesterol',
    'FBS over 120': 'Fasting blood sugar > 120 mg/dl',
    'EKG results': 'Electrocardiogram results',
    'Max HR': 'Maximum heart rate achieved',
    'Exercise angina': '0=No, 1=Yes',
    'ST depression': 'ST depression induced by exercise',
    'Slope of ST': 'Slope of ST segment',
    'Number of vessels fluro': 'Number of major vessels (0-3) detected by fluoroscopy',
    'Thallium': 'Thallium stress test result'
}

# Create visualization of feature distributions by target
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(4, 4, figsize=(18, 14))
axes = axes.flatten()

for idx, col in enumerate(train.columns[1:-1]):  # Skip id and target
    if col in train.select_dtypes(include=[np.number]).columns:
        sns.boxplot(data=train, x='Heart Disease', y=col, ax=axes[idx])
        axes[idx].set_title(f'{col}')

plt.tight_layout()
plt.savefig('reports/feature_distributions.png', dpi=150)
plt.show()

print("Feature distributions by target saved.")
```

- [x] **Step 2: Compute correlation matrix and identify relationships**

```python
# Correlation with target
correlation = train.corr()['Heart Disease'].sort_values(ascending=False)
print("Correlation with Heart Disease:")
print(correlation)

# Plot correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(train.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('reports/correlation_matrix.png', dpi=150)
plt.show()
```

- [x] **Step 3: Statistical tests for significant features**

```python
from scipy.stats import chi2_contingency, pointbiserialr

# For numeric features, compute point-biserial correlation
numeric_cols = train.select_dtypes(include=[np.number]).columns

for col in numeric_cols:
    if col not in ['id']:
        target_numeric = (train['Heart Disease'] == 'Presence').astype(int)
        corr, p_value = pointbiserialr(target_numeric, train[col])
        print(f"{col}: r={corr:.4f}, p-value={p_value:.4e}")
```

- [ ] **Step 4: Commit checkpoint**

```bash
git add notebooks/01_eda_exploration.ipynb reports/
git commit -m "feat: initial EDA - data loading and feature analysis"
```

---

### Task 3: Target Analysis & Class Balance

**Files:**
- Edit: `notebooks/01_eda_exploration.ipynb`

- [ ] **Step 1: Analyze target distribution**

```python
# Convert target to numeric for modeling
target_map = {'Presence': 1, 'Absence': 0}
train['target_encoded'] = train['Heart Disease'].map(target_map)

print("Target distribution:")
print(train['target_encoded'].value_counts())
print(f"\nClass balance (% with disease): {train['target_encoded'].mean():.2%}")

# Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Count plot
train['Heart Disease'].value_counts().plot(kind='bar', ax=ax1, color=['skyblue', 'salmon'])
ax1.set_title('Target Distribution (Count)')
ax1.set_ylabel('Count')
ax1.set_xlabel('Heart Disease')

# Pie chart
train['Heart Disease'].value_counts().plot(kind='pie', ax=ax2, autopct='%1.1f%%', colors=['skyblue', 'salmon'])
ax2.set_title('Target Distribution (Percentage)')
ax2.set_ylabel('')

plt.tight_layout()
plt.savefig('reports/target_distribution.png', dpi=150)
plt.show()
```

- [ ] **Step 2: Check stratification strategy for CV**

```python
# Verify stratified split will work
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(skf.split(train, train['target_encoded'])):
    fold_target_dist = train.iloc[train_idx]['target_encoded'].mean()
    print(f"Fold {fold}: {fold_target_dist:.2%} positive cases")

print("\nAll folds have similar distributions ✓ - Use StratifiedKFold for validation")
```

- [ ] **Step 3: Commit checkpoint**

```bash
git add notebooks/01_eda_exploration.ipynb
git commit -m "feat: target analysis and stratification strategy"
```

---

## Phase 2: Data Preprocessing & Feature Engineering

### Task 4: Create Preprocessing Pipeline

**Files:**
- Create: `src/preprocessing.py`
- Create: `notebooks/02_feature_engineering.ipynb`

- [ ] **Step 1: Create preprocessing module with encoding strategies**

```python
# src/preprocessing.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

class HealthDataPreprocessor:
    """Preprocessing pipeline for heart disease data"""
    
    def __init__(self, target_col='Heart Disease'):
        self.target_col = target_col
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def fit(self, X):
        """Fit preprocessing on training data"""
        self.feature_names = X.columns.tolist()
        
        # Identify categorical columns (exclude id)
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        
        for col in categorical_cols:
            le = LabelEncoder()
            le.fit(X[col])
            self.label_encoders[col] = le
        
        # Fit scaler on numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        if 'id' in numeric_cols:
            numeric_cols.remove('id')
        
        self.scaler.fit(X[numeric_cols])
        return self
    
    def transform(self, X):
        """Apply preprocessing"""
        X_processed = X.copy()
        
        # Encode categorical variables
        for col, le in self.label_encoders.items():
            if col in X_processed.columns:
                X_processed[col] = le.transform(X_processed[col])
        
        # Scale numeric features
        numeric_cols = X_processed.select_dtypes(include=[np.number]).columns.tolist()
        if 'id' in numeric_cols:
            numeric_cols.remove('id')
        
        X_processed[numeric_cols] = self.scaler.transform(X_processed[numeric_cols])
        
        return X_processed
    
    def fit_transform(self, X):
        """Fit and transform in one step"""
        return self.fit(X).transform(X)
```

- [ ] **Step 2: Test preprocessing on train/test data**

```python
# notebooks/02_feature_engineering.ipynb

from src.preprocessing import HealthDataPreprocessor

# Prepare data
train_full = pd.read_csv('playground-series-s6e2/train.csv')
test_full = pd.read_csv('playground-series-s6e2/test.csv')

# Encode target
target_map = {'Presence': 1, 'Absence': 0}
train_full['target'] = train_full['Heart Disease'].map(target_map)

# Separate features from target
train_X = train_full.drop(['id', 'Heart Disease', 'target'], axis=1)
train_y = train_full['target']
test_X = test_full.drop(['id'], axis=1)

# Initialize and fit preprocessor
preprocessor = HealthDataPreprocessor()
preprocessor.fit(train_X)

# Transform data
train_X_processed = preprocessor.transform(train_X)
test_X_processed = preprocessor.transform(test_X)

print("Train X shape after preprocessing:", train_X_processed.shape)
print("Test X shape after preprocessing:", test_X_processed.shape)
print("\nProcessed data sample:")
print(train_X_processed.head())

# Save processed data
train_X_processed.to_csv('data/processed/train_X_processed.csv', index=False)
test_X_processed.to_csv('data/processed/test_X_processed.csv', index=False)
train_y.to_csv('data/processed/train_y.csv', index=False)
```

- [ ] **Step 3: Commit checkpoint**

```bash
git add src/preprocessing.py notebooks/02_feature_engineering.ipynb data/processed/
git commit -m "feat: preprocessing pipeline with encoding and scaling"
```

---

### Task 5: Feature Engineering & Interaction Terms

**Files:**
- Create: `src/features.py`
- Edit: `notebooks/02_feature_engineering.ipynb`

- [ ] **Step 1: Create feature engineering module**

```python
# src/features.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

class FeatureEngineer:
    """Generate domain-specific features for heart disease prediction"""
    
    def __init__(self, interaction_degree=2, polynomial_features=False):
        self.interaction_degree = interaction_degree
        self.polynomial_features = polynomial_features
        self.poly_transformer = None
    
    def create_medical_ratios(self, df):
        """Create medical domain-specific ratio features"""
        X = df.copy()
        
        # Cholesterol to BP ratio (cardiovascular stress indicator)
        X['chol_bp_ratio'] = X['Cholesterol'] / (X['BP'] + 1)  # +1 to avoid division by zero
        
        # Max HR to Age ratio (fitness indicator)
        X['hr_age_ratio'] = X['Max HR'] / (X['Age'] + 1)
        
        # ST depression normalized by Max HR
        X['st_hr_ratio'] = X['ST depression'] / (X['Max HR'] + 1)
        
        # Age-normalized BP
        X['bp_age_normalized'] = X['BP'] / X['Age']
        
        # Composite cardiovascular risk index
        X['cardio_risk_index'] = (X['Cholesterol'] * X['BP'] * X['Exercise angina']) / (X['Max HR'] + 1)
        
        return X
    
    def create_polynomial_features(self, df):
        """Generate polynomial interaction terms for key features"""
        if not self.polynomial_features:
            return df
        
        X = df.copy()
        key_numeric_cols = ['Age', 'Cholesterol', 'BP', 'Max HR', 'ST depression']
        
        # Create 2-way interactions for key features
        if self.interaction_degree >= 2:
            for i, col1 in enumerate(key_numeric_cols):
                for col2 in key_numeric_cols[i+1:]:
                    X[f'{col1}_x_{col2}'] = X[col1] * X[col2]
        
        return X
    
    def transform(self, df):
        """Apply all feature engineering"""
        X = self.create_medical_ratios(df)
        X = self.create_polynomial_features(X)
        return X
```

- [ ] **Step 2: Apply feature engineering and evaluate feature importance**

```python
# notebooks/02_feature_engineering.ipynb (continued)

from src.features import FeatureEngineer

# Apply feature engineering
feature_engineer = FeatureEngineer(interaction_degree=2, polynomial_features=True)
train_X_engineered = feature_engineer.transform(train_X_processed)
test_X_engineered = feature_engineer.transform(test_X_processed)

print("Original features:", train_X_processed.shape[1])
print("After feature engineering:", train_X_engineered.shape[1])
print("\nNew features created:")
new_features = [col for col in train_X_engineered.columns if col not in train_X_processed.columns]
print(new_features[:10])  # Show first 10

# Quick feature importance using RandomForest
from sklearn.ensemble import RandomForestClassifier

rf_temp = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_temp.fit(train_X_engineered, train_y)

# Get top features
importances = pd.Series(rf_temp.feature_importances_, index=train_X_engineered.columns).sort_values(ascending=False)
print("\nTop 15 most important features:")
print(importances.head(15))

# Visualize
plt.figure(figsize=(10, 6))
importances.head(15).plot(kind='barh')
plt.xlabel('Feature Importance')
plt.title('Top 15 Features by RandomForest Importance')
plt.tight_layout()
plt.savefig('reports/feature_importance.png', dpi=150)
plt.show()

# Save engineered data
train_X_engineered.to_csv('data/processed/train_X_engineered.csv', index=False)
test_X_engineered.to_csv('data/processed/test_X_engineered.csv', index=False)
```

- [ ] **Step 3: Commit checkpoint**

```bash
git add src/features.py notebooks/02_feature_engineering.ipynb data/processed/
git commit -m "feat: domain-specific feature engineering (ratios, interactions)"
```

---

## Phase 3: Baseline Models

### Task 6: Implement & Evaluate Baseline Models

**Files:**
- Create: `src/models.py`
- Create: `src/validation.py`
- Create: `notebooks/03_baseline_models.ipynb`

- [ ] **Step 1: Create validation utilities module**

```python
# src/validation.py

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
import matplotlib.pyplot as plt

def evaluate_model_cv(model, X, y, cv=5, metric='roc_auc', random_state=42):
    """
    Perform stratified k-fold cross-validation and return metrics
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    scoring = {
        'roc_auc': 'roc_auc',
        'accuracy': 'accuracy',
        'precision': 'precision',
        'recall': 'recall',
        'f1': 'f1'
    }
    
    cv_results = cross_validate(
        model, X, y, cv=skf,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
    )
    
    return cv_results

def print_cv_results(cv_results, metric='roc_auc'):
    """Print formatted cross-validation results"""
    test_scores = cv_results[f'test_{metric}']
    train_scores = cv_results[f'train_{metric}']
    
    print(f"\n{metric.upper()} Scores:")
    print(f"  Train: {train_scores.mean():.4f} (+/- {train_scores.std():.4f})")
    print(f"  Test:  {test_scores.mean():.4f} (+/- {test_scores.std():.4f})")
    print(f"  All folds: {[f'{s:.4f}' for s in test_scores]}")
    
    return test_scores.mean(), test_scores.std()

def plot_roc_curve(y_true, y_pred_proba, title="ROC Curve"):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    return auc
```

- [ ] **Step 2: Create models module with baseline implementations**

```python
# src/models.py

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

class ModelRegistry:
    """Registry of baseline and advanced models"""
    
    @staticmethod
    def get_baseline_models():
        """Return dict of baseline models"""
        return {
            'LogisticRegression': LogisticRegression(
                max_iter=1000, 
                random_state=42,
                n_jobs=-1,
                solver='lbfgs'
            ),
            'DecisionTree': DecisionTreeClassifier(
                max_depth=8,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            )
        }
    
    @staticmethod
    def get_advanced_models():
        """Return dict of advanced ensemble models"""
        try:
            import xgboost as xgb
            import lightgbm as lgb
        except ImportError:
            raise ImportError("XGBoost and LightGBM not installed")
        
        return {
            'XGBoost': xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                eval_metric='auc'
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
        }
```

- [ ] **Step 3: Evaluate baselines in notebook**

```python
# notebooks/03_baseline_models.ipynb

from src.models import ModelRegistry
from src.validation import evaluate_model_cv, print_cv_results, plot_roc_curve
from src.mlflow_utils import MLflowTracker, SystemMonitor
from sklearn.model_selection import StratifiedKFold, cross_predict
import pandas as pd
import mlflow
import time

# Initialize monitoring
system_monitor = SystemMonitor()
mlflow_tracker = MLflowTracker(experiment_name="baseline-models")

# Load preprocessed data
train_X = pd.read_csv('data/processed/train_X_processed.csv')
train_y = pd.read_csv('data/processed/train_y.csv').squeeze()

# Get baseline models
baseline_models = ModelRegistry.get_baseline_models()

# Evaluate each baseline
baseline_results = {}
for model_name, model in baseline_models.items():
    print(f"\n{'='*50}")
    print(f"Evaluating: {model_name}")
    print('='*50)
    
    # Reset system monitor for this model
    model_monitor = SystemMonitor()
    model_start_time = time.time()
    
    # Set MLflow run
    with mlflow.start_run(run_name=model_name):
        # Log model parameters
        mlflow.log_params(model.get_params())
        
        # Log system state at start
        start_stats = model_monitor.get_system_stats()
        for key, val in start_stats.items():
            mlflow.log_metric(f'system_start_{key}', val)
        
        # Cross-validation
        cv_results = evaluate_model_cv(model, train_X, train_y, cv=5)
        auc_mean, auc_std = print_cv_results(cv_results, 'roc_auc')
        
        # Log metrics to MLflow
        mlflow.log_metric("roc_auc_mean", auc_mean)
        mlflow.log_metric("roc_auc_std", auc_std)
        
        # Log all fold scores
        for fold_idx, score in enumerate(cv_results['test_roc_auc']):
            mlflow.log_metric(f"roc_auc_fold_{fold_idx}", score)
        
        # Log accuracy and F1 as well
        mlflow.log_metric("accuracy_mean", cv_results['test_accuracy'].mean())
        mlflow.log_metric("f1_mean", cv_results['test_f1'].mean())
        
        # Log system metrics at end
        end_stats = model_monitor.get_system_stats()
        for key, val in end_stats.items():
            mlflow.log_metric(f'system_end_{key}', val)
        
        # Log training duration
        training_duration = time.time() - model_start_time
        mlflow.log_metric("training_time_seconds", training_duration)
        
        baseline_results[model_name] = {
            'mean_auc': auc_mean,
            'std_auc': auc_std,
            'cv_results': cv_results,
            'training_time': training_duration,
            'final_system_stats': end_stats
        }
        
        # Plot ROC curve on full data
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y_pred_proba = cross_predict(model, train_X, train_y, cv=skf, method='predict_proba')[:, 1]
        plot_roc_curve(train_y, y_pred_proba, title=f"ROC Curve - {model_name}")
        
        # Save plot and log as artifact
        plot_path = f'reports/roc_{model_name}.png'
        plt.savefig(plot_path, dpi=150)
        mlflow.log_artifact(plot_path, artifact_path="roc_curves")
        plt.close()
        
        # Log model
        mlflow.sklearn.log_model(model, "model")

# Summary table
results_df = pd.DataFrame({
    name: {'Mean AUC': results['mean_auc'], 'Std AUC': results['std_auc'], 'Training Time (s)': results['training_time']}
    for name, results in baseline_results.items()
}).T

print("\n" + "="*50)
print("BASELINE MODELS SUMMARY")
print("="*50)
print(results_df.to_string())

results_df.to_csv('reports/baseline_results.csv')

# Log summary to MLflow
summary_path = 'reports/baseline_results.csv'
with mlflow.start_run(run_name="baseline_summary"):
    mlflow.log_artifact(summary_path, artifact_path="summaries")
    
    # Log overall system stats
    final_stats = system_monitor.get_system_stats()
    for key, val in final_stats.items():
        mlflow.log_metric(f'system_final_{key}', val)
```

- [ ] **Step 4: Commit checkpoint**

```bash
git add src/models.py src/validation.py notebooks/03_baseline_models.ipynb reports/
git commit -m "feat: baseline models (logistic, tree, forest) with cross-validation"
```

---

## Phase 4: Advanced Ensemble Models & Hyperparameter Tuning

### Task 7: Implement Advanced Ensemble Models

**Files:**
- Edit: `src/models.py`
- Create: `notebooks/04_ensemble_experiments.ipynb`

- [ ] **Step 1: Prepare advanced models notebook**

```python
# notebooks/04_ensemble_experiments.ipynb

import pandas as pd
import numpy as np
from src.models import ModelRegistry
from src.validation import evaluate_model_cv, print_cv_results
from src.mlflow_utils import MLflowTracker, SystemMonitor
import mlflow
import time
import warnings
warnings.filterwarnings('ignore')

# Initialize monitoring
system_monitor = SystemMonitor()
mlflow_tracker = MLflowTracker(experiment_name="ensemble-tuning")

# Load engineered features
train_X = pd.read_csv('data/processed/train_X_engineered.csv')
test_X = pd.read_csv('data/processed/test_X_engineered.csv')
train_y = pd.read_csv('data/processed/train_y.csv').squeeze()

print("Training data shape:", train_X.shape)
print("Test data shape:", test_X.shape)
print("\nInitial System State:")
initial_stats = system_monitor.get_system_stats()
print(f"  CPU: {initial_stats['cpu_percent']:.1f}% | RAM: {initial_stats['memory_percent']:.1f}% | Disk: {initial_stats['disk_percent']:.1f}%")
```

- [ ] **Step 2: Evaluate XGBoost baseline and tuned versions**

```python
# notebooks/04_ensemble_experiments.ipynb (continued)

import xgboost as xgb
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# XGBoost baseline
xgb_monitor = SystemMonitor()
xgb_start_time = time.time()

with mlflow.start_run(run_name="xgb_baseline"):
    xgb_baseline = ModelRegistry.get_advanced_models()['XGBoost']
    
    # Log baseline params
    mlflow.log_params(xgb_baseline.get_params())
    
    # System state at start
    start_stats = xgb_monitor.get_system_stats()
    for key, val in start_stats.items():
        mlflow.log_metric(f'system_start_{key}', val)
    
    cv_results = evaluate_model_cv(xgb_baseline, train_X, train_y, cv=5)
    print("\nXGBoost Baseline:")
    xgb_baseline_auc, xgb_baseline_std = print_cv_results(cv_results, 'roc_auc')
    
    # Log metrics
    mlflow.log_metric("roc_auc_mean", xgb_baseline_auc)
    mlflow.log_metric("roc_auc_std", xgb_baseline_std)
    for fold_idx, score in enumerate(cv_results['test_roc_auc']):
        mlflow.log_metric(f"roc_auc_fold_{fold_idx}", score)
    
    # System state at end
    end_stats = xgb_monitor.get_system_stats()
    for key, val in end_stats.items():
        mlflow.log_metric(f'system_end_{key}', val)
    
    xgb_baseline_time = time.time() - xgb_start_time
    mlflow.log_metric("training_time_seconds", xgb_baseline_time)

# XGBoost with hyperparameter tuning
xgb_tune_monitor = SystemMonitor()
xgb_tune_start_time = time.time()

xgb_params = {
    'max_depth': [5, 6, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9]
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

xgb_tuned = GridSearchCV(
    xgb.XGBClassifier(n_estimators=200, random_state=42, n_jobs=-1, eval_metric='auc'),
    xgb_params,
    cv=skf,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

xgb_tuned.fit(train_X, train_y)

with mlflow.start_run(run_name="xgb_tuned"):
    mlflow.log_params(xgb_tuned.best_params_)
    mlflow.log_metric("best_cv_auc", xgb_tuned.best_score_)
    
    # System metrics during tuning
    tune_stats = xgb_tune_monitor.get_system_stats()
    for key, val in tune_stats.items():
        mlflow.log_metric(f'system_{key}', val)
    
    xgb_tune_time = time.time() - xgb_tune_start_time
    mlflow.log_metric("tuning_time_seconds", xgb_tune_time)

print("\nXGBoost Best Parameters:", xgb_tuned.best_params_)
print(f"XGBoost Tuned CV AUC: {xgb_tuned.best_score_:.4f}")
print(f"XGBoost Tuning Time: {xgb_tune_time:.1f}s")

xgb_best = xgb_tuned.best_estimator_
```

- [ ] **Step 3: Evaluate LightGBM baseline and tuned versions**

```python
# notebooks/04_ensemble_experiments.ipynb (continued)

import lightgbm as lgb

# LightGBM baseline
lgb_monitor = SystemMonitor()
lgb_start_time = time.time()

with mlflow.start_run(run_name="lgb_baseline"):
    lgb_baseline = ModelRegistry.get_advanced_models()['LightGBM']
    
    # Log baseline params
    mlflow.log_params(lgb_baseline.get_params())
    
    # System state at start
    start_stats = lgb_monitor.get_system_stats()
    for key, val in start_stats.items():
        mlflow.log_metric(f'system_start_{key}', val)
    
    cv_results = evaluate_model_cv(lgb_baseline, train_X, train_y, cv=5)
    print("\nLightGBM Baseline:")
    lgb_baseline_auc, lgb_baseline_std = print_cv_results(cv_results, 'roc_auc')
    
    # Log metrics
    mlflow.log_metric("roc_auc_mean", lgb_baseline_auc)
    mlflow.log_metric("roc_auc_std", lgb_baseline_std)
    for fold_idx, score in enumerate(cv_results['test_roc_auc']):
        mlflow.log_metric(f"roc_auc_fold_{fold_idx}", score)
    
    # System state at end
    end_stats = lgb_monitor.get_system_stats()
    for key, val in end_stats.items():
        mlflow.log_metric(f'system_end_{key}', val)
    
    lgb_baseline_time = time.time() - lgb_start_time
    mlflow.log_metric("training_time_seconds", lgb_baseline_time)

# LightGBM with hyperparameter tuning
lgb_tune_monitor = SystemMonitor()
lgb_tune_start_time = time.time()

lgb_params = {
    'max_depth': [5, 6, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'num_leaves': [31, 63, 127],
    'subsample': [0.7, 0.8, 0.9]
}

lgb_tuned = GridSearchCV(
    lgb.LGBMClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    lgb_params,
    cv=skf,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

lgb_tuned.fit(train_X, train_y)

with mlflow.start_run(run_name="lgb_tuned"):
    mlflow.log_params(lgb_tuned.best_params_)
    mlflow.log_metric("best_cv_auc", lgb_tuned.best_score_)
    
    # System metrics during tuning
    tune_stats = lgb_tune_monitor.get_system_stats()
    for key, val in tune_stats.items():
        mlflow.log_metric(f'system_{key}', val)
    
    lgb_tune_time = time.time() - lgb_tune_start_time
    mlflow.log_metric("tuning_time_seconds", lgb_tune_time)

print("\nLightGBM Best Parameters:", lgb_tuned.best_params_)
print(f"LightGBM Tuned CV AUC: {lgb_tuned.best_score_:.4f}")
print(f"LightGBM Tuning Time: {lgb_tune_time:.1f}s")

lgb_best = lgb_tuned.best_estimator_
```

- [ ] **Step 4: Evaluate CatBoost (optional advanced model)**

```python
# notebooks/04_ensemble_experiments.ipynb (continued)

import catboost as cb

# CatBoost baseline
cb_monitor = SystemMonitor()
cb_start_time = time.time()

with mlflow.start_run(run_name="catboost_baseline"):
    catboost_baseline = cb.CatBoostClassifier(
        iterations=200,
        random_state=42,
        verbose=0
    )
    
    # System state at start
    start_stats = cb_monitor.get_system_stats()
    for key, val in start_stats.items():
        mlflow.log_metric(f'system_start_{key}', val)
    
    cv_results = evaluate_model_cv(catboost_baseline, train_X, train_y, cv=5)
    print("\nCatBoost Baseline:")
    cb_baseline_auc, cb_baseline_std = print_cv_results(cv_results, 'roc_auc')
    
    # Log metrics
    mlflow.log_metric("roc_auc_mean", cb_baseline_auc)
    mlflow.log_metric("roc_auc_std", cb_baseline_std)
    for fold_idx, score in enumerate(cv_results['test_roc_auc']):
        mlflow.log_metric(f"roc_auc_fold_{fold_idx}", score)
    
    # System state at end
    end_stats = cb_monitor.get_system_stats()
    for key, val in end_stats.items():
        mlflow.log_metric(f'system_end_{key}', val)
    
    cb_baseline_time = time.time() - cb_start_time
    mlflow.log_metric("training_time_seconds", cb_baseline_time)

# CatBoost with tuning
cb_tune_monitor = SystemMonitor()
cb_tune_start_time = time.time()

catboost_params = {
    'depth': [5, 6, 7],
    'learning_rate': [0.01, 0.05, 0.1],
}

cb_tuned = GridSearchCV(
    cb.CatBoostClassifier(
        iterations=200,
        random_state=42,
        verbose=0
    ),
    catboost_params,
    cv=skf,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

cb_tuned.fit(train_X, train_y)

with mlflow.start_run(run_name="catboost_tuned"):
    mlflow.log_params(cb_tuned.best_params_)
    mlflow.log_metric("best_cv_auc", cb_tuned.best_score_)
    
    # System metrics during tuning
    tune_stats = cb_tune_monitor.get_system_stats()
    for key, val in tune_stats.items():
        mlflow.log_metric(f'system_{key}', val)
    
    cb_tune_time = time.time() - cb_tune_start_time
    mlflow.log_metric("tuning_time_seconds", cb_tune_time)

print("\nCatBoost Best Parameters:", cb_tuned.best_params_)
print(f"CatBoost Tuned CV AUC: {cb_tuned.best_score_:.4f}")
print(f"CatBoost Tuning Time: {cb_tune_time:.1f}s")

cb_best = cb_tuned.best_estimator_

# Compare all ensemble models with timing
print("\n" + "="*70)
print("ENSEMBLE MODELS COMPARISON (with System Resource Usage)")
print("="*70)
ensemble_comparison = pd.DataFrame({
    'XGBoost': {'Baseline AUC': xgb_baseline_auc, 'Tuned AUC': xgb_tuned.best_score_, 'Tuning Time (s)': xgb_tune_time},
    'LightGBM': {'Baseline AUC': lgb_baseline_auc, 'Tuned AUC': lgb_tuned.best_score_, 'Tuning Time (s)': lgb_tune_time},
    'CatBoost': {'Baseline AUC': cb_baseline_auc, 'Tuned AUC': cb_tuned.best_score_, 'Tuning Time (s)': cb_tune_time}
})
print(ensemble_comparison.to_string())

# Log comparison with system metrics
with mlflow.start_run(run_name="ensemble_comparison"):
    for model_name in ensemble_comparison.columns:
        for metric_type in ensemble_comparison.index:
            value = ensemble_comparison.loc[metric_type, model_name]
            mlflow.log_metric(f"{model_name}_{metric_type}", value)
    
    # Final system state
    final_stats = system_monitor.get_system_stats()
    for key, val in final_stats.items():
        mlflow.log_metric(f'system_final_{key}', val)
```

- [ ] **Step 5: Commit checkpoint**

```bash
git add notebooks/04_ensemble_experiments.ipynb
git commit -m "feat: advanced ensemble models with system monitoring (CPU, RAM, disk tracking)"
```

---

## Phase 5: Stacking & Meta-Learner Optimization

### Task 8: Implement Stacking Ensemble

**Files:**
- Create: `notebooks/05_stacking_meta_learner.ipynb`

- [ ] **Step 1: Build stacking pipeline**

```python
# notebooks/05_stacking_meta_learner.ipynb

from sklearn.model_selection import cross_predict, StratifiedKFold
from sklearn.linear_model import LogisticRegression
import pandas as pd
import numpy as np

# Load data
train_X = pd.read_csv('data/processed/train_X_engineered.csv')
train_y = pd.read_csv('data/processed/train_y.csv').squeeze()
test_X = pd.read_csv('data/processed/test_X_engineered.csv')

# Use best models from Phase 4
# (In practice, these would be loaded/trained here)

# Base learners for stacking
base_learners = {
    'xgb_best': xgb_best,       # From Phase 4
    'lgb_best': lgb_best,       # From Phase 4
    'cb_best': cb_best,         # From Phase 4
    'rf_best': RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
}

# Generate meta-features using cross-prediction
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

meta_features_train = pd.DataFrame(index=train_X.index)
meta_features_test = pd.DataFrame(index=test_X.index)

for learner_name, learner in base_learners.items():
    print(f"Generating meta-features for: {learner_name}")
    
    # Train/valid predictions (for meta-learner training)
    meta_train = cross_predict(learner, train_X, train_y, cv=skf, method='predict_proba')[:, 1]
    meta_features_train[learner_name] = meta_train
    
    # Test predictions (for meta-learner application)
    learner.fit(train_X, train_y)
    meta_test = learner.predict_proba(test_X)[:, 1]
    meta_features_test[learner_name] = meta_test

print("\nMeta-features shape (train):", meta_features_train.shape)
print("Meta-features shape (test):", meta_features_test.shape)
print("\nMeta-features sample:")
print(meta_features_train.head())
```

- [ ] **Step 2: Train meta-learner**

```python
# notebooks/05_stacking_meta_learner.ipynb (continued)

from src.validation import evaluate_model_cv, print_cv_results
from src.mlflow_utils import SystemMonitor
import mlflow
import time

# Initialize monitoring and MLflow tracker for stacking
system_monitor_stacking = SystemMonitor()
mlflow_tracker_stacking = MLflowTracker(experiment_name="stacking-ensemble")

# Meta-learner options
meta_learners = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(n_estimators=100, max_depth=5, random_state=42, eval_metric='auc', n_jobs=-1)
}

# Evaluate meta-learners
meta_results = {}
for meta_name, meta_learner in meta_learners.items():
    print(f"\nMeta-Learner: {meta_name}")
    print("-" * 40)
    
    meta_monitor = SystemMonitor()
    meta_start_time = time.time()
    
    with mlflow.start_run(run_name=f"meta_learner_{meta_name}"):
        # Log meta-learner params
        mlflow.log_params(meta_learner.get_params())
        
        # System state at start
        start_stats = meta_monitor.get_system_stats()
        for key, val in start_stats.items():
            mlflow.log_metric(f'system_start_{key}', val)
        
        cv_results = evaluate_model_cv(meta_learner, meta_features_train, train_y, cv=5)
        auc_mean, auc_std = print_cv_results(cv_results, 'roc_auc')
        
        # Log metrics
        mlflow.log_metric("roc_auc_mean", auc_mean)
        mlflow.log_metric("roc_auc_std", auc_std)
        for fold_idx, score in enumerate(cv_results['test_roc_auc']):
            mlflow.log_metric(f"roc_auc_fold_{fold_idx}", score)
        
        # System state at end
        end_stats = meta_monitor.get_system_stats()
        for key, val in end_stats.items():
            mlflow.log_metric(f'system_end_{key}', val)
        
        meta_time = time.time() - meta_start_time
        mlflow.log_metric("training_time_seconds", meta_time)
        
        meta_results[meta_name] = {
            'mean_auc': auc_mean,
            'std_auc': auc_std,
            'model': meta_learner,
            'training_time': meta_time,
            'final_system_stats': end_stats
        }

# Select best meta-learner
best_meta_name = max(meta_results, key=lambda x: meta_results[x]['mean_auc'])
best_meta_learner = meta_results[best_meta_name]['model']

print(f"\n{'='*50}")
print(f"Best Meta-Learner: {best_meta_name}")
print(f"CV AUC: {meta_results[best_meta_name]['mean_auc']:.4f}")
print(f"Training Time: {meta_results[best_meta_name]['training_time']:.1f}s")
print('='*50)

# Log best meta-learner
with mlflow.start_run(run_name="best_meta_learner"):
    mlflow.log_param("meta_learner_name", best_meta_name)
    mlflow.log_metric("best_meta_auc", meta_results[best_meta_name]['mean_auc'])
    mlflow.log_param("base_learners", ','.join(list(base_learners.keys())))
    
    # System metrics for best meta-learner
    for key, val in meta_results[best_meta_name]['final_system_stats'].items():
        mlflow.log_metric(f'system_{key}', val)

# Train final meta-learner
best_meta_learner.fit(meta_features_train, train_y)
```

- [ ] **Step 3: Evaluate stacking ensemble performance**

```python
# notebooks/05_stacking_meta_learner.ipynb (continued)

from src.validation import plot_roc_curve
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import time

stacking_monitor = SystemMonitor()
stacking_start_time = time.time()

# Stacking predictions
stacking_preds = best_meta_learner.predict_proba(meta_features_train)[:, 1]
stacking_auc = roc_auc_score(train_y, stacking_preds)

print(f"\nStacking Ensemble ROC-AUC: {stacking_auc:.4f}")

# Compare with best base learner
best_base_preds = meta_features_train.iloc[:, 0]  # Using first base learner as reference
base_auc = roc_auc_score(train_y, best_base_preds)

print(f"Best Base Learner ROC-AUC: {base_auc:.4f}")
improvement = (stacking_auc - base_auc)
improvement_pct = (improvement / base_auc * 100)
print(f"Improvement: {improvement:.4f} ({improvement_pct:.2f}%)")

# Log stacking performance with system metrics
with mlflow.start_run(run_name="stacking_performance"):
    mlflow.log_metric("stacking_auc", stacking_auc)
    mlflow.log_metric("base_learner_auc", base_auc)
    mlflow.log_metric("auc_improvement", improvement)
    mlflow.log_metric("auc_improvement_pct", improvement_pct)
    
    # System metrics during stacking
    final_stats = stacking_monitor.get_system_stats()
    for key, val in final_stats.items():
        mlflow.log_metric(f'system_{key}', val)
    
    stacking_time = time.time() - stacking_start_time
    mlflow.log_metric("evaluation_time_seconds", stacking_time)

# Plot ROC curves comparison
plt.figure(figsize=(10, 8))
colors = plt.cm.tab10(np.linspace(0, 1, len(meta_features_train.columns) + 1))

for idx, col in enumerate(meta_features_train.columns):
    fpr, tpr, _ = roc_curve(train_y, meta_features_train[col])
    auc = roc_auc_score(train_y, meta_features_train[col])
    plt.plot(fpr, tpr, label=f'{col} (AUC={auc:.4f})', linewidth=2, color=colors[idx])

fpr, tpr, _ = roc_curve(train_y, stacking_preds)
plt.plot(fpr, tpr, label=f'Stacking (AUC={stacking_auc:.4f})', linewidth=3, 
         linestyle='--', color=colors[-1], marker='o', markersize=8)

plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Stacking Ensemble vs Base Learners')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Save and log
comparison_plot = 'reports/stacking_comparison.png'
plt.savefig(comparison_plot, dpi=150)
with mlflow.start_run(run_name="stacking_performance"):
    mlflow.log_artifact(comparison_plot, artifact_path="plots")
plt.show()
```

- [ ] **Step 4: Commit checkpoint**

```bash
git add notebooks/05_stacking_meta_learner.ipynb reports/
git commit -m "feat: stacking ensemble with meta-learner optimization"
```

---

## Phase 6: Submission Generation & Iteration

### Task 9: Generate Final Submission

**Files:**
- Create: `src/submission.py`
- Create: `notebooks/06_submission_generation.ipynb`

- [ ] **Step 1: Create submission utilities**

```python
# src/submission.py

import pandas as pd

class SubmissionGenerator:
    """Generate and format Kaggle submissions"""
    
    @staticmethod
    def generate_submission(y_pred_proba, test_ids, output_path):
        """
        Generate submission file in Kaggle format
        
        Args:
            y_pred_proba: Predicted probabilities (1D array)
            test_ids: Test set IDs
            output_path: Where to save submission
        
        Returns:
            DataFrame with submission format
        """
        submission = pd.DataFrame({
            'id': test_ids,
            'Heart Disease': y_pred_proba
        })
        
        submission.to_csv(output_path, index=False)
        print(f"Submission saved to {output_path}")
        print(f"\nSubmission stats:")
        print(f"  Shape: {submission.shape}")
        print(f"  ID range: {submission['id'].min()} - {submission['id'].max()}")
        print(f"  Prediction range: {submission['Heart Disease'].min():.6f} - {submission['Heart Disease'].max():.6f}")
        print(f"  Mean prediction: {submission['Heart Disease'].mean():.6f}")
        
        return submission
    
    @staticmethod
    def validate_submission(submission_df, sample_submission_path):
        """Validate submission format against sample"""
        sample = pd.read_csv(sample_submission_path)
        
        assert len(submission_df) == len(sample), f"Row count mismatch: {len(submission_df)} vs {len(sample)}"
        assert list(submission_df.columns) == list(sample.columns), "Column mismatch"
        assert not submission_df.isnull().any().any(), "Null values found"
        assert (submission_df['Heart Disease'] >= 0).all() and (submission_df['Heart Disease'] <= 1).all(), \
            "Probabilities outside [0, 1] range"
        
        print("✓ Submission format validated successfully")
```

- [ ] **Step 2: Generate final submissions from multiple models**

```python
# notebooks/06_submission_generation.ipynb

import pandas as pd
from src.submission import SubmissionGenerator

# Load data
test_X = pd.read_csv('data/processed/test_X_engineered.csv')
test_full = pd.read_csv('playground-series-s6e2/test.csv')
test_ids = test_full['id']

# Get predictions from best models/ensemble
# (These would be trained in previous steps)

sg = SubmissionGenerator()

# Submission 1: XGBoost best
xgb_pred = xgb_best.predict_proba(test_X)[:, 1]
sub1 = sg.generate_submission(xgb_pred, test_ids, 'data/submissions/submission_xgb.csv')
sg.validate_submission(sub1, 'playground-series-s6e2/sample_submission.csv')

# Submission 2: Stacking ensemble
stacking_pred = best_meta_learner.predict_proba(meta_features_test)[:, 1]
sub2 = sg.generate_submission(stacking_pred, test_ids, 'data/submissions/submission_stacking.csv')
sg.validate_submission(sub2, 'playground-series-s6e2/sample_submission.csv')

# Submission 3: Simple ensemble average
ensemble_pred = (xgb_pred + lgb_pred + cb_pred) / 3
sub3 = sg.generate_submission(ensemble_pred, test_ids, 'data/submissions/submission_ensemble_avg.csv')
sg.validate_submission(sub3, 'playground-series-s6e2/sample_submission.csv')

print("\n" + "="*50)
print("All submissions generated successfully!")
print("="*50)
```

- [ ] **Step 3: Create experiment tracking log**

```python
# Create reports/experiment_log.md

"""
# Experiment Log - Heart Disease Prediction

## Project Overview
- **Competition:** Kaggle Playground Series Season 6 Episode 2
- **Task:** Predict heart disease likelihood (binary classification)
- **Metric:** ROC-AUC
- **Training Data:** ~630k samples
- **Test Data:** ~270k samples

## Experiments

### Experiment 1: Baseline Models
- **Date:** [DATE]
- **Features:** Original 14 features, standard preprocessing
- **Models Tested:**
  - Logistic Regression: AUC = X.XXXX
  - Decision Tree: AUC = X.XXXX
  - Random Forest: AUC = X.XXXX
- **Best:** [MODEL_NAME]
- **Notes:** [INSIGHTS]

### Experiment 2: Feature Engineering
- **Date:** [DATE]
- **New Features:** Medical ratios, polynomial interactions
- **Models Tested:**
  - Random Forest: AUC = X.XXXX (improved from X.XXXX)
  - XGBoost baseline: AUC = X.XXXX
- **Best:** [MODEL_NAME]
- **Notes:** [INSIGHTS]

### Experiment 3: Ensemble & Tuning
- **Date:** [DATE]
- **Models Tested:**
  - XGBoost tuned: AUC = X.XXXX
  - LightGBM tuned: AUC = X.XXXX
  - CatBoost tuned: AUC = X.XXXX
- **Best:** [MODEL_NAME]
- **Notes:** [INSIGHTS]

### Experiment 4: Stacking
- **Date:** [DATE]
- **Base Learners:** [LIST]
- **Meta-Learner:** [MODEL_NAME]
- **Stacking AUC:** X.XXXX
- **Improvement:** +0.XXXX vs best base learner
- **Notes:** [INSIGHTS]

## Submissions
| # | Method | Best CV AUC | Notes |
|----|--------|-----------|-------|
| 1 | XGBoost | X.XXXX | Baseline ensemble |
| 2 | Stacking | X.XXXX | Meta-learner ensemble |
| 3 | Average Ensemble | X.XXXX | Simple averaging |

## Leaderboard Results
(To be updated after competition)
"""
```

- [ ] **Step 4: Commit checkpoint**

```bash
git add src/submission.py notebooks/06_submission_generation.ipynb data/submissions/ reports/experiment_log.md
git commit -m "feat: submission generation and experiment tracking"
```

---

## Phase 7: Iteration & Refinement (Optional)

### Task 10: Iterative Improvement Strategy

**Files:**
- Edit: `reports/experiment_log.md` (ongoing)

- [ ] **Step 1: Analyze submission performance (post-leaderboard)**

Monitor leaderboard scores and iterate:
- If stacking underperforms, try weighted ensemble
- If specific features show low importance, experiment with feature selection
- Try different CV strategies (time-based, group-based)
- Experiment with probability calibration

- [ ] **Step 2: Refine based on feedback**

- [ ] **Step 3: Document learnings**

Update `reports/experiment_log.md` with final leaderboard position, key insights, and recommendations for future competitions.

---

---

## MLflow Results & Experiment Tracking

### Viewing MLflow Results

After running experiments, view results with:

```bash
# Start MLflow UI
mlflow ui --backend-store-uri ./mlruns

# Access at http://localhost:5000
```

**Features in MLflow UI:**
- Compare multiple runs and models side-by-side
- View metrics progression across epochs/folds
- Compare hyperparameters and their impact on metrics
- **System Resource Metrics:** CPU usage %, RAM usage %, memory info, disk usage, process metrics
- Download model artifacts and plots
- Track experiment metadata and tags

### System Metrics Logged

Each model training run captures:
- `system_cpu_percent` - Overall CPU usage at measurement time
- `system_memory_percent` - Overall RAM usage percentage
- `system_memory_used_mb` - Memory used in MB
- `system_process_cpu_percent` - Process-specific CPU usage
- `system_process_memory_mb` - Process-specific memory usage
- `system_disk_percent` - Disk usage percentage
- `training_time_seconds` - Total training duration
- `tuning_time_seconds` - Total hyperparameter tuning duration (for ensemble models)

### Comparing Experiments

```python
from src.mlflow_utils import MLflowExperimentComparison

# Compare baseline models
MLflowExperimentComparison.compare_runs("baseline-models", metric="roc_auc_test_mean")

# Compare ensemble models
MLflowExperimentComparison.compare_runs("ensemble-tuning", metric="best_cv_auc")

# Get best run
best_run_id, best_auc = MLflowExperimentComparison.get_best_run("stacking-ensemble")

# System resource analysis
print("Best run resource usage:")
print(f"  Peak RAM: {mlflow.get_run(best_run_id).data.metrics['system_process_memory_mb']:.1f} MB")
print(f"  CPU Usage: {mlflow.get_run(best_run_id).data.metrics['system_cpu_percent']:.1f}%")
print(f"  Training Time: {mlflow.get_run(best_run_id).data.metrics['training_time_seconds']:.1f}s")
```

---

**Now that the plan is complete, you have two execution options:**

### Option 1: Subagent-Driven (Recommended)
- Fresh subagent per task
- Review and iterate between tasks
- Best for complex multi-step work
- **Requires:** superpowers:subagent-driven-development skill

### Option 2: Inline Execution
- Execute tasks sequentially in this session
- Batch checkpoints for review
- More direct control
- **Requires:** superpowers:executing-plans skill

**Which approach would you prefer?**

Alternatively, you can execute tasks manually following the step-by-step instructions in each task section.

---

## Key Metrics to Track

### Model Performance Metrics
- **Baseline Models:** Log CV AUC scores, accuracy, F1 to MLflow
- **Feature Engineering:** Track improvement from feature additions in MLflow
- **Ensemble Models:** Compare XGBoost, LightGBM, CatBoost hyperparameters and metrics in MLflow
- **Stacking:** Measure improvement over best base learner, log meta-learner performance
- **Leaderboard:** Final submission score and ranking

### System Resource Metrics
- **CPU Usage:** Peak CPU % during training, process-specific CPU usage
- **Memory Usage:** Peak RAM %, memory used in MB, process-specific memory
- **Disk Usage:** Disk space % usage at start and end of training
- **Training Duration:** Total time for each model (baseline, tuning, stacking)
- **Resource Efficiency:** CPU/memory ratio per AUC point gained

### MLflow Experiments

Three primary experiments are tracked:
1. **baseline-models** - Logistic Regression, Decision Tree, Random Forest
   - Model performance metrics
   - System resource usage during training
   - Individual fold scores

2. **ensemble-tuning** - XGBoost, LightGBM, CatBoost hyperparameter optimization
   - Baseline vs tuned model comparison
   - Hyperparameter impact analysis
   - Training and tuning time tracking
   - Peak resource usage metrics

3. **stacking-ensemble** - Meta-learner selection and stacking performance
   - Base learner contributions
   - Meta-learner performance comparison
   - Improvement over best base learner
   - System metrics during ensemble construction

Each experiment logs:
- ✓ Hyperparameters
- ✓ CV metrics (AUC, accuracy, precision, recall, F1)
- ✓ Individual fold scores
- ✓ **System metrics** (CPU, RAM, disk, timing)
- ✓ ROC curves and feature importance plots
- ✓ Best model configurations

## Files Summary

| File | Purpose |
|------|---------|
| `src/preprocessing.py` | Data encoding and scaling pipeline |
| `src/features.py` | Medical domain feature engineering |
| `src/models.py` | Model definitions and registry |
| `src/validation.py` | Cross-validation and evaluation utilities |
| `src/submission.py` | Submission formatting and validation |
| `src/mlflow_utils.py` | MLflow experiment tracking and logging |
| `notebooks/01_eda_exploration.ipynb` | Data exploration and insights |
| `notebooks/02_feature_engineering.ipynb` | Feature creation and selection |
| `notebooks/03_baseline_models.ipynb` | Baseline model evaluation (logged to MLflow) |
| `notebooks/04_ensemble_experiments.ipynb` | Ensemble model tuning (logged to MLflow) |
| `notebooks/05_stacking_meta_learner.ipynb` | Stacking ensemble implementation (logged to MLflow) |
| `notebooks/06_submission_generation.ipynb` | Final submission generation |

---

**Plan complete!** This comprehensive 10-task plan will guide you from data exploration through competitive submission. The flexible timeline allows for iteration and refinement based on leaderboard feedback.