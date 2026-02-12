"""
Machine Learning Models Module for Mental Health Risk Prediction
Handles model training, evaluation, and feature importance analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
import warnings
warnings.filterwarnings('ignore')

from .config import (
    RANDOM_STATE, TEST_SIZE, CV_FOLDS,
    TARGET_CURRENT_DISORDER, TARGET_SOUGHT_TREATMENT
)


import joblib
import os

class MentalHealthModel:
    """
    Handles ML model training and evaluation for mental health prediction
    """
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.feature_importances = {}
        self.scaler = StandardScaler()
        self.model_dir = "outputs/models"
        os.makedirs(self.model_dir, exist_ok=True)

    def save_model(self, model, filename):
        """Save trained model to disk"""
        path = os.path.join(self.model_dir, filename)
        joblib.dump(model, path)
        return path

    def load_model(self, filename):
        """Load model from disk"""
        path = os.path.join(self.model_dir, filename)
        if os.path.exists(path):
            return joblib.load(path)
        return None

    def train_custom_model(self, model_type: str, params: Dict[str, Any], X: pd.DataFrame, y: pd.Series):
        """Train a specific model with custom parameters"""
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(X, y)
        if np.isnan(X_train).sum() > 0:
            X_train = np.nan_to_num(X_train)
        
        # Instantiate model
        if model_type == 'Random Forest':
            model = RandomForestClassifier(random_state=RANDOM_STATE, class_weight='balanced', **params)
        elif model_type == 'Gradient Boosting':
            model = GradientBoostingClassifier(random_state=RANDOM_STATE, **params)
        elif model_type == 'Logistic Regression':
            model = LogisticRegression(random_state=RANDOM_STATE, class_weight='balanced', **params)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Metrics
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        return model, results
        
    def _get_models(self) -> Dict[str, Any]:
        """Get dictionary of models to evaluate"""
        return {
            'Logistic Regression': LogisticRegression(
                random_state=RANDOM_STATE, 
                max_iter=1000,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100, 
                random_state=RANDOM_STATE,
                class_weight='balanced',
                max_depth=10
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100, 
                random_state=RANDOM_STATE,
                max_depth=5
            ),
            'Decision Tree': DecisionTreeClassifier(
                random_state=RANDOM_STATE,
                class_weight='balanced',
                max_depth=10
            )
        }
    
    def prepare_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for modeling with train/test split and scaling
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Handle any remaining missing values
        X = X.fillna(X.median())
        
        # Convert target to binary if needed
        y = y.round().astype(int)
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train.values, y_test.values
    
    def train_and_evaluate(self, X: pd.DataFrame, y: pd.Series, 
                          target_name: str) -> Dict[str, Any]:
        """
        Train multiple models and evaluate performance
        
        Args:
            X: Feature DataFrame
            y: Target Series
            target_name: Name of the target variable
            
        Returns:
            Dictionary with evaluation results
        """
        print("\n" + "="*60)
        print(f"Training Models for: {target_name[:50]}...")
        print("="*60)
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(X, y)
        print(f"DEBUG: X_train shape: {X_train.shape}")
        print(f"DEBUG: NaNs in X_train: {np.isnan(X_train).sum()}")
        print(f"DEBUG: Infs in X_train: {np.isinf(X_train).sum()}")
        if np.isnan(X_train).sum() > 0:
            print("DEBUG: NaNs detected! Replacing with 0...")
            X_train = np.nan_to_num(X_train)

        
        results = {}
        models = self._get_models()
        
        best_f1 = 0
        best_model_name = None
        best_model = None
        
        for name, model in models.items():
            print(f"\n  Training {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # Cross-validation F1
            cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1_weighted')
            cv_f1_mean = cv_scores.mean()
            cv_f1_std = cv_scores.std()
            
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'cv_f1_mean': cv_f1_mean,
                'cv_f1_std': cv_f1_std
            }
            
            print(f"    Accuracy: {accuracy:.4f}")
            print(f"    F1 Score: {f1:.4f}")
            print(f"    CV F1: {cv_f1_mean:.4f} (+/- {cv_f1_std:.4f})")
            
            # Track best model
            if f1 > best_f1:
                best_f1 = f1
                best_model_name = name
                best_model = model
        
        # Store best model
        self.models[target_name] = {
            'model': best_model,
            'name': best_model_name,
            'f1_score': best_f1
        }
        
        # Get feature importances from best model
        feature_importance = self._get_feature_importance(best_model, X.columns.tolist())
        self.feature_importances[target_name] = feature_importance
        
        self.results[target_name] = {
            'all_models': results,
            'best_model': best_model_name,
            'best_f1': best_f1,
            'feature_importance': feature_importance
        }
        
        print(f"\n  Best Model: {best_model_name} (F1: {best_f1:.4f})")
        
        return self.results[target_name]
    
    def _get_feature_importance(self, model: Any, feature_names: List[str]) -> List[Tuple[str, float]]:
        """
        Extract feature importances from a trained model
        
        Args:
            model: Trained sklearn model
            feature_names: List of feature names
            
        Returns:
            List of tuples (feature_name, importance) sorted by importance
        """
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_).flatten()
        else:
            return [(name, 0.0) for name in feature_names]
        
        # Combine with names and sort
        importance_pairs = list(zip(feature_names, importances))
        importance_pairs.sort(key=lambda x: x[1], reverse=True)
        
        return importance_pairs
    
    def train_model_1(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train Model 1: Current presence of mental health condition
        
        Args:
            X: Feature DataFrame with top 10 correlated features
            y: Target Series
            
        Returns:
            Evaluation results
        """
        return self.train_and_evaluate(X, y, TARGET_CURRENT_DISORDER)
    
    def train_model_2(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train Model 2: Likelihood of seeking professional treatment
        
        Args:
            X: Feature DataFrame with top 10 correlated features
            y: Target Series
            
        Returns:
            Evaluation results
        """
        return self.train_and_evaluate(X, y, TARGET_SOUGHT_TREATMENT)
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get summary of all trained models
        
        Returns:
            Dictionary with model summaries
        """
        summary = {}
        for target, result in self.results.items():
            summary[target] = {
                'best_model': result['best_model'],
                'f1_score': result['best_f1'],
                'top_features': result['feature_importance'][:5]
            }
        return summary
    
    def get_f1_scores(self) -> Dict[str, float]:
        """
        Get F1 scores for all models
        
        Returns:
            Dictionary mapping target names to F1 scores
        """
        return {target: result['best_f1'] for target, result in self.results.items()}
    
    def print_classification_report(self, target_name: str, X: pd.DataFrame, y: pd.Series):
        """Print detailed classification report for a model"""
        if target_name not in self.models:
            print(f"Model for '{target_name}' not trained yet")
            return
        
        model_info = self.models[target_name]
        model = model_info['model']
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(X, y)
        y_pred = model.predict(X_test)
        
        print(f"\n{'='*60}")
        print(f"Classification Report: {target_name[:50]}...")
        print(f"Model: {model_info['name']}")
        print("="*60)
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
