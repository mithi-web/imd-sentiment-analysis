"""
Sentiment Analysis Model module.
Contains model training, evaluation, and prediction functionality.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import numpy as np
import pickle
import os


class SentimentAnalyzer:
    """Sentiment analysis model using machine learning."""
    
    def __init__(self, model_type='logistic_regression'):
        """
        Initialize the sentiment analyzer with specified model.
        
        Args:
            model_type (str): Type of model to use
                - 'logistic_regression': Logistic Regression
                - 'random_forest': Random Forest Classifier
                - 'gradient_boosting': Gradient Boosting Classifier
                - 'svm': Support Vector Machine
        """
        self.model_type = model_type
        self.model = None
        self.vectorizer = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the selected model."""
        if self.model_type == 'logistic_regression':
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42,
                n_jobs=-1,
                class_weight='balanced'
            )
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
                class_weight='balanced'
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                random_state=42
            )
        elif self.model_type == 'svm':
            self.model = LinearSVC(
                random_state=42,
                class_weight='balanced',
                dual=False,
                max_iter=2000
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train, y_train):
        """
        Train the sentiment analysis model.
        
        Args:
            X_train (array-like): Training features (TF-IDF vectors)
            y_train (array-like): Training labels (0 or 1)
            
        Returns:
            self: Fitted model
        """
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        """
        Predict sentiment for given features.
        
        Args:
            X (array-like): Features to predict on
            
        Returns:
            array: Predicted labels (0 or 1)
        """
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get probability estimates for predictions.
        
        Args:
            X (array-like): Features to predict on
            
        Returns:
            array: Probability estimates for each class
        """
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            # For SVM, use decision_function
            decision = self.model.decision_function(X)
            probabilities = 1 / (1 + np.exp(-decision))
            return np.column_stack([1 - probabilities, probabilities])
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance on test data.
        
        Args:
            X_test (array-like): Test features
            y_test (array-like): Test labels
            
        Returns:
            dict: Dictionary with evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred)
        }
        
        # Add ROC-AUC if model supports probability estimates
        if hasattr(self.model, 'predict_proba') or self.model_type == 'svm':
            y_proba = self.predict_proba(X_test)[:, 1]
            metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
            metrics['roc_curve'] = roc_curve(y_test, y_proba)
        
        return metrics
    
    def save(self, filepath):
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """
        Load a previously trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
        """
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {filepath}")
        return self
    
    def get_feature_importance(self, feature_names=None, top_n=20):
        """
        Get feature importance for tree-based models.
        
        Args:
            feature_names (list): Names of features
            top_n (int): Number of top features to return
            
        Returns:
            dict or None: Feature importance if available
        """
        if not hasattr(self.model, 'feature_importances_'):
            return None
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        result = {}
        for i, idx in enumerate(indices):
            feature_name = feature_names[idx] if feature_names else f"Feature {idx}"
            result[feature_name] = importances[idx]
        
        return result
