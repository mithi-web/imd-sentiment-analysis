"""
Advanced utilities for visualization and analysis.
Includes model interpretation and result visualization functions.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix


class AnalysisVisualizer:
    """Visualization utilities for sentiment analysis results."""
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, save_path=None):
        """
        Plot confusion matrix for model predictions.
        
        Args:
            y_true (array): True labels
            y_pred (array): Predicted labels
            save_path (str): Path to save the figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_roc_curve(fpr, tpr, roc_auc, save_path=None):
        """
        Plot ROC curve for binary classification.
        
        Args:
            fpr (array): False positive rates
            tpr (array): True positive rates
            roc_auc (float): ROC AUC score
            save_path (str): Path to save the figure
        """
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC Curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_metrics_comparison(metrics_list, model_names, save_path=None):
        """
        Compare metrics across multiple models.
        
        Args:
            metrics_list (list): List of metric dictionaries
            model_names (list): Names of models
            save_path (str): Path to save the figure
        """
        metrics_df = pd.DataFrame({
            'Model': model_names,
            'Accuracy': [m['accuracy'] for m in metrics_list],
            'Precision': [m['precision'] for m in metrics_list],
            'Recall': [m['recall'] for m in metrics_list],
            'F1-Score': [m['f1'] for m in metrics_list]
        })
        
        fig, ax = plt.subplots(figsize=(10, 6))
        metrics_df.set_index('Model')[['Accuracy', 'Precision', 'Recall', 'F1-Score']].plot(
            kind='bar', ax=ax, width=0.8
        )
        plt.title('Model Performance Comparison')
        plt.ylabel('Score')
        plt.xlabel('Model')
        plt.legend(loc='lower right')
        plt.xticks(rotation=45, ha='right')
        plt.ylim([0.7, 1.0])
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_sentiment_distribution(labels, label_map=None, save_path=None):
        """
        Plot distribution of sentiment labels in dataset.
        
        Args:
            labels (array): Array of sentiment labels
            label_map (dict): Mapping of numeric labels to names
            save_path (str): Path to save the figure
        """
        if label_map is None:
            label_map = {0: 'Negative', 1: 'Positive'}
        
        unique, counts = np.unique(labels, return_counts=True)
        label_names = [label_map.get(l, f'Class {l}') for l in unique]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ['#FF6B6B', '#4ECDC4']
        wedges, texts, autotexts = ax.pie(counts, labels=label_names, autopct='%1.1f%%',
                                           colors=colors, startangle=90)
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        plt.title('Sentiment Distribution in Dataset')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_confidence_distribution(confidences, save_path=None):
        """
        Plot distribution of prediction confidence scores.
        
        Args:
            confidences (array): Array of confidence scores (0-100)
            save_path (str): Path to save the figure
        """
        plt.figure(figsize=(10, 6))
        plt.hist(confidences, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        plt.xlabel('Confidence Score (%)')
        plt.ylabel('Frequency')
        plt.title('Distribution of Prediction Confidence')
        plt.axvline(np.mean(confidences), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(confidences):.2f}%')
        plt.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


class ModelInterpreter:
    """Utilities for interpreting model decisions."""
    
    @staticmethod
    def get_top_features(vectorizer, feature_importance, top_n=20):
        """
        Get top important features from the model.
        
        Args:
            vectorizer: TfidfVectorizer or similar
            feature_importance (array): Feature importance scores
            top_n (int): Number of top features to return
            
        Returns:
            DataFrame: Top features with importance scores
        """
        feature_names = vectorizer.get_feature_names_out()
        
        # Get indices of top features
        top_indices = np.argsort(feature_importance)[-top_n:][::-1]
        
        top_features = pd.DataFrame({
            'Feature': feature_names[top_indices],
            'Importance': feature_importance[top_indices]
        })
        
        return top_features
    
    @staticmethod
    def explain_prediction(review_text, vectorizer, feature_importance, top_n=10):
        """
        Explain why a review was classified as positive/negative.
        
        Args:
            review_text (str): The review text
            vectorizer: TfidfVectorizer used for vectorization
            feature_importance (array): Model feature importance
            top_n (int): Number of important features to show
            
        Returns:
            dict: Explanation with top contributing features
        """
        # Vectorize the review
        features = vectorizer.transform([review_text])
        feature_matrix = features.toarray()[0]
        
        # Get feature names
        feature_names = vectorizer.get_feature_names_out()
        
        # Find features present in the review with high importance
        present_features = []
        for idx in np.where(feature_matrix > 0)[0]:
            present_features.append({
                'feature': feature_names[idx],
                'tfidf_score': feature_matrix[idx],
                'importance': feature_importance[idx] if idx < len(feature_importance) else 0
            })
        
        # Sort by importance
        present_features.sort(key=lambda x: abs(x['importance']), reverse=True)
        
        return {
            'review': review_text,
            'top_features': present_features[:top_n],
            'num_features': len(present_features)
        }
    
    @staticmethod
    def compare_reviews(positive_reviews, negative_reviews, vectorizer):
        """
        Compare word usage between positive and negative reviews.
        
        Args:
            positive_reviews (list): Positive review texts
            negative_reviews (list): Negative review texts
            vectorizer: TfidfVectorizer instance
            
        Returns:
            DataFrame: Word frequency comparison
        """
        # Vectorize both sets
        pos_vectors = vectorizer.transform(positive_reviews).toarray().mean(axis=0)
        neg_vectors = vectorizer.transform(negative_reviews).toarray().mean(axis=0)
        
        # Get feature names
        feature_names = vectorizer.get_feature_names_out()
        
        # Create comparison dataframe
        comparison = pd.DataFrame({
            'Feature': feature_names,
            'Positive_Avg': pos_vectors,
            'Negative_Avg': neg_vectors,
            'Difference': pos_vectors - neg_vectors
        })
        
        # Sort by difference
        comparison = comparison.sort_values('Difference', ascending=False)
        
        return comparison
