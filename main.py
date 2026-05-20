"""
Main sentiment analysis application.
Orchestrates data loading, preprocessing, model training, and evaluation.
"""

import sys
import os
import time
from preprocessing import TextPreprocessor
from data_loader import IMDbDataLoader
from sentiment_model import SentimentAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd


class SentimentAnalysisApp:
    """Main application for sentiment analysis."""
    
    def __init__(self, model_type='logistic_regression'):
        """
        Initialize the sentiment analysis application.
        
        Args:
            model_type (str): Type of ML model to use
        """
        self.preprocessor = TextPreprocessor()
        self.data_loader = IMDbDataLoader()
        self.analyzer = SentimentAnalyzer(model_type=model_type)
        self.results = None
    
    def load_data(self, use_sample=True, num_samples=1000):
        """
        Load dataset for training and testing.
        
        Args:
            use_sample (bool): Whether to use synthetic sample data
            num_samples (int): Number of samples if using sample data
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print("=" * 50)
        print("LOADING DATA")
        print("=" * 50)
        
        if use_sample:
            print(f"Loading sample dataset with {num_samples} reviews...")
            reviews, labels = self.data_loader.create_sample_dataset(num_samples)
        else:
            print("Loading IMDb dataset from local directory...")
            reviews, labels = self.data_loader.load_local_imdb('data/reviews')
            if reviews is None:
                print("Error: Could not load local data. Using sample instead.")
                reviews, labels = self.data_loader.create_sample_dataset(num_samples)
        
        X_train, X_test, y_train, y_test = self.data_loader.prepare_data(
            reviews, labels, test_size=0.2
        )
        
        print(f"✓ Loaded {len(reviews)} reviews")
        print(f"  - Training set: {len(X_train)} reviews")
        print(f"  - Test set: {len(X_test)} reviews")
        print(f"  - Positive samples: {(labels == 1).sum()}")
        print(f"  - Negative samples: {(labels == 0).sum()}")
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_data(self, X_train, X_test):
        """
        Preprocess text data.
        
        Args:
            X_train (list): Training reviews
            X_test (list): Test reviews
            
        Returns:
            tuple: (X_train_vec, X_test_vec, vectorizer)
        """
        print("\n" + "=" * 50)
        print("PREPROCESSING DATA")
        print("=" * 50)
        
        print("Preprocessing training data...")
        X_train_processed = [self.preprocessor.preprocess(text) for text in X_train]
        
        print("Vectorizing with TF-IDF...")
        self.preprocessor.get_vectorizer(max_features=5000, ngram_range=(1, 2))
        X_train_vec = self.preprocessor.vectorize(X_train_processed, fit=True)
        
        print("Preprocessing test data...")
        X_test_processed = [self.preprocessor.preprocess(text) for text in X_test]
        X_test_vec = self.preprocessor.vectorize(X_test_processed, fit=False)
        
        print(f"✓ Vectorization complete")
        print(f"  - Feature dimension: {X_train_vec.shape[1]}")
        print(f"  - Training vectors shape: {X_train_vec.shape}")
        print(f"  - Test vectors shape: {X_test_vec.shape}")
        
        return X_train_vec, X_test_vec
    
    def train_model(self, X_train, y_train):
        """
        Train the sentiment analysis model.
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        print("\n" + "=" * 50)
        print("TRAINING MODEL")
        print("=" * 50)
        
        print(f"Training {self.analyzer.model_type.upper()} model...")
        start_time = time.time()
        
        self.analyzer.train(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        print(f"✓ Model trained successfully in {elapsed_time:.2f} seconds")
    
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate the model on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
        """
        print("\n" + "=" * 50)
        print("EVALUATING MODEL")
        print("=" * 50)
        
        metrics = self.analyzer.evaluate(X_test, y_test)
        self.results = metrics
        
        print(f"✓ Model Evaluation Results")
        print(f"  - Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  - Precision: {metrics['precision']:.4f}")
        print(f"  - Recall:    {metrics['recall']:.4f}")
        print(f"  - F1-Score:  {metrics['f1']:.4f}")
        
        if 'roc_auc' in metrics:
            print(f"  - ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        print(f"\nClassification Report:")
        print(metrics['classification_report'])
        
        return metrics
    
    def predict_sentiment(self, review_text):
        """
        Predict sentiment for a single review.
        
        Args:
            review_text (str): Review text to classify
            
        Returns:
            dict: Prediction results with confidence
        """
        # Preprocess the review
        processed = self.preprocessor.preprocess(review_text)
        
        # Vectorize
        features = self.preprocessor.vectorizer.transform([processed])
        
        # Predict
        prediction = self.analyzer.predict(features)[0]
        
        # Get probability
        proba = self.analyzer.predict_proba(features)[0]
        confidence = max(proba) * 100
        
        sentiment = 'POSITIVE' if prediction == 1 else 'NEGATIVE'
        
        return {
            'review': review_text,
            'sentiment': sentiment,
            'confidence': confidence,
            'probabilities': {'negative': proba[0]*100, 'positive': proba[1]*100}
        }
    
    def run_pipeline(self, use_sample=True, num_samples=1000):
        """
        Run the complete sentiment analysis pipeline.
        
        Args:
            use_sample (bool): Whether to use sample data
            num_samples (int): Number of samples
        """
        # Load data
        X_train, X_test, y_train, y_test = self.load_data(use_sample, num_samples)
        
        # Preprocess
        X_train_vec, X_test_vec = self.preprocess_data(X_train, X_test)
        
        # Train model
        self.train_model(X_train_vec, y_train)
        
        # Evaluate
        self.evaluate_model(X_test_vec, y_test)
        
        # Test with sample reviews
        self.test_predictions()
    
    def test_predictions(self):
        """Test predictions on sample reviews."""
        print("\n" + "=" * 50)
        print("TESTING PREDICTIONS")
        print("=" * 50)
        
        test_reviews = [
            "This movie was absolutely fantastic! I loved every minute of it.",
            "Terrible film. Complete waste of time. Very disappointed.",
            "Outstanding performances and excellent directing. Highly recommended!",
            "Boring and badly written. Could not finish watching it.",
            "A masterpiece! One of the best movies I've seen in years.",
        ]
        
        for review in test_reviews:
            result = self.predict_sentiment(review)
            print(f"\nReview: {result['review'][:60]}...")
            print(f"Sentiment: {result['sentiment']} ({result['confidence']:.2f}% confidence)")
            print(f"  - Negative: {result['probabilities']['negative']:.2f}%")
            print(f"  - Positive: {result['probabilities']['positive']:.2f}%")


def main():
    """Main entry point for the sentiment analysis application."""
    print("\n")
    print("╔" + "═" * 48 + "╗")
    print("║" + " " * 10 + "IMDB SENTIMENT ANALYSIS SYSTEM" + " " * 8 + "║")
    print("╚" + "═" * 48 + "╝")
    
    # Initialize and run the application
    app = SentimentAnalysisApp(model_type='logistic_regression')
    
    try:
        # Run the full pipeline with sample data
        app.run_pipeline(use_sample=True, num_samples=1000)
        
        print("\n" + "=" * 50)
        print("✓ SENTIMENT ANALYSIS COMPLETE")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
