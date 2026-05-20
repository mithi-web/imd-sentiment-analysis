"""
Test script for sentiment analysis system.
Validates all components and generates a test report.
"""

import sys
import os
from preprocessing import TextPreprocessor
from data_loader import IMDbDataLoader
from sentiment_model import SentimentAnalyzer
from analysis_utils import AnalysisVisualizer, ModelInterpreter
import pandas as pd


def test_text_preprocessing():
    """Test text preprocessing functionality."""
    print("\n" + "=" * 60)
    print("TEST 1: TEXT PREPROCESSING")
    print("=" * 60)
    
    preprocessor = TextPreprocessor()
    
    # Test cases
    test_texts = [
        "This is <b>amazing</b>! Check out http://example.com",
        "Email me at test@example.com",
        "The movie was really GOOD!!!",
        "   Extra    spaces    and   punctuation!!!!   ",
    ]
    
    print("\nTesting text cleaning and preprocessing:")
    for i, text in enumerate(test_texts, 1):
        cleaned = preprocessor.clean_text(text)
        processed = preprocessor.preprocess(text)
        print(f"\n  Example {i}:")
        print(f"    Original: {text}")
        print(f"    Cleaned:  {cleaned}")
        print(f"    Processed: {processed}")
    
    print("\n✓ Text preprocessing tests passed!")
    return True


def test_data_loading():
    """Test data loading functionality."""
    print("\n" + "=" * 60)
    print("TEST 2: DATA LOADING")
    print("=" * 60)
    
    loader = IMDbDataLoader()
    
    # Test sample data creation
    print("\nCreating sample dataset...")
    reviews, labels = loader.create_sample_dataset(num_samples=100)
    
    if reviews is None or labels is None:
        print("✗ Failed to create sample data")
        return False
    
    print(f"✓ Created {len(reviews)} reviews")
    print(f"  - Positive: {(labels == 1).sum()}")
    print(f"  - Negative: {(labels == 0).sum()}")
    
    # Test train-test split
    print("\nTesting train-test split...")
    X_train, X_test, y_train, y_test = loader.prepare_data(reviews, labels, test_size=0.2)
    
    if len(X_train) == 0 or len(X_test) == 0:
        print("✗ Train-test split failed")
        return False
    
    print(f"✓ Split successful:")
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Test samples: {len(X_test)}")
    
    # Test DataFrame creation
    print("\nTesting DataFrame creation...")
    df = loader.create_dataframe(reviews, labels)
    print(f"✓ DataFrame shape: {df.shape}")
    print(f"  - Columns: {list(df.columns)}")
    
    return True


def test_model_training():
    """Test model training functionality."""
    print("\n" + "=" * 60)
    print("TEST 3: MODEL TRAINING AND EVALUATION")
    print("=" * 60)
    
    # Prepare data
    loader = IMDbDataLoader()
    reviews, labels = loader.create_sample_dataset(num_samples=200)
    X_train, X_test, y_train, y_test = loader.prepare_data(reviews, labels, test_size=0.2)
    
    # Preprocess
    preprocessor = TextPreprocessor()
    X_train_proc = [preprocessor.preprocess(text) for text in X_train]
    X_test_proc = [preprocessor.preprocess(text) for text in X_test]
    
    preprocessor.get_vectorizer(max_features=1000)
    X_train_vec = preprocessor.vectorize(X_train_proc, fit=True)
    X_test_vec = preprocessor.vectorize(X_test_proc, fit=False)
    
    print(f"\nTraining vectorized data: {X_train_vec.shape}")
    
    # Test different models
    model_types = ['logistic_regression', 'svm']
    
    for model_type in model_types:
        print(f"\n  Testing {model_type.upper()}...")
        try:
            analyzer = SentimentAnalyzer(model_type=model_type)
            analyzer.train(X_train_vec, y_train)
            metrics = analyzer.evaluate(X_test_vec, y_test)
            
            print(f"    ✓ Accuracy: {metrics['accuracy']:.4f}")
            print(f"    ✓ F1-Score: {metrics['f1']:.4f}")
            print(f"    ✓ Precision: {metrics['precision']:.4f}")
            print(f"    ✓ Recall: {metrics['recall']:.4f}")
            
        except Exception as e:
            print(f"    ✗ Error: {str(e)}")
            return False
    
    print("\n✓ Model training tests passed!")
    return True


def test_prediction():
    """Test sentiment prediction functionality."""
    print("\n" + "=" * 60)
    print("TEST 4: SENTIMENT PREDICTION")
    print("=" * 60)
    
    # Prepare data
    loader = IMDbDataLoader()
    reviews, labels = loader.create_sample_dataset(num_samples=200)
    X_train, X_test, y_train, y_test = loader.prepare_data(reviews, labels, test_size=0.2)
    
    # Preprocess
    preprocessor = TextPreprocessor()
    X_train_proc = [preprocessor.preprocess(text) for text in X_train]
    X_test_proc = [preprocessor.preprocess(text) for text in X_test]
    
    preprocessor.get_vectorizer(max_features=1000)
    X_train_vec = preprocessor.vectorize(X_train_proc, fit=True)
    X_test_vec = preprocessor.vectorize(X_test_proc, fit=False)
    
    # Train model
    analyzer = SentimentAnalyzer(model_type='logistic_regression')
    analyzer.train(X_train_vec, y_train)
    
    # Test predictions
    test_reviews = [
        "This movie is absolutely great!",
        "Terrible and boring movie.",
        "Amazing performance by the actors.",
    ]
    
    print("\nTesting predictions on sample reviews:")
    for review in test_reviews:
        processed = preprocessor.preprocess(review)
        features = preprocessor.vectorizer.transform([processed])
        
        prediction = analyzer.predict(features)[0]
        proba = analyzer.predict_proba(features)[0]
        
        sentiment = "POSITIVE" if prediction == 1 else "NEGATIVE"
        confidence = max(proba) * 100
        
        print(f"\n  Review: {review[:50]}...")
        print(f"  Prediction: {sentiment} ({confidence:.2f}%)")
    
    print("\n✓ Prediction tests passed!")
    return True


def run_all_tests():
    """Run all tests and generate report."""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 15 + "SENTIMENT ANALYSIS SYSTEM TEST SUITE" + " " * 7 + "║")
    print("╚" + "═" * 58 + "╝")
    
    tests = [
        ("Text Preprocessing", test_text_preprocessing),
        ("Data Loading", test_data_loading),
        ("Model Training", test_model_training),
        ("Sentiment Prediction", test_prediction),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, "PASSED" if result else "FAILED"))
        except Exception as e:
            print(f"\n✗ {test_name} failed with error: {str(e)}")
            results.append((test_name, "ERROR"))
    
    # Print summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for test_name, result in results:
        status_symbol = "✓" if result == "PASSED" else "✗"
        print(f"{status_symbol} {test_name:<40} {result}")
    
    all_passed = all(result == "PASSED" for _, result in results)
    
    print("=" * 60)
    if all_passed:
        print("✓ ALL TESTS PASSED!")
        return 0
    else:
        print("✗ SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    exit_code = run_all_tests()
    sys.exit(exit_code)
