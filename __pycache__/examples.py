"""
Advanced example script demonstrating advanced features.
Shows model comparison, visualization, and detailed analysis.
"""

from main import SentimentAnalysisApp
from sentiment_model import SentimentAnalyzer
from preprocessing import TextPreprocessor
from data_loader import IMDbDataLoader
from analysis_utils import AnalysisVisualizer, ModelInterpreter
import pandas as pd


def example_model_comparison():
    """
    Example: Compare performance across multiple models.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 1: MODEL COMPARISON")
    print("=" * 60)
    
    # Load and prepare data
    loader = IMDbDataLoader()
    reviews, labels = loader.create_sample_dataset(num_samples=500)
    X_train, X_test, y_train, y_test = loader.prepare_data(reviews, labels)
    
    # Preprocess
    preprocessor = TextPreprocessor()
    X_train_proc = [preprocessor.preprocess(text) for text in X_train]
    X_test_proc = [preprocessor.preprocess(text) for text in X_test]
    
    preprocessor.get_vectorizer(max_features=3000)
    X_train_vec = preprocessor.vectorize(X_train_proc, fit=True)
    X_test_vec = preprocessor.vectorize(X_test_proc, fit=False)
    
    # Compare models
    models = ['logistic_regression', 'random_forest', 'svm']
    results = {}
    
    print("\nTraining and evaluating models...")
    for model_type in models:
        print(f"\n  {model_type.upper()}:")
        
        analyzer = SentimentAnalyzer(model_type=model_type)
        analyzer.train(X_train_vec, y_train)
        metrics = analyzer.evaluate(X_test_vec, y_test)
        
        results[model_type] = metrics
        
        print(f"    Accuracy:  {metrics['accuracy']:.4f}")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall:    {metrics['recall']:.4f}")
        print(f"    F1-Score:  {metrics['f1']:.4f}")
    
    # Find best model
    best_model = max(results.keys(), key=lambda x: results[x]['f1'])
    print(f"\n✓ Best Model: {best_model.upper()} with F1-Score: {results[best_model]['f1']:.4f}")


def example_custom_predictions():
    """
    Example: Make predictions on custom reviews.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 2: CUSTOM REVIEW PREDICTIONS")
    print("=" * 60)
    
    # Initialize and train
    app = SentimentAnalysisApp(model_type='logistic_regression')
    X_train, X_test, y_train, y_test = app.load_data(use_sample=True, num_samples=300)
    X_train_vec, X_test_vec = app.preprocess_data(X_train, X_test)
    app.train_model(X_train_vec, y_train)
    
    # Custom reviews
    custom_reviews = [
        "I absolutely loved this movie! Brilliant acting and amazing storyline.",
        "Worst film I've ever watched. Total garbage and waste of money.",
        "It was okay, nothing special but not terrible either.",
        "Masterpiece! A true work of art. Must watch for everyone.",
        "Could not even finish watching it. Painfully boring.",
    ]
    
    print("\nPredicting sentiments for custom reviews:")
    
    for review in custom_reviews:
        result = app.predict_sentiment(review)
        print(f"\n  Review: {review[:60]}...")
        print(f"  ├─ Sentiment: {result['sentiment']}")
        print(f"  ├─ Confidence: {result['confidence']:.2f}%")
        print(f"  └─ Probabilities:")
        print(f"     - Negative: {result['probabilities']['negative']:.2f}%")
        print(f"     - Positive: {result['probabilities']['positive']:.2f}%")


def example_batch_predictions():
    """
    Example: Batch predict sentiments for multiple reviews.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 3: BATCH PREDICTIONS")
    print("=" * 60)
    
    # Initialize and train
    loader = IMDbDataLoader()
    reviews, labels = loader.create_sample_dataset(num_samples=400)
    X_train, X_test, y_train, y_test = loader.prepare_data(reviews, labels)
    
    preprocessor = TextPreprocessor()
    X_train_proc = [preprocessor.preprocess(text) for text in X_train]
    X_test_proc = [preprocessor.preprocess(text) for text in X_test]
    
    preprocessor.get_vectorizer()
    X_train_vec = preprocessor.vectorize(X_train_proc, fit=True)
    X_test_vec = preprocessor.vectorize(X_test_proc, fit=False)
    
    analyzer = SentimentAnalyzer(model_type='logistic_regression')
    analyzer.train(X_train_vec, y_train)
    
    # Batch predictions
    print("\nProcessing batch predictions on test set...")
    predictions = analyzer.predict(X_test_vec)
    probabilities = analyzer.predict_proba(X_test_vec)
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'Review': X_test[:20],
        'Actual': y_test[:20],
        'Predicted': predictions[:20],
        'Negative_Prob': probabilities[:20, 0] * 100,
        'Positive_Prob': probabilities[:20, 1] * 100,
        'Correct': (y_test[:20] == predictions[:20]).astype(int)
    })
    
    print("\n✓ Sample of predictions (First 20):")
    print(results_df.to_string(index=False))
    
    accuracy = results_df['Correct'].mean()
    print(f"\n  Accuracy on batch: {accuracy:.4f}")


def example_feature_analysis():
    """
    Example: Analyze important features in the model.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 4: FEATURE ANALYSIS")
    print("=" * 60)
    
    # Initialize
    loader = IMDbDataLoader()
    reviews, labels = loader.create_sample_dataset(num_samples=400)
    X_train, X_test, y_train, y_test = loader.prepare_data(reviews, labels)
    
    preprocessor = TextPreprocessor()
    X_train_proc = [preprocessor.preprocess(text) for text in X_train]
    X_test_proc = [preprocessor.preprocess(text) for text in X_test]
    
    preprocessor.get_vectorizer(max_features=2000)
    X_train_vec = preprocessor.vectorize(X_train_proc, fit=True)
    X_test_vec = preprocessor.vectorize(X_test_proc, fit=False)
    
    # Train random forest (has feature importance)
    analyzer = SentimentAnalyzer(model_type='random_forest')
    analyzer.train(X_train_vec, y_train)
    
    # Get feature importance
    print("\nAnalyzing feature importance...")
    feature_importance = analyzer.model.feature_importances_
    feature_names = preprocessor.vectorizer.get_feature_names_out()
    
    # Get top features
    top_n = 20
    top_indices = feature_importance.argsort()[-top_n:][::-1]
    
    print(f"\n✓ Top {top_n} Important Features:")
    print(f"\n{'Rank':<5} {'Feature':<20} {'Importance':<12}")
    print("-" * 40)
    
    for rank, idx in enumerate(top_indices, 1):
        feature = feature_names[idx]
        importance = feature_importance[idx]
        print(f"{rank:<5} {feature:<20} {importance:.6f}")


def example_error_analysis():
    """
    Example: Analyze misclassified reviews.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 5: ERROR ANALYSIS")
    print("=" * 60)
    
    # Initialize
    loader = IMDbDataLoader()
    reviews, labels = loader.create_sample_dataset(num_samples=400)
    X_train, X_test, y_train, y_test = loader.prepare_data(reviews, labels)
    
    preprocessor = TextPreprocessor()
    X_train_proc = [preprocessor.preprocess(text) for text in X_train]
    X_test_proc = [preprocessor.preprocess(text) for text in X_test]
    
    preprocessor.get_vectorizer()
    X_train_vec = preprocessor.vectorize(X_train_proc, fit=True)
    X_test_vec = preprocessor.vectorize(X_test_proc, fit=False)
    
    analyzer = SentimentAnalyzer(model_type='logistic_regression')
    analyzer.train(X_train_vec, y_train)
    
    predictions = analyzer.predict(X_test_vec)
    
    # Find errors
    errors = y_test != predictions
    error_indices = [i for i, e in enumerate(errors) if e]
    
    print(f"\nFound {len(error_indices)} misclassified reviews out of {len(y_test)}")
    print(f"Error Rate: {len(error_indices) / len(y_test) * 100:.2f}%")
    
    if error_indices:
        print("\n✓ Sample Misclassified Reviews:")
        for i, error_idx in enumerate(error_indices[:5], 1):
            true_label = 'POSITIVE' if y_test[error_idx] == 1 else 'NEGATIVE'
            pred_label = 'POSITIVE' if predictions[error_idx] == 1 else 'NEGATIVE'
            
            print(f"\n  {i}. Review: {X_test[error_idx][:60]}...")
            print(f"     Actual: {true_label}, Predicted: {pred_label}")


def example_sentiment_statistics():
    """
    Example: Calculate statistics about sentiment distribution.
    """
    print("\n" + "=" * 60)
    print("EXAMPLE 6: SENTIMENT STATISTICS")
    print("=" * 60)
    
    loader = IMDbDataLoader()
    reviews, labels = loader.create_sample_dataset(num_samples=1000)
    
    df = loader.create_dataframe(reviews, labels)
    
    print("\n✓ Sentiment Distribution Statistics:")
    print(f"\n  Total Reviews: {len(df)}")
    print(f"  Positive Reviews: {(df['sentiment'] == 1).sum()} ({(df['sentiment'] == 1).sum()/len(df)*100:.1f}%)")
    print(f"  Negative Reviews: {(df['sentiment'] == 0).sum()} ({(df['sentiment'] == 0).sum()/len(df)*100:.1f}%)")
    
    print(f"\n  Average Review Length: {df['review'].str.len().mean():.0f} characters")
    print(f"  Min Review Length: {df['review'].str.len().min()} characters")
    print(f"  Max Review Length: {df['review'].str.len().max()} characters")


def run_all_examples():
    """Run all example demonstrations."""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 12 + "SENTIMENT ANALYSIS ADVANCED EXAMPLES" + " " * 11 + "║")
    print("╚" + "═" * 58 + "╝")
    
    examples = [
        ("Model Comparison", example_model_comparison),
        ("Custom Predictions", example_custom_predictions),
        ("Batch Predictions", example_batch_predictions),
        ("Feature Analysis", example_feature_analysis),
        ("Error Analysis", example_error_analysis),
        ("Sentiment Statistics", example_sentiment_statistics),
    ]
    
    for example_name, example_func in examples:
        try:
            example_func()
        except Exception as e:
            print(f"\n✗ {example_name} example failed: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("✓ ALL EXAMPLES COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    run_all_examples()
