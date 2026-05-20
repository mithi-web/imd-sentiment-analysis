#!/usr/bin/env python
"""
Command-line interface for sentiment analysis.
Provides easy-to-use CLI commands for sentiment prediction and analysis.
"""

import argparse
import sys
import json
from pathlib import Path
from preprocessing import TextPreprocessor
from data_loader import IMDbDataLoader
from sentiment_model import SentimentAnalyzer


class SentimentCLI:
    """Command-line interface for sentiment analysis."""
    
    def __init__(self):
        """Initialize the CLI."""
        self.preprocessor = TextPreprocessor()
        self.analyzer = None
        self.vectorizer_loaded = False
    
    def predict_single(self, text, model_path=None):
        """
        Predict sentiment for a single review.
        
        Args:
            text (str): Review text
            model_path (str): Path to saved model
        """
        if model_path:
            self.analyzer = SentimentAnalyzer()
            self.analyzer.load(model_path)
        else:
            # Use sample model (would need to be trained first)
            print("Warning: Using untrained model. Please train first or provide model path.")
            return
        
        # Preprocess
        processed = self.preprocessor.preprocess(text)
        
        # Predict
        X = self.preprocessor.vectorizer.transform([processed])
        prediction = self.analyzer.predict(X)[0]
        proba = self.analyzer.predict_proba(X)[0]
        
        sentiment = 'POSITIVE' if prediction == 1 else 'NEGATIVE'
        confidence = max(proba) * 100
        
        print(f"\nReview: {text}")
        print(f"Sentiment: {sentiment}")
        print(f"Confidence: {confidence:.2f}%")
        print(f"Breakdown: Negative={proba[0]*100:.2f}%, Positive={proba[1]*100:.2f}%")
    
    def predict_batch(self, input_file, output_file=None, model_path=None):
        """
        Predict sentiment for multiple reviews from a file.
        
        Args:
            input_file (str): Path to input file with reviews (one per line)
            output_file (str): Path to save results (optional)
            model_path (str): Path to saved model
        """
        if model_path:
            self.analyzer = SentimentAnalyzer()
            self.analyzer.load(model_path)
        
        # Read reviews
        with open(input_file, 'r', encoding='utf-8') as f:
            reviews = [line.strip() for line in f if line.strip()]
        
        print(f"Processing {len(reviews)} reviews...")
        
        results = []
        for i, review in enumerate(reviews, 1):
            # Preprocess
            processed = self.preprocessor.preprocess(review)
            
            # Predict
            X = self.preprocessor.vectorizer.transform([processed])
            prediction = self.analyzer.predict(X)[0]
            proba = self.analyzer.predict_proba(X)[0]
            
            sentiment = 'POSITIVE' if prediction == 1 else 'NEGATIVE'
            confidence = max(proba) * 100
            
            result = {
                'review': review,
                'sentiment': sentiment,
                'confidence': confidence,
                'negative_prob': float(proba[0]) * 100,
                'positive_prob': float(proba[1]) * 100
            }
            results.append(result)
            
            if i % 10 == 0:
                print(f"  Processed {i}/{len(reviews)} reviews...")
        
        # Save results if output file specified
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)
            print(f"✓ Results saved to {output_file}")
        else:
            # Print summary
            positive_count = sum(1 for r in results if r['sentiment'] == 'POSITIVE')
            negative_count = len(results) - positive_count
            avg_confidence = sum(r['confidence'] for r in results) / len(results)
            
            print(f"\n✓ Processing complete!")
            print(f"  - Positive reviews: {positive_count} ({positive_count/len(results)*100:.1f}%)")
            print(f"  - Negative reviews: {negative_count} ({negative_count/len(results)*100:.1f}%)")
            print(f"  - Average confidence: {avg_confidence:.2f}%")
            
            # Show sample results
            print("\nSample Results (first 5):")
            for result in results[:5]:
                print(f"  {result['review'][:60]:<60} -> {result['sentiment']} ({result['confidence']:.1f}%)")
    
    def train_model(self, reviews_file, labels_file, model_type='logistic_regression'):
        """
        Train a new model from reviews and labels.
        
        Args:
            reviews_file (str): Path to file with reviews (one per line)
            labels_file (str): Path to file with labels (0 or 1, one per line)
            model_type (str): Type of model to train
        """
        # Read reviews and labels
        with open(reviews_file, 'r', encoding='utf-8') as f:
            reviews = [line.strip() for line in f if line.strip()]
        
        with open(labels_file, 'r') as f:
            labels = [int(line.strip()) for line in f if line.strip()]
        
        if len(reviews) != len(labels):
            print(f"Error: Number of reviews ({len(reviews)}) != number of labels ({len(labels)})")
            return
        
        print(f"Training {model_type} on {len(reviews)} reviews...")
        
        # Preprocess
        print("Preprocessing...")
        processed = [self.preprocessor.preprocess(r) for r in reviews]
        
        # Vectorize
        print("Vectorizing...")
        self.preprocessor.get_vectorizer()
        X = self.preprocessor.vectorize(processed, fit=True)
        
        # Train
        print(f"Training {model_type}...")
        self.analyzer = SentimentAnalyzer(model_type=model_type)
        self.analyzer.train(X, labels)
        
        print(f"✓ Model trained successfully!")
        print(f"  - Model type: {model_type}")
        print(f"  - Training samples: {len(reviews)}")
        print(f"  - Features: {X.shape[1]}")
    
    def evaluate_model(self, test_file, labels_file, model_path):
        """
        Evaluate a model on test data.
        
        Args:
            test_file (str): Path to test reviews
            labels_file (str): Path to test labels
            model_path (str): Path to saved model
        """
        # Load model
        self.analyzer = SentimentAnalyzer()
        self.analyzer.load(model_path)
        
        # Read data
        with open(test_file, 'r', encoding='utf-8') as f:
            reviews = [line.strip() for line in f if line.strip()]
        
        with open(labels_file, 'r') as f:
            labels = [int(line.strip()) for line in f if line.strip()]
        
        # Preprocess and vectorize
        processed = [self.preprocessor.preprocess(r) for r in reviews]
        X = self.preprocessor.vectorizer.transform(processed)
        
        # Evaluate
        metrics = self.analyzer.evaluate(X, labels)
        
        print(f"\n✓ Model Evaluation Results:")
        print(f"  - Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  - Precision: {metrics['precision']:.4f}")
        print(f"  - Recall:    {metrics['recall']:.4f}")
        print(f"  - F1-Score:  {metrics['f1']:.4f}")
        if 'roc_auc' in metrics:
            print(f"  - ROC-AUC:   {metrics['roc_auc']:.4f}")


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description='Sentiment Analysis CLI - Classify IMDb reviews as positive or negative'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Predict single review
    predict_parser = subparsers.add_parser('predict', help='Predict sentiment for a single review')
    predict_parser.add_argument('text', type=str, help='Review text to classify')
    predict_parser.add_argument('--model', type=str, help='Path to saved model')
    
    # Batch prediction
    batch_parser = subparsers.add_parser('batch', help='Predict sentiment for multiple reviews')
    batch_parser.add_argument('input', type=str, help='Input file with reviews (one per line)')
    batch_parser.add_argument('--output', type=str, help='Output file to save results')
    batch_parser.add_argument('--model', type=str, help='Path to saved model')
    
    # Train model
    train_parser = subparsers.add_parser('train', help='Train a new sentiment model')
    train_parser.add_argument('reviews', type=str, help='File with training reviews')
    train_parser.add_argument('labels', type=str, help='File with labels (0=neg, 1=pos)')
    train_parser.add_argument('--model-type', default='logistic_regression',
                             choices=['logistic_regression', 'random_forest', 'gradient_boosting', 'svm'],
                             help='Type of model to train')
    
    # Evaluate model
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model on test data')
    eval_parser.add_argument('test_file', type=str, help='File with test reviews')
    eval_parser.add_argument('labels_file', type=str, help='File with test labels')
    eval_parser.add_argument('--model', type=str, required=True, help='Path to saved model')
    
    args = parser.parse_args()
    
    cli = SentimentCLI()
    
    try:
        if args.command == 'predict':
            cli.predict_single(args.text, args.model)
        elif args.command == 'batch':
            cli.predict_batch(args.input, args.output, args.model)
        elif args.command == 'train':
            cli.train_model(args.reviews, args.labels, args.model_type)
        elif args.command == 'evaluate':
            cli.evaluate_model(args.test_file, args.labels_file, args.model)
        else:
            parser.print_help()
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == '__main__':
    main()
