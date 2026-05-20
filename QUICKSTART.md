# IMDb Sentiment Analysis System - Quick Start Guide

## 📚 Table of Contents
1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Basic Usage](#basic-usage)
4. [Advanced Usage](#advanced-usage)
5. [Troubleshooting](#troubleshooting)

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone or Download the Project
```bash
cd "Sentiment Analysis"
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
python test_sentiment.py
```

You should see all tests pass with green checkmarks ✓

---

## Quick Start

### Run the Complete System

```bash
python main.py
```

This will:
1. ✓ Load 1000 sample movie reviews
2. ✓ Preprocess and vectorize the text
3. ✓ Train a Logistic Regression model
4. ✓ Evaluate on test data
5. ✓ Make predictions on sample reviews

**Output Example:**
```
Sentiment: POSITIVE (92.34% confidence)
  - Negative: 7.66%
  - Positive: 92.34%
```

---

## Basic Usage

### 1. Classify a Single Review

```python
from main import SentimentAnalysisApp

# Initialize app
app = SentimentAnalysisApp(model_type='logistic_regression')

# Load and train (quick demo with small dataset)
X_train, X_test, y_train, y_test = app.load_data(use_sample=True, num_samples=200)
X_train_vec, X_test_vec = app.preprocess_data(X_train, X_test)
app.train_model(X_train_vec, y_train)

# Predict sentiment
result = app.predict_sentiment("This movie was absolutely amazing!")
print(f"Sentiment: {result['sentiment']}")
print(f"Confidence: {result['confidence']:.2f}%")
```

**Output:**
```
Sentiment: POSITIVE
Confidence: 87.45%
```

### 2. Train with Your Own Data

```python
from preprocessing import TextPreprocessor
from sentiment_model import SentimentAnalyzer

# Your reviews and labels (1=positive, 0=negative)
reviews = ["Great movie!", "Terrible film", "Amazing!"]
labels = [1, 0, 1]

# Preprocess
preprocessor = TextPreprocessor()
processed = [preprocessor.preprocess(r) for r in reviews]

# Vectorize
preprocessor.get_vectorizer()
X = preprocessor.vectorize(processed, fit=True)

# Train
analyzer = SentimentAnalyzer(model_type='logistic_regression')
analyzer.train(X, labels)

# Predict
new_review = "I loved this film!"
processed_new = preprocessor.preprocess(new_review)
X_new = preprocessor.vectorizer.transform([processed_new])
prediction = analyzer.predict(X_new)[0]

print("Positive" if prediction == 1 else "Negative")
```

### 3. Compare Different Models

```python
from main import SentimentAnalysisApp

app = SentimentAnalysisApp(model_type='random_forest')
# or try: 'gradient_boosting', 'svm'

app.run_pipeline(use_sample=True, num_samples=500)
```

---

## Advanced Usage

### 1. Run Advanced Examples

```bash
python examples.py
```

This demonstrates:
- Model comparison
- Batch predictions
- Feature analysis
- Error analysis
- Sentiment statistics

### 2. Batch Process Multiple Reviews

```python
from preprocessing import TextPreprocessor
from sentiment_model import SentimentAnalyzer

# Your batch of reviews
reviews = [
    "Amazing movie!",
    "Terrible waste of time",
    "Excellent performance",
    # ... more reviews
]

# Preprocess and vectorize
preprocessor = TextPreprocessor()
processed = [preprocessor.preprocess(r) for r in reviews]
X = preprocessor.vectorizer.transform(processed)

# Get predictions and probabilities
predictions = analyzer.predict(X)
probabilities = analyzer.predict_proba(X)

# Results
for i, review in enumerate(reviews):
    sentiment = "POSITIVE" if predictions[i] == 1 else "NEGATIVE"
    confidence = max(probabilities[i]) * 100
    print(f"{review:<40} : {sentiment} ({confidence:.2f}%)")
```

### 3. Save and Load Models

```python
from sentiment_model import SentimentAnalyzer

# Train model
analyzer = SentimentAnalyzer()
analyzer.train(X_train, y_train)

# Save
analyzer.save('models/my_sentiment_model.pkl')

# Load later
new_analyzer = SentimentAnalyzer()
new_analyzer.load('models/my_sentiment_model.pkl')

# Use loaded model
predictions = new_analyzer.predict(X_test)
```

### 4. Get Model Evaluation Metrics

```python
# After training
metrics = analyzer.evaluate(X_test, y_test)

# Access metrics
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall: {metrics['recall']:.4f}")
print(f"F1-Score: {metrics['f1']:.4f}")
print(f"ROC-AUC: {metrics['roc_auc']:.4f}")

# View classification report
print(metrics['classification_report'])

# Confusion matrix
print(metrics['confusion_matrix'])
```

### 5. Extract Feature Importance (Tree-based Models)

```python
from sentiment_model import SentimentAnalyzer

# Use tree-based model
analyzer = SentimentAnalyzer(model_type='random_forest')
analyzer.train(X_train, y_train)

# Get feature importance
feature_importance = analyzer.get_feature_importance(
    feature_names=vectorizer.get_feature_names_out(),
    top_n=20
)

# View top features
for feature, importance in feature_importance.items():
    print(f"{feature:<20} : {importance:.6f}")
```

---

## Model Selection Guide

### Logistic Regression ⚡
- **Best for**: Quick testing, production deployment
- **Speed**: Very fast
- **Accuracy**: ~88%
- **Use case**: Real-time predictions
```python
app = SentimentAnalysisApp(model_type='logistic_regression')
```

### Random Forest 🌲
- **Best for**: General purpose, good balance
- **Speed**: Medium
- **Accuracy**: ~85%
- **Use case**: Strong baseline model
```python
app = SentimentAnalysisApp(model_type='random_forest')
```

### Gradient Boosting 📈
- **Best for**: High accuracy needed
- **Speed**: Slow
- **Accuracy**: ~87%
- **Use case**: Best performance when speed isn't critical
```python
app = SentimentAnalysisApp(model_type='gradient_boosting')
```

### Support Vector Machine (SVM) 🎯
- **Best for**: Text classification
- **Speed**: Medium-Slow
- **Accuracy**: ~87%
- **Use case**: Excellent for sparse features
```python
app = SentimentAnalysisApp(model_type='svm')
```

---

## Configuration

### Customize Preprocessing

```python
from preprocessing import TextPreprocessor

preprocessor = TextPreprocessor()

# Adjust vectorizer parameters
vectorizer = preprocessor.get_vectorizer(
    max_features=10000,      # More features
    ngram_range=(1, 3),      # Include trigrams
)

# Or modify in config.py
from config import VECTORIZATION_CONFIG
VECTORIZATION_CONFIG['max_features'] = 10000
```

### Adjust Model Hyperparameters

```python
from config import LOGISTIC_REGRESSION_CONFIG, update_config

# Increase regularization
update_config(LOGISTIC_REGRESSION_CONFIG, C=0.1)

# Then create model
app = SentimentAnalysisApp(model_type='logistic_regression')
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'sklearn'"

**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

### Issue: "NLTK data not found"

**Solution**: The code auto-downloads, but you can manually run:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### Issue: "Out of Memory" with large datasets

**Solution**: Reduce features or batch size
```python
# In preprocessing
vectorizer = preprocessor.get_vectorizer(max_features=2000)

# Or use smaller sample
X_train, X_test, y_train, y_test = app.load_data(
    use_sample=True, 
    num_samples=500  # Reduce from 1000
)
```

### Issue: Poor accuracy on test data

**Solutions**:
1. Increase training data size
2. Try different preprocessing parameters
3. Use different model type (try Random Forest or Gradient Boosting)
4. Adjust model hyperparameters
5. Check for data quality issues

### Issue: Prediction takes too long

**Solution**: Use faster model or reduce features
```python
# Use Logistic Regression
app = SentimentAnalysisApp(model_type='logistic_regression')

# Or reduce features
vectorizer = preprocessor.get_vectorizer(max_features=2000)
```

---

## Common Patterns

### Pattern 1: Production Inference

```python
from sentiment_model import SentimentAnalyzer
from preprocessing import TextPreprocessor

# Load pretrained model
analyzer = SentimentAnalyzer()
analyzer.load('models/production_model.pkl')

preprocessor = TextPreprocessor()
# Note: Load fitted vectorizer from saved model

# Classify incoming reviews
review = "Customer's review text here"
processed = preprocessor.preprocess(review)
X = preprocessor.vectorizer.transform([processed])
prediction = analyzer.predict(X)[0]
```

### Pattern 2: Batch Analysis

```python
# Process multiple reviews efficiently
reviews_file = 'reviews.txt'

with open(reviews_file) as f:
    reviews = [line.strip() for line in f]

# Vectorize all at once
processed = [preprocessor.preprocess(r) for r in reviews]
X = preprocessor.vectorizer.transform(processed)

# Predict all at once
predictions = analyzer.predict(X)
probabilities = analyzer.predict_proba(X)
```

### Pattern 3: Model Evaluation Pipeline

```python
from sklearn.model_selection import cross_val_score

# 5-fold cross-validation
scores = cross_val_score(analyzer.model, X, y, cv=5, scoring='f1')

print(f"Cross-validation scores: {scores}")
print(f"Mean: {scores.mean():.4f} (+/- {scores.std():.4f})")
```

---

## Performance Metrics Explained

| Metric | Meaning | Formula |
|--------|---------|---------|
| **Accuracy** | % of correct predictions | (TP+TN)/(TP+TN+FP+FN) |
| **Precision** | % of positive predictions that are correct | TP/(TP+FP) |
| **Recall** | % of actual positives that are found | TP/(TP+FN) |
| **F1-Score** | Harmonic mean of precision & recall | 2×(P×R)/(P+R) |
| **ROC-AUC** | Area under ROC curve (0-1 scale) | Higher is better |

- **TP**: True Positives (correctly identified positive)
- **TN**: True Negatives (correctly identified negative)
- **FP**: False Positives (incorrectly identified positive)
- **FN**: False Negatives (incorrectly identified negative)

---

## Next Steps

1. ✓ Try the quick start: `python main.py`
2. ✓ Run tests: `python test_sentiment.py`
3. ✓ Explore examples: `python examples.py`
4. ✓ Train with your own data (see "Training with Your Own Data" section)
5. ✓ Deploy to production (see "Production Inference" pattern)

---

## Resources

- **Documentation**: See [README.md](README.md)
- **Configuration**: See [config.py](config.py)
- **Examples**: See [examples.py](examples.py)
- **Tests**: See [test_sentiment.py](test_sentiment.py)

---

## Support

For issues or questions:
1. Check [Troubleshooting](#troubleshooting) section
2. Review [examples.py](examples.py) for usage patterns
3. Check error messages and logs
4. Verify dependencies: `pip list`

---

**Happy Sentiment Analysis! 🚀**
