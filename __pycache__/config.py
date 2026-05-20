"""
Configuration settings for sentiment analysis system.
Centralized location for all tunable hyperparameters and settings.
"""

# ============================================================================
# DATA SETTINGS
# ============================================================================

DATA_CONFIG = {
    'use_sample_data': True,           # Use synthetic samples vs real IMDb data
    'sample_size': 1000,                # Number of samples for synthetic data
    'test_size': 0.2,                   # Proportion for test set
    'random_state': 42,                 # Random seed for reproducibility
    'data_dir': 'data',                 # Directory for data storage
}

# ============================================================================
# PREPROCESSING SETTINGS
# ============================================================================

PREPROCESSING_CONFIG = {
    'remove_html': True,                # Remove HTML tags
    'remove_urls': True,                # Remove URLs
    'remove_emails': True,              # Remove email addresses
    'lowercase': True,                  # Convert to lowercase
    'remove_special_chars': True,       # Remove special characters
    'remove_digits': True,              # Remove digits
    'tokenize': True,                   # Tokenize text
    'remove_stopwords': True,           # Remove stopwords
    'lemmatize': True,                  # Apply lemmatization
    'min_token_length': 2,              # Minimum token length
}

# ============================================================================
# VECTORIZATION SETTINGS
# ============================================================================

VECTORIZATION_CONFIG = {
    'vectorizer_type': 'tfidf',         # Type of vectorizer (tfidf, count, hash)
    'max_features': 5000,               # Maximum number of features
    'ngram_range': (1, 2),              # N-gram range (unigrams + bigrams)
    'min_df': 5,                        # Minimum document frequency
    'max_df': 0.8,                      # Maximum document frequency (as proportion)
    'lowercase': True,                  # Lowercase tokens during vectorization
    'sublinear_tf': True,               # Apply sublinear TF scaling
}

# ============================================================================
# MODEL SETTINGS
# ============================================================================

MODEL_CONFIG = {
    'model_type': 'logistic_regression',  # Model type (lr, rf, gb, svm)
    'random_state': 42,
    'n_jobs': -1,                          # Use all available cores
}

# Model-specific hyperparameters
LOGISTIC_REGRESSION_CONFIG = {
    'max_iter': 1000,
    'C': 1.0,                           # Inverse regularization strength
    'solver': 'liblinear',              # Optimization algorithm
    'class_weight': 'balanced',         # Handle class imbalance
    'penalty': 'l2',                    # Regularization type
}

RANDOM_FOREST_CONFIG = {
    'n_estimators': 100,                # Number of trees
    'max_depth': 20,                    # Maximum tree depth
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'class_weight': 'balanced',
    'random_state': 42,
    'n_jobs': -1,
}

GRADIENT_BOOSTING_CONFIG = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 5,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'subsample': 0.8,
    'random_state': 42,
}

SVM_CONFIG = {
    'C': 1.0,                           # Regularization parameter
    'max_iter': 2000,
    'class_weight': 'balanced',
    'random_state': 42,
    'dual': False,                      # Use dual formulation
    'loss': 'squared_hinge',
}

# ============================================================================
# EVALUATION SETTINGS
# ============================================================================

EVALUATION_CONFIG = {
    'metrics': ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
    'confusion_matrix': True,
    'classification_report': True,
    'plot_results': False,              # Generate visualization plots
}

# ============================================================================
# PREDICTION SETTINGS
# ============================================================================

PREDICTION_CONFIG = {
    'confidence_threshold': 0.5,        # Confidence threshold for predictions
    'return_probabilities': True,       # Return probability scores
    'batch_size': 32,                   # Batch size for predictions
}

# ============================================================================
# LOGGING AND OUTPUT SETTINGS
# ============================================================================

OUTPUT_CONFIG = {
    'verbose': True,                    # Print detailed output
    'save_models': True,                # Save trained models
    'model_save_dir': 'models',         # Directory to save models
    'results_save_dir': 'results',      # Directory to save results
    'log_file': 'sentiment_analysis.log',
}

# ============================================================================
# SAMPLE TEST REVIEWS
# ============================================================================

SAMPLE_TEST_REVIEWS = [
    "This movie was absolutely fantastic! I loved every minute of it.",
    "Terrible film. Complete waste of time. Very disappointed.",
    "Outstanding performances and excellent directing. Highly recommended!",
    "Boring and badly written. Could not finish watching it.",
    "A masterpiece! One of the best movies I've seen in years.",
    "Poor acting and a confusing plot. Not worth watching.",
    "Wonderful entertainment with great humor and touching moments.",
    "Unwatchable. The worst movie I've ever seen.",
]

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_model_config(model_type):
    """
    Get configuration for a specific model type.
    
    Args:
        model_type (str): Type of model (logistic_regression, random_forest, etc.)
        
    Returns:
        dict: Model-specific configuration
    """
    config_map = {
        'logistic_regression': LOGISTIC_REGRESSION_CONFIG,
        'random_forest': RANDOM_FOREST_CONFIG,
        'gradient_boosting': GRADIENT_BOOSTING_CONFIG,
        'svm': SVM_CONFIG,
    }
    return config_map.get(model_type, {})


def update_config(config_dict, **kwargs):
    """
    Update configuration dictionary with new values.
    
    Args:
        config_dict (dict): Configuration dictionary to update
        **kwargs: Key-value pairs to update
        
    Returns:
        dict: Updated configuration dictionary
    """
    config_dict.update(kwargs)
    return config_dict


def print_config(config_dict, title="Configuration"):
    """
    Print configuration in a formatted way.
    
    Args:
        config_dict (dict): Configuration dictionary to print
        title (str): Title for the configuration section
    """
    print(f"\n{'=' * 50}")
    print(f"{title}")
    print('=' * 50)
    for key, value in config_dict.items():
        print(f"  {key:<30} : {value}")
    print('=' * 50)
