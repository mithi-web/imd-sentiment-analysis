"""
Data loading module for IMDb movie reviews dataset.
Handles downloading and preparing the dataset for analysis.
"""

import os
import pandas as pd
from sklearn.datasets import load_files
from sklearn.model_selection import train_test_split
import numpy as np


class IMDbDataLoader:
    """Load and prepare IMDb movie reviews dataset."""
    
    def __init__(self, data_dir='data'):
        """
        Initialize the data loader.
        
        Args:
            data_dir (str): Directory to store downloaded data
        """
        self.data_dir = data_dir
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
    
    def load_local_imdb(self, path):
        """
        Load IMDb dataset from local directory structure.
        
        Expected structure:
        - reviews/
          - pos/ (positive reviews)
          - neg/ (negative reviews)
        
        Args:
            path (str): Path to the reviews directory
            
        Returns:
            tuple: (reviews, labels)
        """
        try:
            data = load_files(path, shuffle=True, random_state=42)
            return data.data, data.target
        except Exception as e:
            print(f"Error loading local IMDb data: {e}")
            return None, None
    
    def create_sample_dataset(self, num_samples=1000):
        """
        Create a sample dataset with synthetic reviews for demonstration.
        
        Args:
            num_samples (int): Number of samples to create
            
        Returns:
            tuple: (reviews, labels)
        """
        positive_phrases = [
            "This movie is absolutely amazing! I loved every minute of it.",
            "Outstanding performance by the actors. Highly recommend!",
            "One of the best films I've ever seen. Brilliant cinematography.",
            "Fantastic story with great character development.",
            "A masterpiece! Everyone should watch this movie.",
            "Incredibly entertaining and well-directed.",
            "This film exceeded all my expectations. Perfect!",
            "Wonderful movie with an excellent plot twist.",
        ]
        
        negative_phrases = [
            "Terrible movie. Complete waste of time.",
            "Awful acting and a boring plot. Disappointing.",
            "One of the worst films ever made. Horrible.",
            "Unwatchable. The storyline makes no sense.",
            "Extremely disappointing. Not worth watching.",
            "Bad direction and poor cinematography.",
            "This movie is painfully bad. I walked out halfway.",
            "Dreadful! I want my money back.",
        ]
        
        reviews = []
        labels = []
        
        # Create positive reviews
        for i in range(num_samples // 2):
            review = positive_phrases[i % len(positive_phrases)]
            reviews.append(review)
            labels.append(1)  # 1 for positive
        
        # Create negative reviews
        for i in range(num_samples // 2):
            review = negative_phrases[i % len(negative_phrases)]
            reviews.append(review)
            labels.append(0)  # 0 for negative
        
        return reviews, np.array(labels)
    
    def prepare_data(self, reviews, labels, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets.
        
        Args:
            reviews (list): List of review texts
            labels (array): Sentiment labels (0 for negative, 1 for positive)
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            reviews, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_splits(self):
        """
        Get the current train-test splits.
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def create_dataframe(self, reviews, labels):
        """
        Create a pandas DataFrame from reviews and labels.
        
        Args:
            reviews (list): List of review texts
            labels (array): Sentiment labels
            
        Returns:
            DataFrame: Reviews and sentiment labels
        """
        df = pd.DataFrame({
            'review': reviews,
            'sentiment': labels,
            'sentiment_label': ['positive' if label == 1 else 'negative' for label in labels]
        })
        return df
