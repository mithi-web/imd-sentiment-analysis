"""
Preprocessing module for sentiment analysis.
Handles text cleaning, tokenization, and vectorization.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings

warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)


class TextPreprocessor:
    """Handles text preprocessing for sentiment analysis."""
    
    def __init__(self):
        """Initialize the text preprocessor with necessary NLTK tools."""
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = None
    
    def clean_text(self, text):
        """
        Clean raw text by removing HTML tags, special characters, and extra spaces.
        
        Args:
            text (str): Raw text to clean
            
        Returns:
            str: Cleaned text
        """
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        """
        Tokenize text and apply lemmatization.
        
        Args:
            text (str): Cleaned text to tokenize
            
        Returns:
            list: List of processed tokens
        """
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]
        
        return processed_tokens
    
    def preprocess(self, text):
        """
        Complete preprocessing pipeline: clean -> tokenize -> lemmatize.
        
        Args:
            text (str): Raw text to process
            
        Returns:
            str: Preprocessed text
        """
        cleaned = self.clean_text(text)
        tokens = self.tokenize_and_lemmatize(cleaned)
        return ' '.join(tokens)
    
    def get_vectorizer(self, max_features=5000, ngram_range=(1, 2)):
        """
        Create and return a TF-IDF vectorizer.
        
        Args:
            max_features (int): Maximum number of features
            ngram_range (tuple): N-gram range for vectorizer
            
        Returns:
            TfidfVectorizer: Configured vectorizer
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=5,
            max_df=0.8,
            lowercase=True
        )
        return self.vectorizer
    
    def vectorize(self, texts, fit=False):
        """
        Convert texts to TF-IDF vectors.
        
        Args:
            texts (list): List of texts to vectorize
            fit (bool): Whether to fit the vectorizer on the texts
            
        Returns:
            sparse matrix: TF-IDF vectors
        """
        if self.vectorizer is None:
            self.get_vectorizer()
        
        if fit:
            return self.vectorizer.fit_transform(texts)
        else:
            return self.vectorizer.transform(texts)
