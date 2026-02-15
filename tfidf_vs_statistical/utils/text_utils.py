"""
Utility Functions for Text Processing
Handles Turkish/English text cleaning, stopword removal, and basic NLP operations
"""

import re
import yaml
from pathlib import Path
from typing import List, Set
from nltk.corpus import stopwords
import nltk

# Download NLTK stopwords if not already present
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


def load_config() -> dict:
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_stopwords() -> Set[str]:
    """
    Get combined Turkish and English stopwords
    Returns a set of stopwords for TF-IDF filtering
    """
    config = load_config()
    
    # Turkish stopwords from config
    turkish_stops = set(config['tfidf']['stopwords']['turkish'])
    
    # English stopwords from NLTK
    english_stops = set(stopwords.words('english'))
    
    # Combine both
    combined_stops = turkish_stops.union(english_stops)
    
    return combined_stops


def clean_text(text: str) -> str:
    """
    Clean text by removing URLs, special characters, and extra whitespace
    
    Args:
        text: Input text string
        
    Returns:
        Cleaned text string
    """
    if not isinstance(text, str) or text.strip() == '':
        return ''
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def contains_url(text: str) -> bool:
    """Check if text contains URLs"""
    if not isinstance(text, str):
        return False
    url_pattern = r'http\S+|www\S+|https\S+'
    return bool(re.search(url_pattern, text))


def contains_digits(text: str) -> bool:
    """Check if text contains any digits"""
    if not isinstance(text, str):
        return False
    return bool(re.search(r'\d', text))


def get_word_count(text: str) -> int:
    """Count words in text"""
    if not isinstance(text, str) or text.strip() == '':
        return 0
    return len(text.split())


def get_char_count(text: str) -> int:
    """Count characters in text"""
    if not isinstance(text, str):
        return 0
    return len(text)


def get_unique_word_count(text: str) -> int:
    """Count unique words in text"""
    if not isinstance(text, str) or text.strip() == '':
        return 0
    words = text.lower().split()
    return len(set(words))


def get_uppercase_ratio(text: str) -> float:
    """Calculate ratio of uppercase characters to total characters"""
    if not isinstance(text, str) or len(text) == 0:
        return 0.0
    uppercase_count = sum(1 for c in text if c.isupper())
    return uppercase_count / len(text)


def get_avg_word_length(text: str) -> float:
    """Calculate average word length"""
    if not isinstance(text, str) or text.strip() == '':
        return 0.0
    words = text.split()
    if len(words) == 0:
        return 0.0
    total_length = sum(len(word) for word in words)
    return total_length / len(words)


def get_special_char_count(text: str) -> int:
    """Count special characters (non-alphanumeric, non-whitespace)"""
    if not isinstance(text, str):
        return 0
    special_chars = re.findall(r'[^a-zA-Z0-9\s]', text)
    return len(special_chars)


def combine_text_fields(summary: str, description: str) -> str:
    """
    Combine SUMMARY and DESCRIPTION fields
    Returns empty string if both are empty/null
    """
    summary = str(summary) if summary and str(summary).strip() != 'nan' else ''
    description = str(description) if description and str(description).strip() != 'nan' else ''
    
    combined = f"{summary} {description}".strip()
    return combined if combined else ''


def is_text_empty(text: str) -> bool:
    """Check if text is empty or null"""
    if text is None:
        return True
    if not isinstance(text, str):
        text = str(text)
    return text.strip() == '' or text.strip().lower() == 'nan'
