import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Run once: nltk.download('punkt'); nltk.download('stopwords')

STOPWORDS = set(stopwords.words("english"))

def preprocess(text: str):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [
        t for t in tokens
        if t not in STOPWORDS and t not in string.punctuation
    ]
    return tokens
