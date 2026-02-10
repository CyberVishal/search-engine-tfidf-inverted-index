from sklearn.feature_extraction.text import TfidfVectorizer
from src.search import search

def test_search_results():
    docs = ["apple banana", "banana orange", "apple orange"]
    filenames = ["d1.txt", "d2.txt", "d3.txt"]

    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(docs)

    results = search("apple", vectorizer, tfidf, filenames)

    top_doc = results[0][0]
    assert top_doc in ["d1.txt", "d3.txt"]
