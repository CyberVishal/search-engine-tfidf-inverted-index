import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from src.index_builder import load_documents, build_tfidf


def search(query, vectorizer, tfidf_matrix, filenames, top_k=3):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix)[0]

    ranked = sorted(
        zip(filenames, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked[:top_k]

if __name__ == "__main__":
    docs, filenames = load_documents()
    tfidf_matrix, vectorizer = build_tfidf(docs)

    while True:
        query = input("\nEnter search query (or 'exit'): ")
        if query.lower() == "exit":
            break

        results = search(query, vectorizer, tfidf_matrix, filenames)
        print("\nTop Results:")
        for doc, score in results:
            print(f"{doc} -> score: {score:.4f}")
