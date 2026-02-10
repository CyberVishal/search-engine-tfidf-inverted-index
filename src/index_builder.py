import os
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.preprocess import preprocess


DOCS_PATH = "data/docs"
INDEX_PATH = "index"

def load_documents():
    docs = []
    filenames = []

    for file in os.listdir(DOCS_PATH):
        with open(os.path.join(DOCS_PATH, file), "r", encoding="utf-8") as f:
            docs.append(f.read())
            filenames.append(file)

    return docs, filenames

def build_inverted_index(docs, filenames):
    inverted_index = {}

    for doc_id, text in enumerate(docs):
        tokens = set(preprocess(text))
        for token in tokens:
            inverted_index.setdefault(token, []).append(filenames[doc_id])

    return inverted_index

def build_tfidf(docs):
    vectorizer = TfidfVectorizer(tokenizer=preprocess)
    tfidf_matrix = vectorizer.fit_transform(docs)
    return tfidf_matrix, vectorizer

if __name__ == "__main__":
    os.makedirs(INDEX_PATH, exist_ok=True)

    docs, filenames = load_documents()

    inverted_index = build_inverted_index(docs, filenames)
    with open(f"{INDEX_PATH}/inverted_index.json", "w") as f:
        json.dump(inverted_index, f, indent=2)

    tfidf_matrix, vectorizer = build_tfidf(docs)
    np.save(f"{INDEX_PATH}/tfidf_matrix.npy", tfidf_matrix.toarray())

    print("Indexing completed successfully.")
