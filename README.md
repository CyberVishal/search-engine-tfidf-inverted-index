# Search Engine using TF-IDF and Inverted Index

## Overview
This project implements a mini search engine using Information Retrieval concepts.
It indexes a collection of text documents and retrieves the most relevant documents
for a given user query using TF-IDF and cosine similarity.

## Technologies Used
- Python
- NLTK
- scikit-learn
- NumPy
- pytest

## Features
- Text preprocessing (tokenization, stopword removal)
- Inverted index construction
- TF-IDF vector space model
- Cosine similarity based ranking
- Precision and Recall evaluation
- Unit testing using pytest

## Project Structure
search_engine/
├── src/
│ ├── init.py
│ ├── preprocess.py
│ ├── index_builder.py
│ ├── search.py
│ └── evaluate.py
│
├── data/
│ └── docs/
│ ├── doc1.txt
│ ├── doc2.txt
│ └── doc3.txt
│
├── tests/
│ ├── init.py
│ ├── test_index.py
│ └── test_search.py
│
├── index/
│ ├── inverted_index.json
│ └── tfidf_matrix.npy
│
├── requirements.txt
└── README.md
