def precision_recall(retrieved, relevant):
    retrieved = set(retrieved)
    relevant = set(relevant)

    true_positive = len(retrieved & relevant)

    precision = true_positive / len(retrieved) if retrieved else 0
    recall = true_positive / len(relevant) if relevant else 0

    return precision, recall


if __name__ == "__main__":
    # Example evaluation
    retrieved_docs = ["doc1.txt", "doc3.txt"]
    relevant_docs = ["doc1.txt"]

    precision, recall = precision_recall(retrieved_docs, relevant_docs)

    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
