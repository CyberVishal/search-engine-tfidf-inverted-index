from src.index_builder import build_inverted_index

def test_inverted_index():
    docs = ["hello world", "hello python"]
    filenames = ["doc1.txt", "doc2.txt"]

    index = build_inverted_index(docs, filenames)

    assert "hello" in index
    assert "doc1.txt" in index["hello"]
    assert "doc2.txt" in index["hello"]
