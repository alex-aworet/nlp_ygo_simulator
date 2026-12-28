from src.preprocessing.rules_chunking import chunk_by_section


def test_one_chunk_per_rule_section():
    assert len(chunk_by_section()) == 73


def test_ids_are_unique_and_texts_not_empty():
    chunks = chunk_by_section()
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert c["id"].startswith("R-")
        assert len(c["text"].split()) > 5


def test_chunk_contains_its_rule_and_nothing_after():
    chunks = {c["id"]: c for c in chunk_by_section()}
    tribute = chunks["R-SUM-02"]
    assert "2 tributes" in tribute["text"]
    assert "Setting a monster" not in tribute["text"]  # the next rule is not included
    assert tribute["part"].startswith("5.")