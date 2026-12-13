import pytest

from backend.calculations import calculate


def test_multi_page_decimal_total():
    chunks = [{"doc_id": "a", "page": p, "text": f"Item,Cost\n{name},{value}", "start": 0, "end": 20}
              for p, name, value in [(1, "Hat", "0.1"), (2, "Pen", "0.2")]]
    assert "0.3. [1] [2]" in calculate("What is the total cost?", chunks)
    chunks[1]["doc_id"] = "b"
    assert calculate("Total cost", chunks) is None


@pytest.mark.parametrize("question,extra", [
    ("Average marks above 80", ""), ("Total marks", "\nTotal 170"),
    ("Average marks", "\nBob n/a"), ("Lowest salary", ""),
])
def test_unclear_table_or_filtered_question_falls_back(question, extra):
    chunk = dict(doc_id="a", page=1, start=0, end=40, text="Name Marks\nAna 80\nSam 90" + extra)
    assert calculate(question, [chunk]) is None
