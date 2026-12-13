"""Only calculate when the entire selection is an unambiguous two-column table."""
import re
from decimal import Decimal, localcontext
from itertools import groupby


_QUESTION = re.compile(
    r"(?:(?:what (?:is|was)|calculate|find|give me|who (?:has|had|scored|got)) )?"
    r"(?:the )?(average|mean|sum|total|minimum|maximum|lowest|highest) (?:of )?(?:the )?"
    r"([a-z][a-z0-9_ ]*)[?.]?", re.I)


def calculate(question: str, chunks: list[dict]) -> str | None:
    match = _QUESTION.fullmatch(" ".join(question.split()))
    if not match or not chunks or len({c["doc_id"] for c in chunks}) != 1:
        return None
    operation, metric = (v.casefold().strip() for v in match.groups())
    rows = []
    for _, parts in groupby(chunks, key=lambda c: c["page"]):
        text, end = "", 0
        for c in parts:
            if c["start"] > end:
                text += "\n"
            text += c["text"]
            end = c["end"]
        lines = [line.strip().strip("|").strip() for line in text.splitlines() if line.strip()]
        if len(lines) < 2:
            return None
        separator = next((s for s in ("|", "\t", ",") if s in lines[0]), None)
        header = [v.strip().casefold() for v in lines[0].split(separator)]
        if len(header) != 2 or header[1] != metric or header[0] not in {
                "name", "student", "employee", "item", "product", "city", "team", "department"}:
            return None
        for line in lines[1:]:
            fields = [v.strip() for v in line.split(separator)]
            if len(fields) != 2 or not re.fullmatch(r"-?\d{1,18}(?:\.\d{1,10})?", fields[1]):
                return None
            name, value = fields
            if not name or re.search(r"\b(total|subtotal|average|mean|summary)\b", name, re.I):
                return None
            rows.append((name, Decimal(value)))
    if len(rows) < 2 or len({name.casefold() for name, _ in rows}) != len(rows):
        return None
    values = [v for _, v in rows]
    citations = " ".join(f"[{i}]" for i in range(1, len(chunks) + 1))
    with localcontext() as ctx:
        ctx.prec = 36
        if operation in {"mean", "average", "total", "sum"}:
            result = sum(values)
            if operation in {"mean", "average"}:
                result = round(result / len(values), 10)
            label = f"Across {len(rows)} records"
        else:
            result = (max if operation in {"highest", "maximum"} else min)(values)
            label = ", ".join(name for name, value in rows if value == result)
        return f"{label}, the {operation} {metric} is {result.normalize():f}. {citations}"
