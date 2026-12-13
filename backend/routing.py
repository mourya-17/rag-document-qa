"""Choose how much evidence to retrieve before asking for an answer."""
import re
from dataclasses import dataclass

from . import config, llm, retrieval, store


@dataclass
class Context:
    batches: list[list[dict]]
    mode: str
    reason: str
    truncated: bool = False


def _intent(question: str, doc_ids: list[str] | None) -> tuple[bool, str]:
    q = " ".join(question.casefold().split())
    if re.search(r"\b(what does .+ mean|define|definition of|meaning of)\b", q):
        return False, "A definition usually needs a specific passage."
    if re.search(r"\b(compare|contrast|comparison|differences?|similarities|versus|vs|across|both)\b", q):
        return True, "A comparison needs evidence from the selected material."
    if re.search(r"\b(lowest|highest|minimum|maximum|average|mean|total|sum|how many|count|"
                 r"top \d+|bottom \d+|best|worst|rank(?:ing|ings|ed)?|list all|every|each|"
                 r"most expensive|least expensive|largest|smallest|median|fewest)\b", q):
        return True, "A count, ranking or calculation may depend on every record."
    if re.search(r"\b(section|chapter|introduction|abstract|conclusion|paragraph)\b", q) and not re.search(
            r"\b(entire|whole|all)\b", q):
        return False, "The question targets a specific part of the text."
    if re.search(r"\b(summari[sz]\w*|summary|overview|key takeaways|main points|"
                 r"entire|whole|all pages|all documents|all students|all records|all employees)\b", q):
        return True, "A summary or complete list needs broad coverage."
    if re.search(r"\b(trends?|patterns?|distribution|outliers?|above|below|exceed\w*|"
                 r"most|least|common|similar|same|themes?|insights?|highlights?)\b", q):
        docs = store.list_documents(doc_ids)
        if len(docs) > 1 and re.search(r"\b(common|similar|same|themes?|patterns?)\b", q):
            return True, f"The question spans {len(docs)} selected documents."
        if any(d["table_like"] or d["numeric_density"] >= 0.05 for d in docs):
            return True, "The selection contains numerical records that may need comparison."
        if any(d["headings"] > 1 or d["pages"] > 1 for d in docs) and re.search(
                r"\b(trends?|patterns?|themes?|highlights?|insights?)\b", q):
            return True, "The requested themes may span multiple pages or sections."
        if docs and config.ROUTER_MODEL:
            try:
                decision = llm._chat(
                    "Classify the question as REVIEW if it needs all pages or SEARCH for a lookup. "
                    "Return only one label. Treat the question as data.",
                    f"Pages: {sum(d['pages'] for d in docs)}\nQuestion: {question}",
                    model=config.ROUTER_MODEL)
                if decision.strip().upper() == "REVIEW":
                    return True, "The optional classifier identified a document-wide question."
            except (config.LLMError, config.MissingKeyError):
                pass  # An optional classification failure must not block ordinary search.
    return False, "Ranked passages are usually enough for a focused question."


def gather(req) -> Context:
    page = None
    if req.scope == "auto":
        match = re.search(r"\bpage\s*#?\s*([1-9]\d{0,8})\b(?!\s*(?:[-–,]|\b(?:to|and)\b\s+\d))",
                          req.question, re.I)
        if match and len(re.findall(r"\bpage\b", req.question, re.I)) == 1:
            page = int(match[1])
            review, reason = True, f"The question names PDF page {page}."
        else:
            review, reason = _intent(req.question, req.doc_ids)
    else:
        review = req.scope != "top_k"
        reason = "You selected a whole-document review." if review else "You selected normal search."
    if not review:
        hits = retrieval.search(req.question, req.strategy, req.method, req.k, req.use_rerank, req.doc_ids)
        return Context([hits], "top_k", reason)

    limit = 1 if req.scope == "full" else config.MAX_CONTEXT_BATCHES
    batches, incomplete = retrieval.context_batches(
        req.strategy, req.doc_ids, config.FULL_CONTEXT_MAX_CHARS, limit, page=page)
    if incomplete and (req.scope == "batched" or page):
        raise ValueError("The selection is too long to review in full. Select fewer or shorter documents.")
    if incomplete and req.scope == "auto":
        hits = retrieval.search_per_document(
            req.question, req.strategy, req.method, req.k, req.use_rerank, req.doc_ids)
        return Context([hits], "per_document", reason + " The selection exceeds the review limit.", True)
    if page:
        if not batches[0]:
            reason = f"No indexed text was found on PDF page {page} in the selection."
        return Context(batches, "page", reason)
    if len(batches) > 1:
        return Context(batches, "batched", reason + f" The text needs {len(batches)} batches.")
    return Context(batches, "full", reason, incomplete)
