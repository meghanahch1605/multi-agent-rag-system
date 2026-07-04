import re

KNOWN_SUBJECTS = ("DBMS", "ML", "OS")
DEFAULT_SUBJECT = "GENERAL"

DOCUMENT_SUBJECT_KEYWORDS = {
    "DBMS": [
        "database", "dbms", "sql", "relational", "normalization",
        "schema", "transaction", "query", "er diagram", "foreign key",
    ],
    "ML": [
        "machine learning", "artificial intelligence", "data science",
        "neural network", "supervised", "unsupervised",
        "reinforcement learning", "classification", "regression",
        "dataset", "training", "scikit", "deep learning",
        "natural language processing", "nlp", "summarization",
        "transformer",
    ],
    "OS": [
        "operating system", "kernel", "deadlock", "semaphore",
        "scheduling", "virtual memory", "paging", "concurrency",
        "mutex", "process", "thread", "ipc",
    ],
}


def normalize_subject(subject: str | None, default: str = DEFAULT_SUBJECT) -> str:
    if not subject:
        return default

    normalized = subject.strip().upper()
    if normalized in KNOWN_SUBJECTS or normalized == DEFAULT_SUBJECT:
        return normalized
    if normalized in {"AUTO", "UNKNOWN"}:
        return default
    return default


def infer_subject(
    filename: str = "",
    pages: list[dict] | None = None,
    explicit_subject: str | None = None,
    default: str = DEFAULT_SUBJECT
) -> str:
    normalized_explicit = (explicit_subject or "").strip().upper()
    if normalized_explicit and normalized_explicit not in {"AUTO", "UNKNOWN"}:
        return normalize_subject(normalized_explicit, default=default)

    filename_lower = filename.lower()
    content_text = ""
    if pages:
        preview = []
        for page in pages[:5]:
            preview.append(page.get("text", "")[:3000])
        content_text = " ".join(preview).lower()

    scores = {subject: 0 for subject in KNOWN_SUBJECTS}
    for subject, keywords in DOCUMENT_SUBJECT_KEYWORDS.items():
        for keyword in keywords:
            pattern = rf"(?<!\w){re.escape(keyword.lower())}(?!\w)"
            filename_hits = len(re.findall(pattern, filename_lower))
            content_hits = len(re.findall(pattern, content_text))
            scores[subject] += (filename_hits * 4) + content_hits

    best_subject = max(scores, key=scores.get)
    best_score = scores[best_subject]
    if best_score <= 0:
        return default

    top_subjects = [subject for subject, score in scores.items() if score == best_score]
    if len(top_subjects) > 1:
        return default

    return best_subject
