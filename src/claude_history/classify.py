"""Rule-based topic classification and language detection for conversations."""

TOPIC_RULES: dict[str, list[str]] = {
    "ERP/NAV": [
        "nav", "jpk", "edi", "codeunit", "business central", "odata",
        "faktur", "lean wip", "navision", "al language", "dynamics",
    ],
    "AI/ML": [
        "model", "qwen", "benchmark", "gpu", "blackwell", "sglang",
        "pytorch", "rag", "llm", "token", "inference", "fine-tun",
        "embedding", "transformer", "neural",
    ],
    "DevOps": [
        "sql server", "ubuntu", "ssh", "backup", "cloud run", "docker",
        "serwer", "nginx", "kubernetes", "ci/cd", "pipeline", "linux",
    ],
    "Business/EVORA": [
        "evora", "scrubs", "odzież", "produkcj", "materiał", "e-commerce",
        "biznes plan", "marketplace", "supplier", "dostawc",
    ],
    "Development": [
        "claude", "api", "coding", "pr summary", "markdown", "pdf",
        "typescript", "python", "react", "github", "git",
    ],
    "Hackathon": ["hackaton", "hackathon"],
    "Personal": [
        "bjj", "bieg", "parking", "odkurzacz", "myjka", "alergi",
        "zdrowi", "trening", "dieta",
    ],
}

# Polish characters / words that indicate Polish language
_POLISH_MARKERS = [
    "ą", "ć", "ę", "ł", "ń", "ó", "ś", "ź", "ż",
    " nie ", " jest ", " jak ", " dla ", " czy ",
]


def classify_topic(text: str) -> str:
    """Return the best-matching topic for the combined conversation text."""
    lower = text.lower()
    scores: dict[str, int] = {}
    for topic, keywords in TOPIC_RULES.items():
        score = sum(1 for kw in keywords if kw in lower)
        if score > 0:
            scores[topic] = score
    if not scores:
        return "Other"
    return max(scores, key=scores.get)


def detect_language(text: str) -> str:
    """Simple heuristic: if Polish markers appear frequently, it's Polish."""
    lower = text.lower()
    polish_hits = sum(1 for m in _POLISH_MARKERS if m in lower)
    return "pl" if polish_hits >= 3 else "en"


def auto_name(first_human_text: str) -> str:
    """Generate a conversation name from the first human message."""
    text = first_human_text.strip().replace("\n", " ")
    if len(text) <= 60:
        return text
    # Truncate at word boundary
    truncated = text[:60]
    last_space = truncated.rfind(" ")
    if last_space > 30:
        truncated = truncated[:last_space]
    return truncated + "…"
