"""Language detection and auto-naming for conversations."""

# Polish characters / words that indicate Polish language
_POLISH_MARKERS = [
    "ą", "ć", "ę", "ł", "ń", "ó", "ś", "ź", "ż",
    " nie ", " jest ", " jak ", " dla ", " czy ",
]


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
