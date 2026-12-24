import re
import unicodedata

PERSIAN_CHAR_RANGE = re.compile(r"[\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]")
PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
ARABIC_TO_PERSIAN = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "ؤ": "و", "إ": "ا", "أ": "ا"})
TOKEN_PATTERN = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)

STOPWORDS_EN = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "and", "or", "that",
    "this", "it", "if", "not", "can", "will", "shall", "may",
}
STOPWORDS_FA = {
    "و", "در", "به", "از", "که", "این", "آن", "را", "با", "برای", "است",
    "بود", "شد", "می", "های", "ها", "یک", "تا", "بر", "یا", "اما",
}


def detect_language(text: str) -> str:
    """Detect whether text is primarily Persian ('fa') or English ('en')."""
    if not text:
        return "en"
    fa_chars = len(PERSIAN_CHAR_RANGE.findall(text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    return "fa" if fa_chars > latin_chars else "en"


def normalize_text(text: str) -> str:
    """Normalize English and Persian text for consistent indexing and matching."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(PERSIAN_DIGITS).translate(ARABIC_TO_PERSIAN)
    text = text.replace("\u200c", " ")  # ZWNJ -> space for token matching
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_bilingual(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize English and Persian text with normalization."""
    norm = normalize_text(text).lower()
    tokens = TOKEN_PATTERN.findall(norm)
    if not remove_stopwords:
        return tokens
    return [t for t in tokens if t not in STOPWORDS_EN and t not in STOPWORDS_FA and len(t) > 1]
