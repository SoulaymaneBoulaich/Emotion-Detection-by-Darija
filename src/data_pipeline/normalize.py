"""Conservative normalization for Moroccan social media text."""
import re

VARIANTS = str.maketrans("أإآٱىیک", "ااااييك")
URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>]+")
MENTION = re.compile(r"(?<![\w@])@[A-Za-z0-9_]+")
MARKS = re.compile(r"[\u0640\u064b-\u065f\u0670]")
REPEATS = re.compile(r"([^\W\d_])\1{2,}")


def _url(match):
    link = match.group()
    return "<URL>" + link[len(link.rstrip(".,!?;:،؛؟)]}")):]


def normalize(text):
    text = MENTION.sub("<USER>", URL.sub(_url, text))
    return REPEATS.sub(r"\1\1", MARKS.sub("", text.translate(VARIANTS)))
