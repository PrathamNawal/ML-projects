"""Report the reading grade of each page's prose (Flesch-Kincaid). Target for summaries: about 9."""
import re
from pathlib import Path

docs = Path(__file__).resolve().parents[1] / "src" / "content" / "docs"


def syllables(word):
    groups = re.findall(r"[aeiouy]+", word.lower().removesuffix("e"))
    return max(1, len(groups))


for page in sorted(docs.rglob("*.mdoc")):
    body = page.read_text().split("---", 2)[2]
    body = re.sub(r"{%.*?%}|^\|.*$|^#.*$|^- .*$", "", body, flags=re.M)
    body = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", body).replace("*", "")
    sentences = [s for s in re.split(r"(?<=[.!?:])\s+", body) if s.strip()]
    words = re.findall(r"[A-Za-z']+", body)
    grade = 0.39 * len(words) / len(sentences) + 11.8 * sum(map(syllables, words)) / len(words) - 15.59
    total = len(re.findall(r"\S+", page.read_text().split("---", 2)[2]))
    print(f"{page.relative_to(docs)}: grade {grade:.1f}, {total} words")
