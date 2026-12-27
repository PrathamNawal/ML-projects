"""Check that a site follows the skill. Run from the site folder: python3 scripts/verify_skill.py [page names...]

Fails on broken structure; warns on length and reading level. It cannot judge truth: that needs a reader
who checks each claim against its source.
"""
import json
import re
import sys
from pathlib import Path

site = Path.cwd()
docs = site / "src" / "content" / "docs"
data = site / "src" / "data"
STORY = ["The problem", "What I built", "Decisions", "What did not work", "What is next", "Check it yourself"]
DESIGN = ["The design at a glance", "One agent or several", "Framework", "Model and reasoning", "The harness",
          "Guardrails, and where they are weak", "How a change earns its place", "What changed, step by step",
          "Experiments I would run next", "Check it yourself"]
ICONS = {"user", "chat", "agent", "model", "file", "search", "bolt", "hand", "data", "check", "loop"}
FORBIDDEN = re.compile(r"[\w.+-]+@gmail\.com|sk-[A-Za-z0-9]{20}|gsk_[A-Za-z0-9]{20}|AIza[0-9A-Za-z_-]{30}|\bTODO\b|lorem ipsum", re.I)


def syllables(word):
    return max(1, len(re.findall(r"[aeiouy]+", word.lower().removesuffix("e"))))


def grade(body):
    text = re.sub(r"```.*?```|{%.*?%}|^\|.*$|^#.*$|^- .*$", "", body, flags=re.M | re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).replace("*", "")
    sentences = [s for s in re.split(r"(?<=[.!?:])\s+", text) if s.strip()]
    words = re.findall(r"[A-Za-z']+", text)
    if not sentences or not words:
        return 0.0
    return 0.39 * len(words) / len(sentences) + 11.8 * sum(map(syllables, words)) / len(words) - 15.59


def check_arch(name, errors):
    path = data / f"{name}.arch.json"
    if not path.exists():
        return errors.append(f"missing {path.name}")
    d = json.loads(path.read_text())
    if not d.get("headline") or re.search(r"architecture$", d["headline"].strip(". "), re.I):
        errors.append(f"{path.name}: the headline must state a conclusion")
    groups = [d.get("harness"), *d.get("layers", []), d.get("loop"), d.get("band")]
    for card in (c for g in groups if g for c in g["cards"]):
        if card.get("icon") not in ICONS:
            errors.append(f"{path.name}: unknown icon {card.get('icon')}")
        if card.get("state") not in (None, "gap", "unproven"):
            errors.append(f"{path.name}: state {card.get('state')} has no meaning in the colour rule")
    steps = {c["step"] for g in groups if g for c in g["cards"] if c.get("step")}
    flow = len(d.get("flow", {}).get("steps", []))
    if steps and steps != set(range(1, flow + 1)):
        errors.append(f"{path.name}: step numbers {sorted(steps)} do not match {flow} flow steps")


wanted = sys.argv[1:]
failed = 0
for page in sorted(docs.rglob("*.mdoc")):
    name = page.relative_to(docs).as_posix().removesuffix(".mdoc")
    if wanted and name not in wanted:
        continue
    text = page.read_text()
    _, front, body = text.split("---", 2)
    errors, warnings = [], []
    heads = re.findall(r"^## (.+)$", body, re.M)
    for key in ("title:", "description:"):
        if key not in front:
            errors.append(f"front matter lacks {key}")
    if FORBIDDEN.search(text):
        errors.append(f"contains something that must not be published: {FORBIDDEN.search(text).group(0)[:12]}")
    for arch in re.findall(r'{% architecture name="([^"]+)"', body):
        check_arch(arch, errors)
    for t in re.findall(r'{% transcript name="([^"]+)"', body):
        if not (data / f"{t}.transcript.json").exists():
            errors.append(f"missing {t}.transcript.json")
    words = len(body.split())
    design = name.endswith("-design")
    if name.startswith("work/"):
        need = DESIGN if design else STORY
        for h in need:
            if not any(x.startswith(h) for x in heads):
                errors.append(f"missing heading: {h}")
        if not design:
            for label in ("**The product:**", "**My call:**", "**Where it stands:**"):
                # "Key choice" is for a decision nothing records as the owner's own
                if label not in body and not (label == "**My call:**" and "**Key choice:**" in body):
                    errors.append(f"summary lacks {label}")
            if not 500 <= words <= 900:
                warnings.append(f"{words} words (aim for 600 to 800)")
            if (docs / f"{name}-design.mdoc").exists() and "{% views " not in body:
                errors.append("has a design page but no views switcher")
        else:
            for tag in ("{% views ", "{% architecture ", "{% tabs %}"):
                if tag not in body:
                    errors.append(f"missing {tag}")
            if not re.search(r"none of these (has|have) been run", body, re.I):
                errors.append("experiments must say none of these has been run")
    g = grade(body)
    if g > 9:
        warnings.append(f"reading grade {g:.1f} (aim for 9 or lower)")
    failed += bool(errors)
    print(f"{'FAIL' if errors else 'pass'} {name}" + "".join(f"\n  error: {e}" for e in errors) + "".join(f"\n  warn: {w}" for w in warnings))
print(f"{failed} page(s) failed" if failed else "Skill check passed")
sys.exit(1 if failed else 0)
