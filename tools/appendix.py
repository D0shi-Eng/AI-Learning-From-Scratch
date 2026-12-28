"""الملاحق المولَّدة من الدروس نفسها: قاموس المصطلحات وفهرس المراجع.

لا نص مكتوب مرتين: تعريف المصطلح هو أول جملة من فقرته في قسم الشرح،
والمرجع هو سطره في قسم المراجع. يكفي تعديل الدرس ليتحدث الملحق.
"""
import posixpath
import re

GLOSSARY, REFERENCES = "glossary.md", "references.md"
SECTION = {"ar": ("الشرح", "المراجع"), "en": ("Explanation", "References")}
TEXT = {
    "ar": dict(home="الفهرس", other="English", glossary="قاموس المصطلحات", references="فهرس المراجع",
               glossary_intro="{n} مصطلحًا بالعربية والإنجليزية. كل تعريف مأخوذ من الدرس الذي يشرحه، فاتبع الرابط للشرح الكامل.",
               references_intro="{n} مرجعًا مما تستند إليه الدروس: أوراق بحثية وكتب ووثائق رسمية، مرتبة حسب الوحدة.",
               lesson="الدرس"),
    "en": dict(home="Contents", other="العربية", glossary="Glossary", references="Reference index",
               glossary_intro="{n} terms in Arabic and English. Each definition is taken from the lesson that explains it; follow the link for the full explanation.",
               references_intro="{n} references the lessons rely on: research papers, books and official documentation, by module.",
               lesson="Lesson"),
}
# العنوان المنتهي بنقطة أو نقطتين عنوان فقرة؛ وبدونهما هو فاعل الجملة الأولى
PARAGRAPH = re.compile(r"^\*\*([^*]+?)([.:]?)\*\*:?[ \t]*(.*)$", re.M)
SENTENCE_END = re.compile(r"[.?!؟](?=\s|$)")
REFERENCE = re.compile(r"^\d+\. (.+\]\((https?://[^)\s]+)\))$", re.M)
LINK = re.compile(r"\]\((?![a-z]+:|#)([^)\s]+)\)")
LATIN_NOTE = re.compile(r"\s*\([A-Za-z][^)]*\)$")


def section(text, heading):
    found = re.search(rf"^## {heading}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return found.group(1) if found else ""


def sentences(paragraph, count):
    # الجملة تنتهي بنقطة أو علامة استفهام يليها فراغ؛ النقطة داخل الأرقام لا تقطعها
    ends = [m.end() for m in SENTENCE_END.finditer(paragraph)]
    return paragraph[: ends[count - 1]] if len(ends) >= count else paragraph


def relink(text, folder):
    """روابط الدرس نسبية إلى مجلده، والملحق في جذر اللغة."""
    return LINK.sub(lambda m: f"]({posixpath.normpath(f'{folder}/{m.group(1)}')})", text)


def sort_key(term, lang):
    plain = re.sub(r"^[^\w]+", "", term.replace("`", "").lower())
    if lang == "en":
        return plain
    # في العربية: الهمزات حرف واحد، و«ال» لا تحدد الحرف، والمصطلحات اللاتينية بعد العربية
    plain = re.sub(r"^ال", "", re.sub("[أإآ]", "ا", plain))
    return f"\uffff{plain}" if plain[:1].isascii() else plain


def load_glossary(source):
    rows = [line.split("|") for line in source.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    return [dict(zip(("lesson", "heading", "en", "ar"), row)) for row in rows]


def definitions(entry, docs, problems):
    """يعيد تعريف المصطلح بكل لغة: الفقرة نفسها بترتيبها في الشرح العربي والإنجليزي."""
    headings = {}
    for lang in ("en", "ar"):
        path = docs / lang / entry["lesson"]
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        headings[lang] = [(h, f"{h} {rest}" if not mark else rest)
                          for h, mark, rest in PARAGRAPH.findall(section(text, SECTION[lang][0]))]
    names = [h for h, _ in headings["en"]]
    if entry["heading"] not in names or len(headings["en"]) != len(headings["ar"]):
        problems.append(f"data/glossary.psv: '{entry['heading']}' not found in the explanation of {entry['lesson']}")
        return None
    index = names.index(entry["heading"])
    folder = entry["lesson"].split("/")[0]
    # إن لم تذكر الجملة الأولى المصطلح فهي تمهيد، فنضم الثانية؛ والترجمة جملة بجملة فالعدد نفسه للغتين
    root = re.sub(r"^the |\s*\(.*\)$", "", entry["heading"].lower().replace("`", ""))
    count = 1 if root in sentences(headings["en"][index][1], 1).lower() else 2
    return {lang: relink(sentences(headings[lang][index][1], count), folder) for lang in ("en", "ar")}


def glossary_page(entries, titles, lang):
    t, other = TEXT[lang], "en" if lang == "ar" else "ar"
    lines = [f"[{t['home']}](README.md) · [{t['other']}](../{other}/{GLOSSARY})", "", f"# {t['glossary']}", "",
             t["glossary_intro"].format(n=len(entries))]
    letter = None
    for entry in sorted(entries, key=lambda e: sort_key(LATIN_NOTE.sub("", e[lang]), lang)):
        name, translation = LATIN_NOTE.sub("", entry[lang]), LATIN_NOTE.sub("", entry[other])
        first = sort_key(name, lang).lstrip("\uffff")[:1].upper()
        if first != letter:
            letter = first
            lines += ["", f"## {letter}", ""]
        lesson = f"[{t['lesson']}: {titles[entry['lesson']][lang]}]({entry['lesson']})"
        note = f" ({translation})" if translation != name else ""
        lines.append(f"- **{name}**{note}: {entry['definition'][lang]} {lesson}")
    return "\n".join(lines) + "\n"


def references_page(modules, docs, lang):
    t, other = TEXT[lang], "en" if lang == "ar" else "ar"
    seen, body = set(), []
    for m in modules:
        items = []
        for l in m.lessons:
            path = docs / lang / m.folder / l.file
            if not path.exists():
                continue
            for line, url in REFERENCE.findall(section(path.read_text(encoding="utf-8"), SECTION[lang][1])):
                if url not in seen:
                    seen.add(url)
                    items.append(f"- {line} · [{t['lesson']}]({m.folder}/{l.file})")
        if items:
            body += ["", f"## {m.number}. {m.title[lang]}", "", *items]
    head = [f"[{t['home']}](README.md) · [{t['other']}](../{other}/{REFERENCES})", "", f"# {t['references']}", "",
            t["references_intro"].format(n=len(seen))]
    return "\n".join(head + body) + "\n"


def pages(modules, docs, source):
    """يعيد ({المسار: المحتوى}, [المشكلات]) للملحقين بلغتيهما."""
    titles = {f"{m.folder}/{l.file}": l.title for m in modules for l in m.lessons}
    problems, entries = [], []
    for entry in load_glossary(source):
        entry["definition"] = definitions(entry, docs, problems)
        if entry["definition"]:
            entries.append(entry)
    result = {}
    for lang in ("ar", "en"):
        result[docs / lang / GLOSSARY] = glossary_page(entries, titles, lang)
        result[docs / lang / REFERENCES] = references_page(modules, docs, lang)
    return result, problems
