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
# الاختصارات (i.e. وe.g. وet al. وvs.) لا تنهي الجملة
SENTENCE_END = re.compile(r"(?<!\bi\.e)(?<!\be\.g)(?<!\bal)(?<!\bvs)[.?!؟](?=\s|$)")
NUMBERED = re.compile(r"^\d+\. (.+)$", re.M)
URL = re.compile(r"\]\((https?://[^)\s]+)\)")
# بداية تدل على أن الجملة تعتمد على ما قبلها في الدرس، فلا تصلح تعريفًا مستقلًا
DEPENDENT = re.compile(r"^(It|This|These|That|But|So)\b")
LINK = re.compile(r"\]\((?![a-z]+:|#)([^)\s]+)\)")
NOTE = re.compile(r"\s*\([^)]*\)$")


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
    # العمودان الاختياريان الأخيران تعريف مكتوب يحل محل المستخرج حين لا تصلح فقرة الدرس وحدها
    return [dict(zip(("lesson", "heading", "en", "ar", "define_en", "define_ar"), row)) for row in rows]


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
    result = {}
    for lang in ("en", "ar"):
        if entry.get(f"define_{lang}"):
            result[lang] = entry[f"define_{lang}"]
            continue
        heading, paragraph = headings[lang][index]
        # إن لم تذكر الجملة الأولى المصطلح فهي تمهيد فنضم الثانية، وما ينتهي بنقطتين يكمله ما بعده
        root = re.sub(r"^(the |ال)|\s*\(.*\)$", "", heading.lower().replace("`", ""))
        count = 1 if root in sentences(paragraph, 1).lower() else 2
        while sentences(paragraph, count).endswith(":") and sentences(paragraph, count) != paragraph:
            count += 1
        text = relink(sentences(paragraph, count), folder)
        result[lang] = text[:1].upper() + text[1:]
    where = f"data/glossary.psv: '{entry['heading']}'"
    if not all(result.values()) or any(d.endswith(":") for d in result.values()):
        problems.append(f"{where}: incomplete definition, add one in the last two columns")
    elif DEPENDENT.match(result["en"]):
        problems.append(f"{where}: definition depends on the lesson's context, add one in the last two columns")
    return result


def glossary_page(entries, titles, lang):
    t, other = TEXT[lang], "en" if lang == "ar" else "ar"
    lines = [f"[{t['home']}](README.md) · [{t['other']}](../{other}/{GLOSSARY})", "", f"# {t['glossary']}", "",
             t["glossary_intro"].format(n=len(entries))]
    letter = None
    for entry in sorted(entries, key=lambda e: sort_key(NOTE.sub("", e[lang]), lang)):
        name, translation = NOTE.sub("", entry[lang]), NOTE.sub("", entry[other])
        first = sort_key(name, lang).lstrip("\uffff")[:1].upper()
        if first != letter:
            letter = first
            lines += ["", f"## {letter}", ""]
        lesson = f"[{t['lesson']}: {titles[entry['lesson']][lang]}]({entry['lesson']})"
        note = f" ({translation})" if translation.lower() != name.lower() else ""
        lines.append(f"- **{name}**{note}: {entry['definition'][lang]} {lesson}")
    return "\n".join(lines) + "\n"


def references_page(modules, docs, lang, problems):
    """كل مرجع مرة واحدة تحت أول وحدة ذكرته، ومعه روابط كل الدروس التي تستشهد به."""
    t, other = TEXT[lang], "en" if lang == "ar" else "ar"
    cited, first_module = {}, {}
    for m in modules:
        for l in m.lessons:
            path = docs / lang / m.folder / l.file
            if not path.exists():
                continue
            for line in NUMBERED.findall(section(path.read_text(encoding="utf-8"), SECTION[lang][1])):
                url = URL.search(line)
                if not url and "](" in line:
                    continue  # رابط داخلي إلى صفحة في الدورة، لا مرجع خارجي
                if not url:
                    problems.append(f"{path.relative_to(docs.parent)}: reference without a link: {line[:60]}")
                    continue
                cited.setdefault(url.group(1), [line.rstrip(".")]).append(f"{m.folder}/{l.file}")
                first_module.setdefault(url.group(1), m)
    body = []
    for m in modules:
        items = [f"- {lines[0]} · " + " · ".join(f"[{t['lesson']}]({lesson})" for lesson in dict.fromkeys(lines[1:]))
                 for url, lines in cited.items() if first_module[url] is m]
        if items:
            body += ["", f"## {m.number}. {m.title[lang]}", "", *items]
    head = [f"[{t['home']}](README.md) · [{t['other']}](../{other}/{REFERENCES})", "", f"# {t['references']}", "",
            t["references_intro"].format(n=len(cited))]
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
        result[docs / lang / REFERENCES] = references_page(modules, docs, lang, problems)
    return result, problems
