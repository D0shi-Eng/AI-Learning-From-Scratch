"""أداة الدورة: python tools/course.py build | check | run [تصفية] | record تصفية | site

build  تكتب الفهارس وأشرطة التنقل من curriculum.psv
check  تتأكد من تطابق اللغتين والأقسام والروابط وحداثة الفهارس
run    تشغّل كل كود داخل الدروس وتقارن مخرجاته بالمكتوب
record تكتب المخرجات الفعلية في الدروس المطابقة للتصفية
site   تبني الموقع بلغتيه في site/

القاموس وفهرس المراجع يُولَّدان من الدروس عبر appendix.py (المصطلحات المختارة في data/glossary.psv).
"""
import json
import os
import re
import shutil
import subprocess
import sys
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    from tools import appendix, vendor  # عند الاستيراد من الاختبارات
except ImportError:
    import appendix, vendor  # عند التشغيل المباشر: python tools/course.py

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
REPO = "https://github.com/D0shi-Eng/AI-Learning-From-Scratch"
BASE = os.environ.get("SITE_BASE", "")  # مثل /AI-Learning-From-Scratch عند النشر على GitHub Pages
MIN_WORDS = 800
GLOSSARY = ROOT / "data" / "glossary.psv"
LANGS = ("ar", "en")
Module = namedtuple("Module", "number folder title part lessons")
Lesson = namedtuple("Lesson", "file title needs")

PARTS = {
    "A": {"ar": "أ. من الصفر", "en": "A. From zero"},
    "B": {"ar": "ب. الأساس", "en": "B. Foundations"},
    "C": {"ar": "ج. المجالات", "en": "C. Fields of AI"},
    "D": {"ar": "د. درّب نموذجك", "en": "D. Train your model"},
    "E": {"ar": "هـ. البناء والبحث", "en": "E. Build and research"},
}
NEEDS = {
    "read": {"ar": "📖 قراءة", "en": "📖 Reading"},
    "cpu": {"ar": "🟢 أي جهاز", "en": "🟢 Any computer"},
    "colab": {"ar": "🟡 Colab", "en": "🟡 Colab"},
    "gpu": {"ar": "🔴 بطاقة رسومية", "en": "🔴 GPU"},
}
TEXT = {
    "ar": dict(home="الفهرس", other="English", prev="السابق", next="التالي", soon="قيد الإعداد", lesson="الدرس",
               needs="تحتاج", state="الحالة", ready="جاهز", contents="منهج الدورة", tour="الجولة السريعة",
               tagline="من أول سطر Python إلى نموذج درّبته بنفسك.", start="ابدأ الدرس الأول",
               progress="الجاهز الآن: {done} من {total} درسًا.", module="الوحدة",
               site="تعلّم الذكاء الاصطناعي من الصفر", projects="مشاريع التخرج"),
    "en": dict(home="Contents", other="العربية", prev="Previous", next="Next", soon="In progress", lesson="Lesson",
               needs="You need", state="Status", ready="Ready", contents="Course contents", tour="Quick tour",
               tagline="From your first line of Python to a model you trained yourself.", start="Start the first lesson",
               progress="Ready now: {done} of {total} lessons.", module="Module",
               site="AI Learning From Scratch", projects="Capstone projects"),
}
SECTIONS = {
    "ar": ["ماذا ستتعلم", "المشكلة", "مثال من الحياة", "الفكرة بالرسم", "الشرح", "أخطاء شائعة", "تمارين", "الخلاصة", "المراجع"],
    "en": ["What you will learn", "The problem", "An everyday example", "The idea in a picture", "Explanation",
           "Common mistakes", "Exercises", "Summary", "References"],
}
NAV = re.compile(r"<!-- nav -->.*?<!-- /nav -->\n*", re.S)
LINK = re.compile(r"\]\(([^)\s]+)\)")
CODE = re.compile(r"(<!-- skip:[^>]*-->\n)?```python\n(.*?)```(?:\n+```text\n(.*?)```)?", re.S)


WORKERS = 4  # عدد الصفحات التي تعمل معًا


def load(path=ROOT / "curriculum.psv"):
    modules = []
    for row in path.read_text(encoding="utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        cells = row.lstrip("=").split("|")
        if row.startswith("="):
            number, folder, ar, en, part = cells
            modules.append(Module(number, f"{number}-{folder}", {"ar": ar, "en": en}, part, []))
        else:
            slug, ar, en, needs = cells
            lessons = modules[-1].lessons
            lessons.append(Lesson(f"{len(lessons)+1:02}-{slug}.md", {"ar": ar, "en": en}, needs))
    return modules


def written(modules, lang):
    return [(m, l) for m in modules for l in m.lessons if (DOCS / lang / m.folder / l.file).exists()]


def outputs(modules, problems=None):
    """يعيد {المسار: المحتوى} لكل ما هو مولَّد، دون كتابته، ليستخدمه build وcheck معًا.
    مشكلات الملاحق تُضاف إلى problems إن أُعطيت."""
    result = {}
    total = sum(len(m.lessons) for m in modules)
    for lang in LANGS:
        t, other = TEXT[lang], LANGS[1 - LANGS.index(lang)]
        ready = written(modules, lang)
        done = {(m.folder, l.file) for m, l in ready}
        for i, (m, l) in enumerate(ready):
            path = DOCS / lang / m.folder / l.file
            links = [f"[{t['home']}](README.md)", f"[{t['other']}](../../{other}/{m.folder}/{l.file})"]
            for step, key in ((-1, "prev"), (1, "next")):
                if 0 <= i + step < len(ready):
                    nm, nl = ready[i + step]
                    links.append(f"[{t[key]}: {nl.title[lang]}](../{nm.folder}/{nl.file})")
            nav = f"<!-- nav -->\n{' · '.join(links)}\n<!-- /nav -->\n"
            body = NAV.sub("", path.read_text(encoding="utf-8")).strip()
            result[path] = f"{nav}\n{body}\n\n{nav}"

        first = f"{ready[0][0].folder}/{ready[0][1].file}"
        # علامتا hero تعليقان لا يظهران في GitHub، ويحوّلهما site إلى لوحة الواجهة
        page = ["<!-- hero -->", f"# {t['site']}", t["tagline"], t["progress"].format(done=len(ready), total=total),
                f"[{t['start']}]({first}) [{t['tour']}](quick-tour/README.md) [{t['other']}](../{other}/README.md)",
                "<!-- /hero -->",
                " · ".join([f"**[{t['projects']}](projects.md)**"] + [f"**[{appendix.TEXT[lang][key]}]({page})**"
                           for key, page in (("glossary", appendix.GLOSSARY), ("references", appendix.REFERENCES))])]
        for part, names in PARTS.items():
            rows = [f"| {t['module']} | {t['ready']} |", "|---|---|"]
            for m in (m for m in modules if m.part == part):
                count = sum((m.folder, l.file) in done for l in m.lessons)
                rows.append(f"| [{m.number}. {m.title[lang]}]({m.folder}/README.md) | {count}/{len(m.lessons)} |")
                lessons = [f"| {t['lesson']} | {t['needs']} | {t['state']} |", "|---|---|---|"]
                for n, l in enumerate(m.lessons, 1):
                    ok = (m.folder, l.file) in done
                    title = f"[{l.title[lang]}]({l.file})" if ok else l.title[lang]
                    lessons.append(f"| {n}. {title} | {NEEDS[l.needs][lang]} | {'✅ ' + t['ready'] if ok else '🚧 ' + t['soon']} |")
                head = f"[{t['home']}](../README.md) · [{t['other']}](../../{other}/{m.folder}/README.md)"
                result[DOCS / lang / m.folder / "README.md"] = (
                    f"<!-- nav -->\n{head}\n<!-- /nav -->\n\n# {m.number}. {m.title[lang]}\n\n" + "\n".join(lessons) + "\n")
            page += [f"## {names[lang]}", "\n".join(rows)]
        result[DOCS / lang / "README.md"] = "\n\n".join(page) + "\n"
    pages, found = appendix.pages(modules, DOCS, GLOSSARY)
    result.update(pages)
    if problems is not None:
        problems += found
    return result


def build(modules):
    for path, content in outputs(modules).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")


def broken_links(page):
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
    for target in LINK.findall(text):
        if not re.match(r"[a-z]+:|#", target) and not (page.parent / target.split("#")[0]).exists():
            yield target


def shape(text):
    """بنية الدرس التي يجب أن تتطابق بين اللغتين."""
    return {"headings": len(re.findall(r"^##+ ", text, re.M)), "code": len(CODE.findall(text)),
            "diagrams": text.count("```mermaid"), "solutions": text.count("<details"),
            "links": sorted(set(re.findall(r"\((https?://[^)\s]+)\)", text)))}


def check(modules):
    problems = []
    for path, content in outputs(modules, problems).items():
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            problems.append(f"{path.relative_to(ROOT)}: generated content is stale, run build")
    known = {(m.folder, l.file) for m in modules for l in m.lessons}
    for lang in LANGS:
        for path in (DOCS / lang).glob("[0-9]*/[0-9]*.md"):
            if (path.parent.name, path.name) not in known:
                problems.append(f"{path.relative_to(ROOT)}: not listed in curriculum.psv")
    for m in modules:
        for l in m.lessons:
            texts = {}
            for lang in LANGS:
                path = DOCS / lang / m.folder / l.file
                if not path.exists():
                    continue
                text = texts[lang] = NAV.sub("", path.read_text(encoding="utf-8"))
                name = path.relative_to(ROOT)
                if not text.startswith(f"# {l.title[lang]}\n"):
                    problems.append(f"{name}: title differs from curriculum.psv")
                found = re.findall(r"^## (.+)$", text, re.M)
                problems += [f"{name}: missing section '{s}'" for s in SECTIONS[lang] if s not in found]
                if len(text.split()) < MIN_WORDS:
                    problems.append(f"{name}: {len(text.split())} words, minimum {MIN_WORDS}")
                if text.count("<details") < 3:
                    problems.append(f"{name}: fewer than 3 solved exercises")
            if len(texts) == 1:
                problems.append(f"{m.folder}/{l.file}: exists in one language only")
            elif texts and shape(texts["ar"]) != shape(texts["en"]):
                problems.append(f"{m.folder}/{l.file}: languages differ {shape(texts['ar'])} {shape(texts['en'])}")
    for page in [*ROOT.glob("*.md"), *DOCS.rglob("*.md")]:
        problems += [f"{page.relative_to(ROOT)}: broken link {target}" for target in broken_links(page)]
        # مسار مثل D:/data يعمل على جهاز الكاتب وحده
        problems += [f"{page.relative_to(ROOT)}: machine path {path}"
                     for path in re.findall(r"\b[A-Z]:/[^\s\"')]*", page.read_text(encoding="utf-8"))]
    return problems


def execute(path):
    """يشغّل كتل Python في الصفحة تباعًا كبرنامج واحد. يعيد [(الكتلة، المخرج الفعلي)] أو نص الخطأ."""
    blocks = [block for block in CODE.finditer(path.read_text(encoding="utf-8")) if not block[1]]
    if not blocks:
        return []
    mark = "\x1e"
    script = f"\nprint({mark!r}, end='')\n".join(block[2] for block in blocks)
    # الصفحات تعمل بالتوازي: لو فتحت كل صفحة خيوطًا بعدد النوى لتزاحمت وتجاوزت المهلة.
    # والنماذج الصغيرة في الدروس لا تكسب شيئًا بعد خيطين، بل تبطؤ بالتزاحم على الأجهزة الكبيرة
    threads = str(max(1, min(2, (os.cpu_count() or 1) // WORKERS)))
    env = {"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads,
           **os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg", "PYTHONPATH": str(ROOT)}
    with TemporaryDirectory() as folder:
        file = Path(folder, "lesson.py")
        file.write_text(script, encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, file], cwd=folder, env=env, capture_output=True, encoding="utf-8", timeout=120)
        except subprocess.TimeoutExpired:
            return "code took more than 120 s"
    if done.returncode:
        return done.stderr.strip()[-600:]
    clean = lambda text: "\n".join(line.rstrip() for line in text.strip("\n").splitlines())
    return [(block, clean(got)) for block, got in zip(blocks, done.stdout.split(mark))]


def run_page(path):
    name, result = path.relative_to(ROOT), execute(path)
    if isinstance(result, str):
        return [f"{name}: {result}"]
    return [f"{name}: block {n} printed\n{got}\n--- but the page says\n{block[3]}"
            for n, (block, got) in enumerate(result, 1) if got != (block[3] or "").strip("\n")]


def record_page(path):
    """يكتب المخرج الفعلي في كل كتلة text موجودة. راجع الفرق بعينك قبل حفظه."""
    result = execute(path)
    if isinstance(result, str):
        return [f"{path.relative_to(ROOT)}: {result}"]
    text = path.read_text(encoding="utf-8")
    for block, got in reversed(result):
        if block[3] is not None:
            text = f"{text[:block.start(3)]}{got}\n{text[block.end(3):]}"
    path.write_text(text, encoding="utf-8", newline="\n")
    return run_page(path)  # يكشف مخرجًا لا تليه كتلة text ملاصقة


def record(modules, text):
    return run(modules, text, record_page)


def run(modules, text="", action=run_page):
    pages = [p for lang in LANGS for m, l in written(modules, lang)
             if text in (p := DOCS / lang / m.folder / l.file).as_posix()]
    with ThreadPoolExecutor(WORKERS) as pool:
        problems = [x for found in pool.map(action, pages) for x in found]
    print(f"ran {len(pages)} pages")
    return problems


def site(modules):
    work, out = ROOT / ".build", ROOT / "site"
    for folder in (work, out):
        shutil.rmtree(folder, ignore_errors=True)
    for lang in LANGS:
        t = TEXT[lang]
        source = work / lang
        shutil.copytree(DOCS / lang, source)
        shutil.copytree(ROOT / "assets", source / "assets")
        vendor.install(source / "assets" / "vendor", ROOT / ".cache" / "vendor")
        for page in source.rglob("*.md"):
            text = NAV.sub("", page.read_text(encoding="utf-8"))
            up = "../" * len(page.relative_to(source).parts)
            # الروابط التي تخرج من مجلد اللغة: اللغة الأخرى صفحة في الموقع، والباقي ملفات في GitHub
            for other in LANGS:
                text = re.sub(rf"\]\({re.escape(up)}{other}/([^)]*?)(?:README)?(?:\.md)?\)", rf"]({BASE}/{other}/\1)", text)
            text = re.sub(rf"\]\({re.escape(up)}\.\./([^)]+)\)", rf"]({REPO}/blob/develop/\1)", text)
            text = text.replace("<!-- hero -->", '<div class="hero" markdown="1">').replace("<!-- /hero -->", "</div>")
            page.write_text(text.replace("<details>", '<details markdown="1">'), encoding="utf-8")
        nav = [{t["contents"]: "README.md"}, {t["tour"]: "quick-tour/README.md"}, {t["projects"]: "projects.md"},
               {appendix.TEXT[lang]["glossary"]: appendix.GLOSSARY}, {appendix.TEXT[lang]["references"]: appendix.REFERENCES}]
        for part, names in PARTS.items():
            nav.append({names[lang]: [
                {f"{m.number}. {m.title[lang]}": [f"{m.folder}/README.md"] + [
                    {l.title[lang]: f"{m.folder}/{l.file}"} for w, l in written([m], lang)]}
                for m in modules if m.part == part]})
        config = {
            "site_name": t["site"], "docs_dir": lang, "site_dir": f"out/{lang}", "nav": nav, "repo_url": REPO,
            "theme": {"language": lang, "features": ["navigation.tabs", "navigation.indexes", "navigation.top",
                                                      "navigation.footer", "content.code.copy", "search.highlight"],
                      # الألوان كلها في assets/site.css؛ custom يترك للقالب الهيكل فقط
                      "font": {"text": "IBM Plex Sans Arabic", "code": "IBM Plex Mono"},
                      "palette": [{"scheme": "default", "primary": "custom", "accent": "custom",
                                   "toggle": {"icon": "lucide/sun", "name": "Dark"}},
                                  {"scheme": "slate", "primary": "custom", "accent": "custom",
                                   "toggle": {"icon": "lucide/moon", "name": "Light"}}]},
            "extra": {"alternate": [{"name": "العربية", "link": f"{BASE}/ar/", "lang": "ar"},
                                    {"name": "English", "link": f"{BASE}/en/", "lang": "en"}]},
            "extra_css": ["assets/site.css", "assets/vendor/katex.min.css"],
            "extra_javascript": ["assets/katex.js", "assets/vendor/katex.min.js",
                                 "assets/vendor/contrib/auto-render.min.js"],
            "markdown_extensions": [
                "attr_list", "md_in_html", "tables", "toc", {"pymdownx.arithmatex": {"generic": True}},
                "pymdownx.highlight", {"pymdownx.superfences": {"custom_fences": [
                    {"name": "mermaid", "class": "mermaid", "format": "pymdownx.superfences.fence_code_format"}]}}],
        }
        # JSON مجموعة جزئية من YAML، فلا نحتاج مكتبة لكتابة الإعدادات
        file = work / f"{lang}.yml"
        file.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "zensical", "build", "-f", str(file)], cwd=work, check=True)
        for bundle in (work / "out" / lang / "assets" / "javascripts").glob("bundle.*.js"):
            url = f"{BASE}/{lang}/assets/vendor/mermaid.min.js"
            bundle.write_text(vendor.localize(bundle.read_text(encoding="utf-8"), url), encoding="utf-8", newline="")
    # Zensical لا يكتب خارج مجلد الإعدادات، فننقل الناتج بعد البناء
    shutil.move(work / "out", out)
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>AI Learning From Scratch</title>'
        "<script>location.replace(navigator.language.startsWith('ar') ? 'ar/' : 'en/')</script>"
        '<a href="ar/">العربية</a> · <a href="en/">English</a>', encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    command, *rest = sys.argv[1:] or [""]
    if command not in ("build", "check", "run", "record", "site"):
        sys.exit(__doc__)
    problems = globals()[command](load(), *rest) or []
    print(*problems, sep="\n")
    print(f"{command}: {len(problems)} problems")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
