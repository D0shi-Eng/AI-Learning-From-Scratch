"""مكتبتا الرسم والمعادلات تُنسخان داخل الموقع، فلا يعتمد ظهورهما على خادم خارجي عند القارئ.

الإصدار والبصمة مثبتان: ملف تالف أو مبدَّل يوقف البناء.
"""
import hashlib
import io
import re
import tarfile
import urllib.request

MERMAID = ("https://unpkg.com/mermaid@12.4.1/dist/mermaid.min.js",
           "9b5293fd4b93ee841010d1089147c585d2a29a7f9605070d2a0d8d3c32f90820")  # pragma: allowlist secret
KATEX = ("https://registry.npmjs.org/katex/-/katex-0.16.47.tgz",
         "ad2d1ab2f7fcc227019784320e8a2c5218ff6bb333b36df4136d10365ae29375")  # pragma: allowlist secret
KATEX_FILES = re.compile(r"package/dist/(katex\.min\.(?:css|js)|contrib/auto-render\.min\.js|fonts/[\w-]+\.woff2)")
THEME_URL = "https://unpkg.com/mermaid@12/dist/mermaid.min.js"  # العنوان الذي يطلبه قالب Zensical

# في الصفحة العربية ترث التسمية اتجاه اليمين فتنقلب رموز مثل __getitem__()؛ التسمية الخالية من العربية تُكتب من اليسار
# وننتظر الخط (3 ثوانٍ على الأكثر) لأن Mermaid يقيس الصناديق قبل الرسم، وقياسها بخط آخر يقص النص
# والحد الأدنى للعرض يجعل الرسم العريض يُسحب أفقيًا على الجوال بدل أن يصغر نصه حتى لا يُقرأ
LABELS = r"""
{ const render = mermaid.render;
  mermaid.render = async (...args) => {
    await Promise.race([Promise.allSettled(["ا", "a"].map((text) => document.fonts.load('16px "IBM Plex Sans Arabic"', text))),
                        new Promise((done) => setTimeout(done, 3000))]);
    const out = await render(...args);
    out.svg = out.svg.replace(/<p>(?!(?:(?!<\/p>).)*[\u0600-\u06ff])/gs, '<p dir="ltr">')
      .replace(/max-width: ([\d.]+)px/, (all, width) => `${all}; min-width: ${width * 0.6}px`); return out; }; }
"""


def fetch(url, digest, cache):
    path = cache / digest[:16]
    data = path.read_bytes() if path.exists() else urllib.request.urlopen(url, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"checksum mismatch: {url}")
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def install(folder, cache):
    """يكتب المكتبتين في folder قبل بناء الموقع."""
    folder.mkdir(parents=True)
    (folder / "mermaid.min.js").write_bytes(fetch(*MERMAID, cache) + LABELS.encode())
    with tarfile.open(fileobj=io.BytesIO(fetch(*KATEX, cache))) as archive:
        for member in archive:
            if match := KATEX_FILES.fullmatch(member.name):
                target = folder / match[1]
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())


def localize(text, url):
    """يوجّه القالب إلى نسختنا. تغيّر القالب يوقف البناء بدل أن يعيد الاعتماد على الخادم الخارجي بصمت."""
    if text.count(THEME_URL) != 1:
        raise ValueError("the theme no longer loads Mermaid from the expected address")
    return text.replace(THEME_URL, url)
