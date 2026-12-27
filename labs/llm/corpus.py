"""تجهيز النصوص: تنظيف، وحذف المكرر، وتقسيم ثابت بالبصمة."""
import hashlib
import re
import unicodedata

TATWEEL = "\u0640"
DIACRITICS = re.compile("[\u064b-\u0652\u0670]")   # التشكيل: نحذفه لأن معظم النصوص لا تستخدمه
SENTENCE_END = tuple(".!?؟")
SPACES = re.compile(r"[^\S\n]+")                     # كل مسافة عدا السطر الجديد: نحافظ على الفقرات


def clean(text, *, keep_diacritics=False, sentences_only=True):
    """توحيد الحروف والمسافات، مع الحفاظ على الفقرات.

    NFKC يحوّل أشكال العرض العربية إلى الحروف الأصلية.
    sentences_only: قاعدة C4، نُبقي السطر إذا انتهى بعلامة نهاية جملة. يحذف هذا العناوين والقوائم
    وأسطر التصنيفات مثل «مواليد 1993» و«References» دون قائمة نكتبها بأيدينا.
    """
    text = unicodedata.normalize("NFKC", text).replace(TATWEEL, "")
    if not keep_diacritics:
        text = DIACRITICS.sub("", text)
    lines = (SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line and (not sentences_only or line.endswith(SENTENCE_END)))


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def deduplicate(texts):
    """يحذف النسخ المتطابقة بعد التنظيف، ويحافظ على الترتيب."""
    seen = set()
    for text in texts:
        key = fingerprint(text)
        if key not in seen:
            seen.add(key)
            yield text


def shingles(text, n=5):
    words = text.split()
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def jaccard(a, b):
    a, b = shingles(a), shingles(b)
    return len(a & b) / len(a | b)


def is_valid(key, share=0.01):
    """يضع الوثيقة في التحقق إذا وقعت بصمة مفتاحها في أول `share`. يبقى القرار ثابتًا مهما أضفت."""
    return int(fingerprint(str(key))[:8], 16) / 16 ** 8 < share


def read_parquet(path, limit_chars):
    """يقرأ عمودي id وtext من ملف ويكيبيديا حتى يبلغ عدد الحروف الحد. pyarrow مطلوب هنا فقط."""
    import pyarrow.parquet as pq
    total = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["id", "text"], batch_size=2000):
        for key, text in zip(batch.column("id").to_pylist(), batch.column("text").to_pylist()):
            yield key, text
            total += len(text)
            if total >= limit_chars:
                return
