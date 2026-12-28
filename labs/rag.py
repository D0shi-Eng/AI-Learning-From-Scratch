"""أدوات بحث نصي صغيرة لدروس الوحدة 21: يقرأ دروس هذا المرجع نفسه نصًا للبحث، ويقطعها، ويرتبها بـBM25."""
import math
import re
from collections import Counter
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
WORD = re.compile(r"[a-z0-9]+")


def words(text):
    """كلمات إنجليزية صغيرة الأحرف؛ تكفي للبحث في النسخة الإنجليزية من المرجع."""
    return WORD.findall(text.lower())


def load_lessons(lang="en", skip=()):
    """كل درس مكتوب: (المعرف، العنوان، النص). صفحات «قيد الإعداد» (README) لا تدخل، وskip يستبعد وحدات كاملة."""
    lessons = []
    for path in sorted((DOCS / lang).glob("*/*.md")):
        if path.name == "README.md" or path.parent.name in skip:
            continue
        text = path.read_text(encoding="utf8")
        lessons.append((f"{path.parent.name}/{path.stem}", text.split("\n", 1)[0].lstrip("# ").strip(), text))
    return lessons


def chunk(text, size=200, overlap=50):
    """قطع من size كلمة تتداخل بـoverlap كلمة، كي لا تنقسم فكرة بين قطعتين دون أن تظهر كاملة في إحداهما."""
    tokens = text.split()
    step = size - overlap
    return [" ".join(tokens[start:start + size]) for start in range(0, max(len(tokens) - overlap, 1), step)]


def course_chunks(size=200, before="21"):
    """قطع نثرية من وحدات المرجع التي قبل before: كتل الكود تُحذف لأنها لا تصلح جملًا للجواب، والوحدات اللاحقة لا تدخل كي تبقى نتائج دروس RAG ثابتة."""
    return [(key, part) for key, _, text in load_lessons() if key < before
            for part in chunk(re.sub(r"`{3}.*?`{3}", " ", text, flags=re.S), size, size // 4)]


class BM25:
    """ترتيب كلاسيكي للنصوص: كلمة نادرة تساوي أكثر، وتكرارها يفيد بتشبع، والنص الطويل لا يُكافأ لطوله."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(words(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / len(self.lengths)
        frequency = Counter(word for d in self.docs for word in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in frequency.items()}
        self.k1, self.b = k1, b

    def score(self, query, i):
        doc, norm = self.docs[i], self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
        return sum(self.idf[w] * doc[w] * (self.k1 + 1) / (doc[w] + norm) for w in words(query) if w in doc)

    def search(self, query, k=5):
        """أفضل k نصوص: قائمة (الرقم، الدرجة) من الأعلى."""
        ranked = sorted(((self.score(query, i), i) for i in range(len(self.docs))), reverse=True)[:k]
        return [(i, s) for s, i in ranked]


# أسئلة بصياغة مختلفة عن نص الدروس عمدًا، ولكل سؤال الدرس الذي يجيب عنه؛ هي مجموعة التقييم الثابتة لدروس RAG
QUESTIONS = [
    ("why does a model that memorised its training data fail on new data", "05-machine-learning/04-overfitting"),
    ("how do I stop information from the test set leaking into training", "04-data/04-splits-and-leakage"),
    ("how does a small sliding filter find edges in a picture", "08-computer-vision/02-convolutions"),
    ("why is generating text faster when we keep the keys and values of earlier tokens", "11-llms/04-kv-cache"),
    ("how many gigabytes does a 7 billion parameter model need in 4-bit", "20-infrastructure/02-vram-math"),
    ("how are frequent pairs of characters merged into new tokens", "09-nlp/04-bpe-from-scratch"),
    ("why does the agent store past steps and train on random batches of them", "15-reinforcement-learning/04-deep-q-networks"),
    ("how does a generator network fool a discriminator", "12-generative-ai/03-gans"),
    ("how does adding noise and learning to remove it generate images", "12-generative-ai/04-diffusion"),
    ("how can I train only small low-rank matrices instead of the whole model", "17-fine-tuning/04-lora"),
    ("why do language models state false facts with confidence", "11-llms/08-hallucinations"),
    ("how does temperature change which word the model picks", "11-llms/02-sampling-and-temperature"),
    ("how are gradients passed backwards through the layers with the chain rule", "06-neural-networks/05-backpropagation"),
    ("how do images and captions end up in one shared space", "14-multimodal/02-clip"),
    ("how do I turn sound into a picture of frequencies over time", "13-audio/02-spectrograms"),
    ("is the difference between two models real or just luck", "18-evaluation/06-statistical-significance"),
    ("how do I commit and push my code to a remote repository", "00-start-here/04-git-and-github"),
    ("how does a small draft model speed up a big one", "11-llms/09-speculative-decoding"),
    ("why do we split a big model's weights across several GPUs", "20-infrastructure/05-distributed-training"),
    ("how does a forest of trees vote on an answer", "05-machine-learning/07-random-forest-and-boosting"),
]


def score_rankings(rank, questions=QUESTIONS):
    """rank(سؤال) تعيد معرفات دروس مرتبة. النتيجة: نسبة الصواب في المركز الأول، وفي أول خمسة، ومتوسط مقلوب الترتيب (MRR)."""
    first = top5 = reciprocal = 0.0
    for question, wanted in questions:
        keys = list(dict.fromkeys(rank(question)))             # قطع الدرس نفسه تُعد مرة واحدة
        position = keys.index(wanted) + 1 if wanted in keys else 0
        first += position == 1
        top5 += 0 < position <= 5
        reciprocal += 1 / position if position else 0
    n = len(questions)
    return {"hit@1": first / n, "hit@5": top5 / n, "MRR": reciprocal / n}
