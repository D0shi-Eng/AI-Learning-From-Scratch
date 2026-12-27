"""Tokenizer من نوع BPE على مستوى البايت، يعمل مع العربية والإنجليزية."""
import heapq
import json
import re
from collections import Counter

# نقسم النص إلى كلمات قبل الدمج: لا يعبر أي رمز حدود كلمة. المسافة تلتصق بالكلمة التي بعدها
PIECES = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\w\s]+|\s+")


def pieces(text):
    return PIECES.findall(text)


def merge(word, pair, new):
    out, i = [], 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class Tokenizer:
    def __init__(self, merges=()):
        # الرموز 0 إلى 255 هي البايتات، وكل دمج يضيف رمزًا جديدًا
        self.merges = {tuple(pair): 256 + i for i, pair in enumerate(merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new in self.merges.items():
            self.vocab[new] = self.vocab[a] + self.vocab[b]
        self.cache = {}

    @property
    def size(self):
        return 256 + len(self.merges)

    @classmethod
    def train(cls, text, size, report=None):
        """يكرر: ادمج أكثر زوج متجاور شيوعًا في رمز جديد.

        لا نعيد العد بعد كل دمج: نحدّث فقط الكلمات التي فيها الزوج المدموج، ونحفظ العدادات في كومة.
        """
        counted = Counter(tuple(p.encode("utf-8")) for p in pieces(text))
        words, counts = [list(w) for w in counted], list(counted.values())
        pairs, where = Counter(), {}
        for i, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pairs[pair] += counts[i]
                where.setdefault(pair, set()).add(i)
        heap = [(-c, pair) for pair, c in pairs.items()]
        heapq.heapify(heap)
        merges = []
        while 256 + len(merges) < size and heap:
            count, best = heapq.heappop(heap)
            if pairs.get(best, 0) != -count or count == 0:
                continue                                  # قيمة قديمة في الكومة: تجاهلها
            new = 256 + len(merges)
            merges.append(best)
            changed = set()
            for i in where.pop(best):
                old = words[i]
                for pair in zip(old, old[1:]):
                    pairs[pair] -= counts[i]
                    changed.add(pair)
                words[i] = list(merge(tuple(old), best, new))
                for pair in zip(words[i], words[i][1:]):
                    pairs[pair] += counts[i]
                    where.setdefault(pair, set()).add(i)
                    changed.add(pair)
            pairs.pop(best, None)
            for pair in changed - {best}:
                if pairs[pair] > 0:
                    heapq.heappush(heap, (-pairs[pair], pair))
            if report and len(merges) in report:
                report[len(merges)](cls(merges))
        return cls(merges)

    @classmethod
    def train_slowly(cls, text, size):
        """النسخة الواضحة: تعيد عد كل الأزواج بعد كل دمج. نستخدمها لنتأكد أن السريعة تعطي النتيجة نفسها."""
        words = Counter(tuple(p.encode("utf-8")) for p in pieces(text))
        merges = []
        while 256 + len(merges) < size:
            pairs = Counter()
            for word, count in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += count
            if not pairs:
                break
            best = min(pairs, key=lambda p: (-pairs[p], p))      # التعادل يُحسم بقاعدة ثابتة
            merges.append(best)
            words = Counter({merge(w, best, 256 + len(merges) - 1): c for w, c in words.items()})
        return cls(merges)

    def encode_piece(self, piece):
        word = self.cache.get(piece)
        if word is None:
            word = tuple(piece.encode("utf-8"))
            while len(word) > 1:
                # ندمج دائمًا الزوج الذي تعلمناه أولًا، كما حدث في التدريب
                ranked = [(self.merges[p], p) for p in zip(word, word[1:]) if p in self.merges]
                if not ranked:
                    break
                new, pair = min(ranked)
                word = merge(word, pair, new)
            self.cache[piece] = word
        return word

    def encode(self, text):
        return [t for p in pieces(text) for t in self.encode_piece(p)]

    def decode(self, tokens):
        return b"".join(self.vocab[t] for t in tokens).decode("utf-8", errors="replace")

    def save(self, path):
        path.write_text(json.dumps({"merges": list(self.merges)}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text(encoding="utf-8"))["merges"])
