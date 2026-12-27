"""يحوّل ملفات ويكيبيديا إلى رموز: تنظيف، وحذف المكرر، وتقسيم، وتدريب Tokenizer، وكتابة train.bin وvalid.bin.

python -m labs.llm.prepare D:/AI-LEARNING/datasets/wikipedia D:/AI-LEARNING/datasets/tokens
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from labs.llm.corpus import clean, fingerprint, is_valid, read_parquet
from labs.llm.tokenizer import Tokenizer

FILES = {"ar": "20231101.ar-train-00004-of-00007.parquet", "en": "20231101.simple-train-00000-of-00001.parquet"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--chars", type=int, default=100_000_000, help="الحروف المقروءة من كل لغة")
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--sample", type=int, default=3_000_000, help="حروف تدريب Tokenizer من كل لغة")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start, stats, docs, samples = time.perf_counter(), {}, {"train": [], "valid_ar": [], "valid_en": []}, []
    for lang, name in FILES.items():
        raw = list(read_parquet(args.source / name, args.chars))
        cleaned = [(key, clean(text)) for key, text in raw]
        kept = [(k, t) for k, t in cleaned if len(t) >= 200]          # الصفحات القصيرة جدًا غالبًا قوائم أو تحويلات
        seen, rows = set(), []
        for key, text in kept:
            if (h := fingerprint(text)) not in seen:
                seen.add(h)
                rows.append((key, text))
        stats[lang] = {"read": len(raw), "raw_chars": sum(len(t) for _, t in raw), "long_enough": len(kept), "unique": len(rows), "chars": sum(len(t) for _, t in rows)}
        for key, text in rows:
            docs[f"valid_{lang}" if is_valid(f"{lang}:{key}") else "train"].append(text)
        # عينة متساوية من كل لغة، وإلا تعلم الـTokenizer لغة واحدة وقطّع الأخرى إلى بايتات
        samples.append("\n".join(t for k, t in rows if not is_valid(f"{lang}:{k}"))[: args.sample])
    tok = Tokenizer.train("\n".join(samples), args.vocab)
    tok.save(args.out / "tokenizer.json")
    for split, texts in docs.items():
        ids = []
        for text in texts:
            ids.extend(tok.encode(text))
            ids.append(0)                                            # البايت 0 لا يظهر في النص: نستخدمه فاصلًا بين الوثائق
        array = np.array(ids, dtype=np.uint16)
        array.tofile(args.out / f"{split}.bin")
        stats[split] = {"documents": len(texts), "tokens": len(array)}
    # ملف تحقق واحد للمدرّب، وملف لكل لغة لنقيس كل لغة وحدها
    with open(args.out / "valid.bin", "wb") as out:
        for lang in FILES:
            out.write((args.out / f"valid_{lang}.bin").read_bytes())
    stats.update(vocab=tok.size, seconds=round(time.perf_counter() - start),
                 tokenizer_sha256=hashlib.sha256((args.out / "tokenizer.json").read_bytes()).hexdigest()[:16])
    (args.out / "meta.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
