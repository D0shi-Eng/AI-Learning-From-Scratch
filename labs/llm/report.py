"""قياس النموذج بعد التدريب: خط Bigram الأساسي، والخسارة لكل لغة، وعينات مولدة."""
import json
from pathlib import Path

import numpy as np
import torch

from labs.llm.model import GPT, Config
from labs.llm.tokenizer import Tokenizer
from labs.llm.train import evaluate


def load(checkpoint, device="cpu"):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = GPT(Config(**json.loads(state["config"]))).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state["step"]


def bigram_loss(train, valid, vocab, smoothing=0.1):
    """خسارة نموذج يعرف الرمز السابق فقط، بعدّ الأزواج في التدريب. التنعيم يمنع احتمال صفر لزوج لم يظهر."""
    counts = np.zeros((vocab, vocab), dtype=np.float32)
    np.add.at(counts, (train[:-1].astype(np.int64), train[1:].astype(np.int64)), 1)
    counts += smoothing
    probability = counts[valid[:-1].astype(np.int64), valid[1:].astype(np.int64)] / counts.sum(1)[valid[:-1].astype(np.int64)]
    return float(-np.log(probability).mean())


def language_losses(model, folder, device="cpu"):
    read = lambda name: np.fromfile(folder / f"{name}.bin", dtype=np.uint16)
    return {lang: round(evaluate(model, read(f"valid_{lang}"), model.config.context, device), 3) for lang in ("ar", "en")}


def samples(model, tokenizer, prompts, steps=40, seed=0, device="cpu"):
    generator = torch.Generator(device).manual_seed(seed)
    for prompt in prompts:
        tokens = torch.tensor([tokenizer.encode(prompt)], device=device)
        out = model.generate(tokens, steps, temperature=0.8, top_k=50, generator=generator)
        yield tokenizer.decode(out[0].tolist()).split("\x00")[0]          # نتوقف عند فاصل الوثائق


def tokenizer_of(folder):
    return Tokenizer.load(Path(folder) / "tokenizer.json")
