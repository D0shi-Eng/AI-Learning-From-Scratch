"""مدرّب النموذج: دفعات عشوائية من ملف رموز، AdamW، إحماء ثم تناقص، ونقاط حفظ كاملة.

python -m labs.llm.train --data D:/AI-LEARNING/datasets/tokens --size 1m --steps 3000 --out runs/1m
"""
import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from labs.llm.model import GPT, SIZES, Config


@dataclass
class Plan:
    steps: int = 3000
    batch: int = 32
    top: float = 3e-3
    warmup: int = 100
    decay: float = 0.1
    clip: float = 1.0
    every: int = 250
    seed: int = 0


def rate(step, plan):
    if step < plan.warmup:
        return plan.top * (step + 1) / plan.warmup
    progress = (step - plan.warmup) / max(1, plan.steps - plan.warmup)
    return plan.top * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))   # لا ينزل تحت 10% من القمة


def batches(tokens, context, batch, generator, device):
    starts = torch.randint(len(tokens) - context - 1, (batch,), generator=generator).tolist()
    chunk = torch.from_numpy(np.stack([tokens[s:s + context + 1] for s in starts]).astype(np.int64))
    chunk = chunk.to(device, non_blocking=True)
    return chunk[:, :-1], chunk[:, 1:]


def starts(length, context, count):
    """بدايات نوافذ ثابتة موزعة على الملف كله. لو أخذنا أول النوافذ فقط لقسنا أول لغة في الملف وحدها."""
    return np.linspace(0, length - context - 1, min(count, length // (context + 1))).astype(np.int64)


@torch.no_grad()
def evaluate(model, tokens, context, device, batches_=20, batch=32):
    """خسارة على نوافذ ثابتة، فالرقم نفسه في كل مرة."""
    model.eval()
    windows = np.stack([tokens[s:s + context + 1] for s in starts(len(tokens), context, batches_ * batch)])
    total = 0.0
    for part in np.array_split(windows, max(1, len(windows) // batch)):
        chunk = torch.from_numpy(part.astype(np.int64)).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            total += model(chunk[:, :-1], chunk[:, 1:])[1].item() * len(part)
    model.train()
    return total / len(windows)


def save(path, **state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)                          # استبدال دفعة واحدة: لا ملف نصف مكتوب


def fit(train_tokens, valid_tokens, config, plan, device="cpu", out=None, log=print):
    torch.manual_seed(plan.seed)
    model = GPT(config).to(device)
    decayed = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decayed, "weight_decay": plan.decay}, {"params": others, "weight_decay": 0.0}],
                                  lr=plan.top, betas=(0.9, 0.95), fused=device == "cuda")
    generator = torch.Generator().manual_seed(plan.seed)
    start, history, step = time.perf_counter(), [], 0
    if out and (out / "last.pt").exists():
        state = torch.load(out / "last.pt", weights_only=True)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"]); step, history = state["step"], json.loads(state["history"])
        log(f"resumed at step {step}")
    best = min((h["valid"] for h in history), default=math.inf)
    while step < plan.steps:
        for group in optimizer.param_groups:
            group["lr"] = rate(step, plan)
        x, y = batches(train_tokens, config.context, plan.batch, generator, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), plan.clip).item()
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"loss is not finite at step {step}")
        optimizer.step()
        step += 1
        if step % plan.every == 0 or step == plan.steps:
            valid = evaluate(model, valid_tokens, config.context, device)
            row = {"step": step, "train": round(loss.item(), 4), "valid": round(valid, 4), "norm": round(norm, 3),
                   "lr": round(rate(step - 1, plan), 6), "seconds": round(time.perf_counter() - start, 1)}
            history.append(row)
            if out:
                out.mkdir(parents=True, exist_ok=True)
                state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), generator=generator.get_state(),
                             step=step, history=json.dumps(history), config=json.dumps(model.describe()))
                save(out / "last.pt", **state)
                if valid < best:
                    best = valid
                    save(out / "best.pt", model=model.state_dict(), config=json.dumps(model.describe()), step=step)
            log(json.dumps(row))                         # بعد الحفظ: لو توقف البرنامج هنا فالنقطة محفوظة
    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--size", choices=SIZES, default="1m")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--top", type=float, default=3e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    read = lambda name: np.memmap(args.data / f"{name}.bin", dtype=np.uint16, mode="r")
    config = Config(**{**SIZES[args.size].__dict__, "vocab": json.loads((args.data / "meta.json").read_text())["vocab"]})
    plan = Plan(steps=args.steps, batch=args.batch, top=args.top)
    model, _ = fit(read("train"), read("valid"), config, plan, args.device, args.out)
    print(f"parameters={model.count()}")


if __name__ == "__main__":
    main()
