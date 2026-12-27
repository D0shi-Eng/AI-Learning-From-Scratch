"""الضبط الدقيق للنموذج المدرّب: بيانات تعليمات بقناع، وLoRA، وتكميم 4 بت، وDPO، والتقطير."""
import math
import random

import numpy as np

import torch
from torch import nn
from torch.nn import functional as F

END = 0                                                 # نفس فاصل الوثائق في التدريب المسبق: النموذج يعرف أن النص ينتهي عنده
NAMES = {("ar", "ar"): "العربية", ("ar", "en"): "الإنجليزية", ("en", "ar"): "Arabic", ("en", "en"): "English"}


def prompt(question):
    return f"### Q\n{question}\n### A\n"


def language_task(text, text_lang, ask_lang):
    """ما لغة النص؟ الجواب بلغة السؤال، فالمهمة تختبر فهم التعليمات لا اللغة وحدها."""
    question = f"ما لغة هذا النص؟ {text}" if ask_lang == "ar" else f"Which language is this text? {text}"
    return question, NAMES[(ask_lang, text_lang)]


def count_task(words, ask_lang):
    question = f"كم كلمة في: {' '.join(words)}" if ask_lang == "ar" else f"How many words in: {' '.join(words)}"
    return question, str(len(words))


def make_tasks(sentences, n, seed):
    """sentences: {"ar": [...], "en": [...]}. ينتج n مثالًا من المهمتين بلغتي السؤال."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        text_lang, ask_lang = rng.choice(("ar", "en")), rng.choice(("ar", "en"))
        sentence = rng.choice(sentences[text_lang])
        if rng.random() < 0.5:
            out.append(language_task(" ".join(sentence.split()[:12]), text_lang, ask_lang))
        else:
            out.append(count_task(rng.sample(sentence.split(), rng.randint(2, 6)), ask_lang))
    return out


def encode(tokenizer, question, answer, context):
    """الرموز والقناع: نحسب الخسارة على الجواب ورمز النهاية فقط، لا على السؤال."""
    q, a = tokenizer.encode(prompt(question)), tokenizer.encode(answer) + [END]
    ids = (q + a)[: context + 1]
    mask = ([0] * len(q) + [1] * len(a))[: context + 1]
    return ids, mask


def batch(examples, tokenizer, context, device="cpu"):
    rows = [encode(tokenizer, q, a, context) for q, a in examples]
    length = max(len(ids) for ids, _ in rows)
    ids = torch.zeros(len(rows), length, dtype=torch.long)
    mask = torch.zeros(len(rows), length)
    for i, (x, m) in enumerate(rows):
        ids[i, : len(x)], mask[i, : len(m)] = torch.tensor(x), torch.tensor(m, dtype=torch.float)
    return ids[:, :-1].to(device), ids[:, 1:].to(device), mask[:, 1:].to(device)


def token_logprobs(model, x, y):
    logits = model(x).float()
    return -F.cross_entropy(logits.transpose(1, 2), y, reduction="none")


def masked_loss(model, x, y, mask):
    return -(token_logprobs(model, x, y) * mask).sum() / mask.sum()


@torch.no_grad()
def answer(model, tokenizer, question, steps=8, device="cpu"):
    tokens = torch.tensor([tokenizer.encode(prompt(question))], device=device)
    out = model.generate(tokens, steps, temperature=0)[0, tokens.shape[1]:].tolist()
    return tokenizer.decode(out[: out.index(END)] if END in out else out).strip()


def accuracy(model, tokenizer, examples, device="cpu"):
    model.eval()
    hits = sum(answer(model, tokenizer, q, device=device) == a for q, a in examples)
    model.train()
    return hits / len(examples)


class LoRALinear(nn.Module):
    """طبقة مجمدة زائد تعديل صغير منخفض الرتبة: W x + (B A x) * alpha / r. B يبدأ صفرًا فلا يتغير شيء في البداية."""

    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merged(self):
        """طبقة عادية واحدة بالأوزان المدموجة: لا تكلفة إضافية عند الاستخدام."""
        layer = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        layer.weight.data = self.base_weight() + self.B @ self.A * self.scale
        if self.base.bias is not None:
            layer.bias.data = self.base.bias.data.clone()
        return layer.to(self.A.device)

    def base_weight(self):
        return self.base.weight.data if isinstance(self.base, nn.Linear) else self.base.dequantize()


def add_lora(model, rank=8, alpha=16, targets=("qkv", "out")):
    model.requires_grad_(False)
    for block in model.blocks:
        for name in targets:
            setattr(block.attention, name, LoRALinear(getattr(block.attention, name), rank, alpha).to(model.head.weight.device))
    return [p for p in model.parameters() if p.requires_grad]


def merge_lora(model):
    for block in model.blocks:
        for name in ("qkv", "out"):
            layer = getattr(block.attention, name)
            if isinstance(layer, LoRALinear):
                setattr(block.attention, name, layer.merged())
    return model


# مستويات NF4: تقسيم التوزيع الطبيعي إلى 16 جزءًا متساوي الاحتمال، لأن الأوزان موزعة تقريبًا طبيعيًا
NF4 = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])


def quantize(weight, levels=NF4, block=64):
    """كل 64 وزنًا تُقسم على أكبرها، ثم يُحفظ رقم أقرب مستوى (4 بت) ومقياس واحد للكتلة."""
    flat = weight.reshape(-1, block)
    scale = flat.abs().amax(1, keepdim=True)
    codes = ((flat / scale).unsqueeze(-1) - levels.to(weight.device)).abs().argmin(-1).to(torch.uint8)
    return codes, scale


def dequantize(codes, scale, shape, levels=NF4):
    return (levels.to(scale.device)[codes.long()] * scale).reshape(shape)


class Linear4bit(nn.Module):
    """طبقة أوزانها محفوظة بـ4 بت، وتُفك عند كل استخدام. لا تتعلم: هي الأساس المجمد في QLoRA."""

    def __init__(self, linear, block=64):
        super().__init__()
        self.in_features, self.out_features, self.shape = linear.in_features, linear.out_features, linear.weight.shape
        codes, scale = quantize(linear.weight.data, block=block)
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.data.clone(), requires_grad=False)

    def dequantize(self):
        return dequantize(self.codes, self.scale, self.shape)

    def forward(self, x):
        return F.linear(x, self.dequantize().to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


def to_4bit(model, targets=("qkv", "out")):
    for block in model.blocks:
        for name in targets:
            setattr(block.attention, name, Linear4bit(getattr(block.attention, name)))
    return model


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1):
    """DPO: ارفع احتمال الجواب المفضل مقارنة بالمرفوض، بالنسبة إلى ما كان عليه النموذج المرجعي."""
    margin = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean(), (margin > 0).float().mean()


def sequence_logprob(model, x, y, mask):
    return (token_logprobs(model, x, y) * mask).sum(1)


def distillation_loss(student_logits, teacher_logits, temperature=2.0):
    """KL من توزيع المعلم إلى توزيع الطالب، بعد تنعيم الاثنين بدرجة الحرارة."""
    t = temperature
    return F.kl_div(F.log_softmax(student_logits / t, -1), F.log_softmax(teacher_logits / t, -1),
                    log_target=True, reduction="batchmean") * t * t


def sentences(tokenizer, folder, words=8):
    """جمل من ملفات التحقق، لكل لغة، نصفها لبناء أمثلة التدريب ونصفها للاختبار. النموذج لم يتدرب عليها مسبقًا."""
    out = {}
    for lang in ("ar", "en"):
        text = tokenizer.decode(np.fromfile(folder / f"valid_{lang}.bin", dtype=np.uint16).tolist())
        out[lang] = [s.strip() for doc in text.split("\x00") for s in doc.replace("\n", ". ").split(". ") if len(s.split()) >= words]
    half = {lang: len(s) // 2 for lang, s in out.items()}
    return {lang: s[: half[lang]] for lang, s in out.items()}, {lang: s[half[lang]:] for lang, s in out.items()}


def tune(model, params, examples, tokenizer, steps=600, lr=1e-3, batch_size=32, device="cpu", seed=0):
    """حلقة الضبط بالتعليمات: دفعات عشوائية، وخسارة على الجواب فقط."""
    optimizer = torch.optim.AdamW(params, lr=lr)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(steps):
        x, y, mask = batch([examples[i] for i in rng.integers(0, len(examples), batch_size)], tokenizer, model.config.context, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = masked_loss(model, x, y, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def task_data(tokenizer, folder, train_size=4000, test_size=300):
    """أمثلة التدريب والاختبار من جمل مختلفة، فلا يرى النموذج جملة الاختبار في التدريب."""
    train_sentences, test_sentences = sentences(tokenizer, folder)
    return make_tasks(train_sentences, train_size, 0), make_tasks(test_sentences, test_size, 1)


def by_task(model, tokenizer, examples, device="cpu"):
    """الدقة لكل مهمة ولغة سؤال، لأن المتوسط يخفي المهمة الضعيفة."""
    groups = {}
    for question, expected in examples:
        kind = ("language" if question.startswith(("ما لغة", "Which")) else "count") + ("-ar" if question[0] > "z" else "-en")
        groups.setdefault(kind, []).append(answer(model, tokenizer, question, device=device) == expected)
    return {k: round(sum(v) / len(v), 2) for k, v in sorted(groups.items())}
