"""التوليد مع ذاكرة المفاتيح والقيم (KV cache): كل رمز جديد يحسب انتباهه هو فقط، لا النص كله من جديد."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def generate_cached(model, tokens, steps):
    """توليد جشع مطابق لـ model.generate(temperature=0)، لكنه يحفظ k وv لكل طبقة بدل إعادة حسابها."""
    cache = [None] * len(model.blocks)
    x, start = tokens, 0
    for _ in range(steps):
        h = model.tokens(x) + model.positions(torch.arange(start, start + x.shape[1], device=x.device))
        for i, block in enumerate(model.blocks):
            h = h + attend(block.attention, block.norm1(h), cache, i)
            h = h + block.mlp(block.norm2(h))
        nxt = model.head(model.norm(h[:, -1:])).argmax(-1)
        start += x.shape[1]
        tokens, x = torch.cat([tokens, nxt], 1), nxt
    return tokens


def attend(attention, x, cache, i):
    batch, length, width = x.shape
    q, k, v = (t.view(batch, length, attention.heads, -1).transpose(1, 2) for t in attention.qkv(x).split(width, 2))
    if cache[i] is not None:
        k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
    cache[i] = (k, v)
    # الرمز الجديد يرى كل ما سبقه، فلا قناع إلا في المرور الأول على السؤال كله
    y = F.scaled_dot_product_attention(q, k, v, is_causal=length > 1)
    return attention.out(y.transpose(1, 2).reshape(batch, length, width))
