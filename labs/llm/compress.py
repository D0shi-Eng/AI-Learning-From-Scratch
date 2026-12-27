"""ضغط النموذج بعد تدريبه: تكميم RTN وGPTQ وAWQ للأوزان، والتقليم بالمقدار."""
import torch


def linears(model):
    """الطبقات الخطية داخل الكتل. نترك مصفوفة الرموز المربوطة بالإخراج كما هي لأن أخطاءها تمس كل رمز."""
    for i, block in enumerate(model.blocks):
        for name, layer in (("qkv", block.attention.qkv), ("out", block.attention.out),
                            ("up", block.mlp[0]), ("down", block.mlp[2])):
            yield f"{i}.{name}", layer


def quantize_rtn(w, bits=4, group=64):
    """تقريب لأقرب مستوى (RTN) متماثل: مقياس لكل مجموعة من الأعمدة. يعيد الأوزان بعد الفك."""
    qmax = 2 ** (bits - 1) - 1
    g = w.reshape(w.shape[0], -1, group)
    scale = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
    return ((g / scale).round().clamp(-qmax - 1, qmax) * scale).reshape(w.shape)


@torch.no_grad()
def calibrate(model, batches):
    """يجمع لكل طبقة H = 2 XᵀX / n ومتوسط |x| لكل قناة دخل، من دفعات معايرة صغيرة."""
    stats, hooks = {}, []
    for name, layer in linears(model):
        stats[name] = {"H": 0, "act": 0, "n": 0}

        def hook(module, inputs, output, s=stats[name]):
            x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
            s["H"] = s["H"] + 2 * x.T @ x
            s["act"] = s["act"] + x.abs().sum(0)
            s["n"] += x.shape[0]
        hooks.append(layer.register_forward_hook(hook))
    for x in batches:
        model(x)
    for h in hooks:
        h.remove()
    return {k: {"H": v["H"] / v["n"], "act": v["act"] / v["n"]} for k, v in stats.items()}


def gptq(w, H, bits=4, group=64, damp=0.01):
    """GPTQ: يكمم عمودًا عمودًا، ويوزع خطأ كل عمود على الأعمدة التالية بحسب معكوس H، فيعوضه الباقي."""
    W, H = w.clone().float(), H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead], W[:, dead] = 1, 0
    H += damp * torch.diag(H).mean() * torch.eye(len(H), device=H.device)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    qmax, Q = 2 ** (bits - 1) - 1, torch.zeros_like(W)
    for i in range(W.shape[1]):
        if i % group == 0:
            scale = W[:, i:i + group].abs().amax(1).clamp(min=1e-8) / qmax
        q = (W[:, i] / scale).round().clamp(-qmax - 1, qmax) * scale
        Q[:, i] = q
        W[:, i + 1:] -= ((W[:, i] - q) / U[i, i]).unsqueeze(1) * U[i, i + 1:].unsqueeze(0)
    return Q.to(w.dtype)


def output_error(w, q, H):
    """خطأ مخرج الطبقة على بيانات المعايرة: tr((W-Q) H (W-Q)ᵀ)، لا خطأ الأوزان نفسها."""
    d = (w - q).float()
    return (d @ H * d).sum().item()


def awq(w, H, act, bits=4, group=64, grid=20):
    """AWQ: يكبر أعمدة القنوات النشطة قبل التكميم ثم يقسمها بعده، فتُحفظ أدق. يبحث عن أفضل أس للتكبير."""
    best = None
    for alpha in torch.linspace(0, 1, grid + 1).tolist():
        s = act.clamp(min=1e-5) ** alpha
        s = s / (s.max() * s.min()).sqrt()
        q = quantize_rtn(w * s, bits, group) / s
        err = output_error(w, q, H)
        if best is None or err < best[0]:
            best = (err, q)
    return best[1]


def prune(w, sparsity):
    """التقليم بالمقدار: تصفير أصغر الأوزان قيمة مطلقة بالنسبة المطلوبة."""
    k = int(w.numel() * sparsity)
    if k == 0:
        return w.clone()
    threshold = w.abs().flatten().kthvalue(k).values
    return torch.where(w.abs() > threshold, w, torch.zeros_like(w))
