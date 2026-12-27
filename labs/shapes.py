"""صور أشكال مصنوعة بأقنعتها وصناديقها: بيانات رؤية لا تحتاج إلى تنزيل."""
import numpy as np

KINDS = ("square", "circle", "triangle")


def draw(kind, size, rng):
    """يرسم شكلًا واحدًا بحجم وموضع عشوائيين، ويعيد القناع والصندوق (x0, y0, x1, y1) بالبكسل."""
    side = int(rng.integers(size // 4, size // 2 + 1))
    x0, y0 = (int(v) for v in rng.integers(0, size - side + 1, 2))
    yy, xx = np.mgrid[:size, :size]
    inside_x, inside_y = (xx >= x0) & (xx < x0 + side), (yy >= y0) & (yy < y0 + side)
    if kind == "square":
        mask = inside_x & inside_y
    elif kind == "circle":
        r = side / 2
        mask = (xx - x0 - r + .5) ** 2 + (yy - y0 - r + .5) ** 2 <= r * r
    else:
        # مثلث رأسه في منتصف الحافة العليا: العرض المسموح يكبر مع النزول
        half = (yy - y0 + 1) / side * side / 2
        mask = inside_y & (np.abs(xx - x0 - side / 2 + .5) <= half)
    ys, xs = np.nonzero(mask)
    return mask, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def dataset(n, size=32, seed=0, noise=0.1):
    """n صورة رمادية فيها شكل واحد: الصور [n,1,H,W]، والفئات، والصناديق مقسومة على الحجم، والأقنعة."""
    rng = np.random.default_rng(seed)
    images = rng.normal(0, noise, (n, 1, size, size)).astype(np.float32)
    labels = rng.integers(0, len(KINDS), n)
    boxes = np.zeros((n, 4), np.float32)
    masks = np.zeros((n, size, size), np.float32)
    for i, k in enumerate(labels):
        mask, box = draw(KINDS[k], size, rng)
        images[i, 0][mask] += 1.0
        masks[i], boxes[i] = mask, np.array(box) / size
    return images, labels, boxes, masks


def iou(a, b):
    """تقاطع على اتحاد لصندوقين أو مصفوفتي صناديق بصيغة (x0, y0, x1, y1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    h = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    area = lambda c: (c[..., 2] - c[..., 0]) * (c[..., 3] - c[..., 1])
    inter = w * h
    return inter / (area(a) + area(b) - inter)


def nms(boxes, scores, threshold=0.5):
    """يحتفظ بأعلى صندوق ثقة ويحذف ما يتداخل معه أكثر من العتبة، ثم يكرر."""
    order, keep = list(np.argsort(scores)[::-1]), []
    while order:
        best = order.pop(0)
        keep.append(int(best))
        order = [i for i in order if iou(boxes[best], boxes[i]) <= threshold]
    return keep
