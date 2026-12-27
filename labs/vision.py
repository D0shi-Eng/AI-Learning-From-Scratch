"""تصنيف خطوط في صور من تسعة بكسلات: قاعدة يدوية ثم شبكة تتعلم."""
import math
import random


def predict(pixels):
    """قاعدة مكتوبة باليد: لا يوجد هنا أي تعلم."""
    rows = [sum(pixels[i:i+3]) for i in (0,3,6)]
    cols = [sum(pixels[i::3]) for i in range(3)]
    if max(rows) == max(cols):
        return "uncertain"
    return "horizontal" if max(rows) > max(cols) else "vertical"


def dataset():
    """ستة خطوط نظيفة، و36 نسخة أضيف إلى كل منها بكسل واحد. الأفقي = 1."""
    clean = [([int(i//3 == k) for i in range(9)], 1) for k in range(3)]
    clean += [([int(i%3 == k) for i in range(9)], 0) for k in range(3)]
    noisy = [([1 if i == j else v for i,v in enumerate(x)], y)
             for x,y in clean for j in range(9) if not x[j]]
    return clean, noisy


def sigmoid(z):
    return 1/(1+math.exp(-max(-60, min(60, z))))


def forward(model, x):
    hidden, out = model
    # دون طبقة مخفية يصبح النموذج عصبونًا واحدًا يرى البكسلات مباشرة
    h = [math.tanh(sum(w*v for w,v in zip(row, x+[1]))) for row in hidden] or x
    return h, sigmoid(sum(w*v for w,v in zip(out, h+[1])))


def train(hidden=6, steps=2000, rate=0.3, seed=1):
    """تدريب على الصور النظيفة فقط."""
    rng = random.Random(seed)
    samples = dataset()[0]
    layer = [[rng.uniform(-1,1) for _ in range(10)] for _ in range(hidden)]
    out = [rng.uniform(-1,1) for _ in range((hidden or 9)+1)]
    for _ in range(steps):
        x,y = rng.choice(samples)
        h,p = forward((layer,out), x)
        error = p-y
        for j,row in enumerate(layer):
            # نحسب التدرج قبل تعديل وزن المخرج، ومشتقة tanh هي 1-h²
            slope = error*out[j]*(1-h[j]**2)
            for i,v in enumerate(x+[1]):
                row[i] -= rate*slope*v
        for j,v in enumerate(h+[1]):
            out[j] -= rate*error*v
    return layer, out


def accuracy(model, samples):
    return sum((forward(model,x)[1] > .5) == bool(y) for x,y in samples)/len(samples)


if __name__ == "__main__":
    for sample in ("000111000","010010010","100010001","010111010"):
        print(*[sample[i:i+3] for i in (0,3,6)], predict(list(map(int,sample))), sep="\n")
    clean, noisy = dataset()
    for hidden,name in ((0,"one neuron"),(6,"6 hidden neurons")):
        model = train(hidden)
        print(f"{name}: train={accuracy(model,clean):.2f} unseen={accuracy(model,noisy):.2f}")
