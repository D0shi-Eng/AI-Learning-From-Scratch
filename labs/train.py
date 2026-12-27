"""نموذج لغوي يتنبأ بالكلمة التالية من كلمة واحدة."""
import argparse
import json
import math
import random
from pathlib import Path

def pairs(lines):
    for line in lines:
        words = ["<s>", *line.split(), "</s>"]
        yield from zip(words, words[1:])

def softmax(row):
    peak = max(row)
    values = [math.exp(v-peak) for v in row]
    total = sum(values)
    return [v/total for v in values]

def train(folder, epochs=30, output=None):
    def read(split):
        lines = (folder/f"{split}.txt").read_text(encoding="utf-8-sig").splitlines()
        return [" ".join(s.split()) for s in lines if s.strip()]
    training, valid, test = map(read, ("train","valid","test"))
    if not all((training,valid,test)):
        raise ValueError("Empty split")
    if any(set(a)&set(b) for a,b in [(training,valid),(training,test),(valid,test)]):
        raise ValueError("Duplicate across splits")
    if any(w in {"<s>","</s>","<unk>"} for s in training+valid+test for w in s.split()):
        raise ValueError("Reserved token")
    # نبني القاموس من التدريب وحده
    vocab = sorted({w for s in training for w in s.split()} | {"<s>","</s>","<unk>"})
    if len(vocab)>500:
        raise ValueError("Use fewer than 498 unique words for this small CPU lab")
    ids = {w:i for i,w in enumerate(vocab)}
    def encode(lines):
        return [(ids.get(x,ids["<unk>"]),ids.get(y,ids["<unk>"])) for x,y in pairs(lines)]
    samples, dev = encode(training), encode(valid)
    rng = random.Random(42)
    weights = [[rng.uniform(-.01,.01) for _ in vocab] for _ in vocab]
    def loss(data):
        return -sum(math.log(max(softmax(weights[x])[y],1e-30)) for x,y in data)/len(data)
    initial = best = loss(dev)
    saved = [row[:] for row in weights]
    print(f"vocab={len(vocab)} parameters={len(vocab)**2} initial_valid={best:.4f}")
    for epoch in range(1,epochs+1):
        rng.shuffle(samples)
        for x,y in samples:
            # مشتقة الخسارة تساوي الاحتمال ناقص مؤشر الإجابة الصحيحة
            for j,p in enumerate(softmax(weights[x])):
                weights[x][j] -= .3*(p-int(j==y))
        score = loss(dev)
        if score<best:
            best, saved = score, [row[:] for row in weights]
        if epoch in (1,5,10,epochs):
            print(f"epoch={epoch} train={loss(samples):.4f} valid={score:.4f}")
    weights = saved
    held = encode(test)
    print(f"best_valid={best:.4f} test={loss(held):.4f} unknown_targets={sum(y==ids['<unk>'] for _,y in held)}")
    if output:
        output.parent.mkdir(exist_ok=True,parents=True)
        output.write_text(json.dumps(dict(vocab=vocab,weights=weights)),encoding="utf-8")
    return initial,best

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--out",type=Path,default=Path("runs/model.json"))
    args = parser.parse_args()
    train(args.folder,args.epochs,args.out)
