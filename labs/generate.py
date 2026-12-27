import argparse
import json
import random
from pathlib import Path
from train import softmax

parser = argparse.ArgumentParser()
parser.add_argument("model",type=Path)
parser.add_argument("--seed",type=int,default=7)
args = parser.parse_args()
rng = random.Random(args.seed)
model = json.loads(args.model.read_text(encoding="utf-8"))
words = model["vocab"]
for _ in range(5):
    result = []
    current = "<s>"
    for step in range(10):
        probs = softmax(model["weights"][words.index(current)])
        for reserved in ("<s>", "<unk>"):
            probs[words.index(reserved)] = 0
        current = rng.choices(words,weights=probs)[0]
        if current=="</s>":
            break
        result.append(current)
    print(" ".join(result) or "[empty]")
