<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/09-merge-and-publish.md) · [Previous: Forgetting and continual learning](../17-fine-tuning/08-continual-learning.md) · [Next: Why evaluation matters more than training](../18-evaluation/01-why-evaluate.md)
<!-- /nav -->

# Merging and publishing a model

## What you will learn

- Merging LoRA into the model and checking that the merge changed nothing.
- Saving the weights in the safetensors format with a fingerprint.
- The model card: what someone using your model must know.

## The problem

Tuning is done. You have a base model, a LoRA update and numbers in your notebook. If you sent both files to a colleague, they would need your code to combine them, and they would need to know what data the model was trained on and where it fails. The ordinary `torch.save` format uses pickle, so loading a file from an unknown source can run code on their machine. This lesson turns the result into something you can publish safely.

## An everyday example

A new medicine is not enough by being effective. It needs a sealed package proving it was not tampered with, and a leaflet saying what is in it, who it suits and when not to use it. The fingerprint is the seal, and the model card is the leaflet.

## The idea in a picture

```mermaid
flowchart TB
    B["Base + LoRA"] -->|"merge"| M["One model"]
    M --> C{"Same outputs?"}
    C -->|"yes"| S["model.safetensors + sha256"]
    S --> R["README: model card"]
    R --> P["Publish"]
```

## Explanation

**Merging and checking.** `merge_lora` computes $W + BA\alpha/r$ for each layer and puts an ordinary layer in its place. We do not trust the merge without a check: we pass the same input through the model before and after merging and compare the largest difference in logits. The difference must be within floating-point error only, and then we measure accuracy again.

**safetensors.** A format that holds only arrays with their names and shapes, plus a small text dictionary of metadata. It cannot carry code, so loading it is safe, and it is faster because it reads straight from disk. It is the default format at Hugging Face today. Note: our model ties the output matrix to the token matrix, and safetensors refuses to save two arrays that share memory, so we save one and restore the tie after loading.

**The fingerprint.** We compute the file's sha256 and publish it with it. Whoever downloads the file computes it and compares, and knows the file did not change on the way.

**The model card.** A README that comes with the weights, holding: what the model is, its size and settings, the data and its licence, how it was trained and tuned, the results in numbers with how they were measured, the known limits, and unsuitable uses. For our model the limits are clear: it counts words wrongly in about a third of cases, the Wikipedia text is licensed CC BY-SA, and it is not fit for any real use. Writing the limits is not modesty; it is what stops others from using the model where it does harm.

**Where to publish?** The Hugging Face Hub is the usual place: a repository with the file, the card and the tokenizer. Publishing is the model owner's decision and needs their account and key, so we do not do it in this lesson; we prepare the whole folder so it can be uploaded as is.

## Work it out by hand

Our model has 10,101,760 parameters. In float32 the file is about $10.1 \times 10^6 \times 4 = 40.4$ million bytes. Had we not dropped the tied matrix we would store the token matrix twice: $8192 \times 320 = 2{,}621{,}440$ extra numbers, 10.5 million extra bytes, a quarter of the file.

## Try it in code

```python
import hashlib, json, tempfile, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from labs.llm.finetune import add_lora, merge_lora
from labs.llm.model import GPT, Config

torch.manual_seed(0)
config = Config(vocab=300, context=32, width=48, layers=2, heads=4)
model = GPT(config)
add_lora(model)
for p in model.parameters():
    if p.requires_grad:
        p.data.normal_(0, 0.05)   # as if trained
x = torch.randint(0, 300, (2, 16))
before = model(x)
merged = merge_lora(model)
print("difference after merge below 1e-5:", (merged(x) - before).abs().max().item() < 1e-5)

folder = Path(tempfile.mkdtemp())
weights = {k: v for k, v in merged.state_dict().items() if k != "head.weight"}
save_file(weights, folder / "model.safetensors", metadata={"config": json.dumps(config.__dict__)})
digest = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
print("files:", sorted(p.name for p in folder.iterdir()), "sha256 length:", len(digest))

restored = GPT(config)
missing = restored.load_state_dict(load_file(folder / "model.safetensors"), strict=False)
print("missing keys:", missing.missing_keys, "tied again:", restored.head.weight is restored.tokens.weight)
print("same outputs after reload:", torch.allclose(restored(x), merged(x)))
```

```text
difference after merge below 1e-5: True
files: ['model.safetensors'] sha256 length: 64
missing keys: ['head.weight'] tied again: True
same outputs after reload: True
```

The merge changed the outputs by floating-point error only. The only key missing after loading is the output matrix, which is tied to the token matrix and needs no saving. Now the real model: we tune it with LoRA, merge, save and write its card, then load it from the file and measure its accuracy.

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import hashlib, json, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from labs.llm.finetune import accuracy, add_lora, merge_lora, task_data, tune
from labs.llm.model import GPT, Config
from labs.llm.report import load, tokenizer_of

data, out = Path("datasets/tokens"), Path("runs/publish")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
model, _ = load("runs/10m/best.pt", "cuda")
torch.manual_seed(0)
tune(model, add_lora(model), train, tok, lr=1e-3, device="cuda")
x = torch.tensor([tok.encode("### Q\nWhich language is this text? hello\n### A\n")], device="cuda")
with torch.no_grad():
    before = model(x)
    merged = merge_lora(model).eval()
    print(f"largest difference after merge: {(merged(x) - before).abs().max().item():.1e}")
score = accuracy(merged, tok, test, "cuda")

out.mkdir(parents=True, exist_ok=True)
weights = {k: v.float().cpu().contiguous() for k, v in merged.state_dict().items() if k != "head.weight"}
save_file(weights, out / "model.safetensors", metadata={"config": json.dumps(merged.config.__dict__)})
tok.save(out / "tokenizer.json")
digest = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
(out / "README.md").write_text(f"""# Bilingual 10M instruction model (teaching model)
- 10,101,760 parameters, GPT decoder, context 256, BPE vocabulary of 8192 trained on Arabic and Simple English Wikipedia (CC BY-SA 4.0).
- Pre-trained for 14,000 steps, then LoRA-tuned (rank 8) on two generated tasks: text language and word count.
- Test accuracy on 300 held-out examples: {score:.3f}. Counting is the weak task.
- Not fit for any real use. Answers short questions in the fixed `### Q / ### A` format only.
- model.safetensors sha256: {digest}
""", encoding="utf-8")

restored = GPT(Config(**json.loads(json.dumps(merged.config.__dict__))))
restored.load_state_dict(load_file(out / "model.safetensors"), strict=False)
restored.cuda().eval()
print(f"files: {sorted(p.name for p in out.iterdir())}")
print(f"size: {(out / 'model.safetensors').stat().st_size / 1e6:.1f} MB")
print(f"accuracy merged={score:.3f} reloaded={accuracy(restored, tok, test, 'cuda'):.3f}")
```

```text
largest difference after merge: 1.2e-05
files: ['README.md', 'model.safetensors', 'tokenizer.json']
size: 40.4 MB
accuracy merged=0.837 reloaded=0.837
```

Accuracy after loading from the file is the same as before saving, and the size roughly matches the hand calculation. The folder is ready to upload; the decision and the account belong to the model's owner.

## Common mistakes

- **Publishing without checking the merge.** A small error in the scale $\alpha/r$ silently breaks the model.
- **Loading pickle files from unknown sources.** Use safetensors.
- **Forgetting the tokenizer.** The weights are useless without the very same tokenizer.
- **A card without limits and licences.** Users know neither the model's limits nor its data's terms.
- **Publishing numbers not measured on the published copy itself.** Measure after loading from the file.

## Exercises

**1.** A seven-billion-parameter model in bfloat16. Roughly how large is its file?

<details>
<summary>Solution</summary>

$7 \times 10^9 \times 2 = 14$ gigabytes, usually split into several safetensors files with an index.

</details>

**2.** Why measure accuracy after loading and not only before saving?

<details>
<summary>Solution</summary>

Because saving errors (a missing key, a lost tie, a different number type) only show in the loaded copy, which is the one people will use.

</details>

**3.** Write three limits our model's card must state.

<details>
<summary>Solution</summary>

It miscounts in about a third of cases; it understands only the `### Q / ### A` template; it was trained on Wikipedia alone, so it knows no events after November 2023, and its data is licensed CC BY-SA.

</details>

## Summary

- Merge LoRA and check that the outputs changed only by floating-point error.
- Save with safetensors because it carries no code, and publish a sha256 fingerprint.
- The model card states the data, licences, results and limits.
- Measure the copy loaded from the file; publishing is the owner's decision.

## References

1. Hugging Face, [safetensors](https://huggingface.co/docs/safetensors/index)
2. Mitchell et al. (2018), [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
3. Hugging Face, [Model Cards](https://huggingface.co/docs/hub/model-cards)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/09-merge-and-publish.md) · [Previous: Forgetting and continual learning](../17-fine-tuning/08-continual-learning.md) · [Next: Why evaluation matters more than training](../18-evaluation/01-why-evaluate.md)
<!-- /nav -->
