<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/04-gguf-and-llama-cpp.md) · [Previous: GPTQ and AWQ](../19-optimization/03-gptq-and-awq.md) · [Next: Pruning](../19-optimization/05-pruning.md)
<!-- /nav -->

# GGUF and llama.cpp

## What you will learn

- What a GGUF file is and what is inside: metadata, tensor descriptions, and data.
- The names of quantisation types in llama.cpp such as Q4_K_M and Q8_0.
- Writing our model to a GGUF file and reading the header of a real one.

## The problem

A quantised model needs a program to run it. llama.cpp is the best known: written in C and C++, it runs on processors and on cards from every vendor, and reads models from a single file in the GGUF format. The single file carries everything needed: quantised weights, the tokenizer and the architecture settings. When you download a model such as "gemma-4-12B-it-Q4_K_M.gguf" you are downloading this format. This lesson opens it and shows what is inside.

## An everyday example

A book with an index page at the front: title, author and number of chapters, then a table saying where each chapter starts and how many pages it has. The reader reads the index first and then jumps straight to the chapter they want. The GGUF header is the index, and the program reads a tensor from its position directly without reading the whole file.

## The idea in a picture

```mermaid
flowchart TB
    M["GGUF · version 3 · tensor and key counts"] --> K["Keys: architecture, context, tokenizer"]
    K --> T["Per tensor: name, shape, type, offset"]
    T --> D["Data, each tensor aligned to 32 bytes"]
```

## Explanation

**Structure.** The file starts with the bytes `GGUF`, then the version number, the tensor count and the key count. Then keys and values: strings, numbers and arrays, such as `general.architecture` and `llama.context_length`, and the tokenizer's whole vocabulary. Then for each tensor: its name, number of dimensions, the dimensions, its type and its offset from the start of the data area. Then the data itself, each tensor starting at a multiple of 32 bytes so the processor reads it efficiently.

**Reading without copying.** Because every tensor has a fixed position, llama.cpp maps the file straight into memory (memory mapping): the operating system loads pages as needed. That is why a model of tens of gigabytes starts in seconds, and two programs share the same file without two copies.

**Quantisation names.** `Q8_0`: eight bits, one scale per 32 weights. `Q4_0`: four bits with one scale per 32. Types ending in K, such as `Q4_K`, use superblocks of 256 weights split into small blocks, and the small blocks' scales are themselves quantised, so the cost nears 4.5 bits per weight with better accuracy. The suffixes `_S`, `_M` and `_L` mean a mix: some sensitive tensors, such as the output matrix and some attention layers, are kept at more bits. `Q4_K_M` is the common choice: a good balance of size and quality.

**llama.cpp with our model.** llama.cpp supports specific architectures it knows, such as Llama, Qwen and Gemma. Our model is an architecture of our own, so llama.cpp cannot run it without adding the architecture to its code. So we write a file in the right format and read it ourselves, and we read the header of a real file from a small embedding model on the machine. These are the usual commands for a supported model, from inside the [llama.cpp](https://github.com/ggml-org/llama.cpp) folder after building it:

```bash
# convert a Hugging Face model to GGUF, then quantise it
python convert_hf_to_gguf.py path/to/model --outfile model-f16.gguf --outtype f16
./llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M
# run an OpenAI-compatible server with 99 layers on the card
./llama-server -m model-Q4_K_M.gguf -ngl 99 -c 4096 --port 8080
```

## Work it out by hand

A $4096 \times 4096$ matrix in `Q8_0`: every 32 weights form a block holding 32 bytes of integers and a 16-bit scale, 34 bytes, so the cost is $34 \times 8 / 32 = 8.5$ bits per weight. The number of blocks is $16.8 \times 10^6 / 32 = 524{,}288$, and the size $524{,}288 \times 34 = 17.8$ million bytes, against 33.6 million at 16 bits.

## Try it in code

```python
import os, tempfile
import numpy as np
import torch
from labs.llm.gguf import read_header, write
from labs.llm.model import GPT, Config

torch.manual_seed(0)
config = Config(vocab=300, context=32, width=48, layers=2, heads=4)
model = GPT(config)
tensors = {name: p.detach().numpy() for name, p in model.state_dict().items() if name != "head.weight"}
meta = {"general.architecture": "course-gpt", "course-gpt.context_length": config.context,
        "course-gpt.embedding_length": config.width, "course-gpt.block_count": config.layers}
path = os.path.join(tempfile.mkdtemp(), "course.gguf")
write(path, meta, tensors)

version, meta_back, info = read_header(path)
print("version:", version, "keys:", len(meta_back), "tensors:", len(info))
print("metadata:", meta_back)
for name, shape, kind, offset in info[:4]:
    print(f"  {name:28} shape={shape} type={kind} offset={offset}")
print("all offsets aligned to 32:", all(offset % 32 == 0 for *_, offset in info))
print("file size:", os.path.getsize(path), "bytes for", sum(t.size for t in tensors.values()), "numbers")
```

```text
version: 3 keys: 4 tensors: 28
metadata: {'general.architecture': 'course-gpt', 'course-gpt.context_length': 32, 'course-gpt.embedding_length': 48, 'course-gpt.block_count': 2}
  tokens.weight                shape=(48, 300) type=F32 offset=0
  positions.weight             shape=(48, 32) type=F32 offset=57600
  blocks.0.norm1.weight        shape=(48,) type=F32 offset=63744
  blocks.0.norm1.bias          shape=(48,) type=F32 offset=63936
all offsets aligned to 32: True
file size: 292096 bytes for 72576 numbers
```

Note the dimensions are reversed: the token matrix is 300 × 48 in PyTorch and is written 48 then 300 in GGUF, because ggml starts with the dimension that changes fastest in memory. Now the header of a real file: the embedding model `multilingual-e5-small` quantised to `Q8_0`; we read its header only, without loading its weights.

> This block needs a GGUF file on your computer. Put its path in `path`. Any GGUF file works if you change the key names.

<!-- skip: needs a GGUF file on the author's machine -->
```python
import os
from collections import Counter
from labs.llm.gguf import read_header

path = "multilingual-e5-small-Q8_0.gguf"
version, meta, info = read_header(path)
print(f"version={version} keys={len(meta)} tensors={len(info)} size={os.path.getsize(path) / 1e6:.1f} MB")
for key in ("general.architecture", "bert.block_count", "bert.context_length", "bert.embedding_length", "bert.attention.head_count", "tokenizer.ggml.model"):
    print(f"  {key} = {meta[key]}")
print("  tokenizer.ggml.tokens =", meta["tokenizer.ggml.tokens"][-1])
print("types:", dict(Counter(kind for *_, kind, _ in info)))
for name, shape, kind, offset in info[:3]:
    print(f"  {name:22} shape={shape} type={kind} offset={offset}")
```

```text
version=3 keys=33 tensors=197 size=132.4 MB
  general.architecture = bert
  bert.block_count = 12
  bert.context_length = 511
  bert.embedding_length = 384
  bert.attention.head_count = 12
  tokenizer.ggml.model = t5
  tokenizer.ggml.tokens = ... 250037 items
types: {'F32': 124, 'Q8_0': 73}
  position_embd.weight   shape=(384, 511) type=F32 offset=0
  token_embd.weight      shape=(384, 250037) type=Q8_0 offset=784896
  token_embd_norm.bias   shape=(384,) type=F32 offset=102800000
```

The model is a BERT architecture with twelve layers, and the 250 thousand token vocabulary is stored whole inside the file. The large tensors are `Q8_0` and the small ones such as biases and normalisation parameters are `F32`, because quantising them saves almost nothing and may hurt. The token matrix alone is 250037 × 384, 96 million numbers, the largest part of this model.

## Common mistakes

- **Loading a GGUF file for an architecture your llama.cpp version does not support.** Loading fails with "unknown architecture".
- **Always choosing the lowest quantisation.** Q2_K saves size and hurts quality a lot in small models.
- **Forgetting that dimensions are reversed** when writing or reading.
- **Quantising biases and normalisation parameters.** They are small and sensitive, so they stay F32.
- **A file from an unknown source.** The format carries no code, but check the fingerprint and the source.

## Exercises

**1.** How many bits per weight in `Q4_0` (four bits and a 16-bit scale per 32 weights)?

<details>
<summary>Solution</summary>

$4 + 16 / 32 = 4.5$ bits.

</details>

**2.** Why does every tensor start at a multiple of 32 bytes?

<details>
<summary>Solution</summary>

So the processor can read it with wide vector instructions without unaligned reads, and so memory mapping works directly.

</details>

**3.** An 8-billion-parameter model in `Q4_K_M` is about 4.9 gigabytes. How many bits per weight on average?

<details>
<summary>Solution</summary>

About $4.9 \times 8 / 8 = 4.9$ bits, more than 4.5 because some tensors are kept at more bits.

</details>

## Summary

- GGUF is one file: descriptive keys, tensor descriptions with offsets, then the data aligned to 32 bytes.
- llama.cpp maps the file into memory, so it starts fast.
- Q8_0, Q4_0 and the K types, and the suffixes S, M and L mean a mix of bit widths.
- We wrote our model in the format and read the header of a real model.

## References

1. ggml, [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
2. ggml-org, [llama.cpp](https://github.com/ggml-org/llama.cpp)
3. Wang et al. (2022), [Text Embeddings by Weakly-Supervised Contrastive Pre-training](https://arxiv.org/abs/2212.03533)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/04-gguf-and-llama-cpp.md) · [Previous: GPTQ and AWQ](../19-optimization/03-gptq-and-awq.md) · [Next: Pruning](../19-optimization/05-pruning.md)
<!-- /nav -->
