<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/03-onnx.md) · [Previous: Docker](../23-mlops/02-docker.md) · [Next: Experiment tracking](../23-mlops/04-experiment-tracking.md)
<!-- /nav -->

# ONNX

## What you will learn

- What ONNX is: a standard description of a model's computation as a graph of operations, running outside its training framework.
- Tracing a PyTorch model into a graph of operations, and saving it as a standalone file.
- Running the graph with a small engine written in numpy alone, and checking the results match.

## The problem

You trained the model with PyTorch, but the mobile app runs Java, the website JavaScript, and the edge device has no room for PyTorch (hundreds of megabytes). And you want to run it with the fastest engine available for each device. Do you rewrite the model in every language? In the end the model is a chain of arithmetic operations: matrix multiplications, additions and activation functions. If we described them in a format everyone understands, any engine could run them.

## An everyday example

Sheet music: the composer writes the melody in standard notation once. The pianist plays it, the violinist plays it, the orchestra plays it, each on their instrument. Nobody needs the composer to play. ONNX is the sheet music, and the engines (ONNX Runtime, TensorRT, mobile engines) are the musicians.

## The idea in a picture

```mermaid
flowchart TB
    T["PyTorch model"] --> X["Trace: record the operations"]
    X --> G["Graph: linear, relu, linear + weights"]
    G --> F["Standalone file"]
    F --> R1["Engine on the server"]
    F --> R2["Engine on mobile"]
    F --> R3["Engine in the browser"]
```

## Explanation

**The model as a graph.** When an input passes through the model, it goes through a specific chain of operations. "Tracing" records this chain: every node an operation (multiply, add, ReLU), and every edge data moving from one operation to another. The graph plus the weights describes the model completely, without any Python code. This is what an ONNX file contains: a graph of standard operations, weights, and the names and shapes of inputs and outputs.

**The operation set (opset).** For every engine to understand the graph, the operations must be precisely defined: what "Gemm", "Relu" and "Softmax" mean, and their parameters. ONNX defines a set of operations with versions. The exporter converts PyTorch operations into these standard ones. An operation with no counterpart means a failed export, so export is tested early, not on deployment day.

**Verification by matching.** After export, the mandatory step: run the original and the exported model on the same inputs, and compare. The difference should be within floating-point rounding, about $10^{-6}$. A bigger difference means an export error, such as an operation that behaves slightly differently in the other engine.

**In this lesson.** The `onnx` and `onnxruntime` libraries are not among the course's requirements, so we build the same idea with tools we have: `torch.fx` traces the model into a graph, we save it as JSON, then run it with a twenty-line numpy engine that knows nothing about PyTorch. In a real project you write `torch.onnx.export(model, example, "model.onnx")` after installing `onnx`, then run the file with `onnxruntime`, and verify by matching as we will.

## Work it out by hand

A graph of three nodes: linear (4→8), then relu, then linear (8→3). The input shape is $(1, 4)$. After the first $(1, 8)$, relu does not change the shape, and after the third $(1, 3)$. The weights: $4 \times 8 + 8 = 40$ in the first and $8 \times 3 + 3 = 27$ in the third: 67 numbers. This is everything another engine needs, plus the names and order of the operations.

## Try it in code

```python
import json
import numpy as np
import torch
from torch import fx, nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()

traced = fx.symbolic_trace(model)                                   # record the operations the input passes through
graph = []
for node in traced.graph.nodes:
    if node.op == "call_module":
        layer = traced.get_submodule(node.target)
        entry = {"op": type(layer).__name__.lower(), "input": str(node.args[0]), "output": node.name}
        if isinstance(layer, nn.Linear):
            entry["weight"] = layer.weight.detach().tolist()
            entry["bias"] = layer.bias.detach().tolist()
        graph.append(entry)
exported = json.dumps({"inputs": ["input_1"], "outputs": [graph[-1]["output"]], "nodes": graph})
print("graph:", [(n["op"], n["input"], "->", n["output"]) for n in graph])
print(f"weights stored: {sum(np.size(n.get('weight', [])) + np.size(n.get('bias', [])) for n in graph)} numbers, file {len(exported) / 1024:.1f} KB of JSON")

def run(file_text, x):
    """a standalone engine: numpy only, knows nothing of PyTorch"""
    spec = json.loads(file_text)
    values = {spec["inputs"][0]: x}
    operations = {
        "linear": lambda v, n: v @ np.array(n["weight"], np.float32).T + np.array(n["bias"], np.float32),
        "relu": lambda v, n: np.maximum(v, 0),
    }
    for n in spec["nodes"]:
        values[n["output"]] = operations[n["op"]](values[n["input"]], n)
    return values[spec["outputs"][0]]

x = np.random.default_rng(1).normal(size=(1000, 4)).astype(np.float32)
with torch.no_grad():
    reference = model(torch.from_numpy(x)).numpy()
ours = run(exported, x)
print(f"largest difference on 1000 inputs: below 1e-5: {np.abs(reference - ours).max() < 1e-5}")
print("same predicted class for every input:", bool((reference.argmax(1) == ours.argmax(1)).all()))
```

```text
graph: [('linear', 'input_1', '->', '_0'), ('relu', '_0', '->', '_1'), ('linear', '_1', '->', '_2')]
weights stored: 67 numbers, file 1.7 KB of JSON
largest difference on 1000 inputs: below 1e-5: True
same predicted class for every input: True
```

Tracing turned the model into three nodes with their names and weights, in a small JSON file. Then the numpy engine, which knows nothing of PyTorch, ran it on a thousand inputs: the largest difference is below $10^{-5}$, and the predicted class matches in every case. This is exactly the idea of ONNX, with a standard format, many more operations, and engines optimised for each device.

## Common mistakes

- **Deploying without verifying by matching.** A silent export error gives slightly different results.
- **Exporting the model in training mode.** Dropout and BatchNorm behave differently; use `eval()`.
- **Unintentionally fixed input shapes.** The exported model rejects a different batch size; declare the variable dimensions.
- **Testing the export on deployment day.** An operation with no counterpart is found too late.
- **Assuming the fastest on one device is the fastest on every device.** Measure on the target device.

## Exercises

**1.** How many numbers are in the weights of a Linear layer from 10 to 5 with bias?

<details>
<summary>Solution</summary>

$10 \times 5 + 5 = 55$.

</details>

**2.** Why do we compare the predicted class, not just the numbers?

<details>
<summary>Solution</summary>

Because a small numeric difference may flip the class when two probabilities are close; matching the class is what matters to the user.

</details>

**3.** Add a `sigmoid` operation to the engine.

<details>
<summary>Solution</summary>

`"sigmoid": lambda v, n: 1 / (1 + np.exp(-v))`.

</details>

## Summary

- ONNX describes the model as a graph of standard operations with the weights.
- Tracing records the graph, and any engine that understands the operations runs it.
- We measured: a numpy engine matched PyTorch within $10^{-5}$ on a thousand inputs.
- Verify by matching after every export, on the target device.

## References

1. ONNX, [Open Neural Network Exchange: introduction](https://onnx.ai/onnx/intro/)
2. PyTorch, [torch.fx documentation](https://docs.pytorch.org/docs/stable/fx.html)
3. PyTorch, [Exporting a model to ONNX](https://docs.pytorch.org/tutorials/beginner/onnx/export_simple_model_to_onnx_tutorial.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/03-onnx.md) · [Previous: Docker](../23-mlops/02-docker.md) · [Next: Experiment tracking](../23-mlops/04-experiment-tracking.md)
<!-- /nav -->
