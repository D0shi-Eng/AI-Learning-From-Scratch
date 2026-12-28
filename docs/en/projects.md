[Contents](README.md) · [العربية](../ar/projects.md)

# Capstone projects

Twelve projects that join several modules into one working result. Each one names the lessons and lab code to start from, and a measurable finish line, so you know when you are done. There are no ready solutions: the lessons give you every piece, and the project is putting them together.

Rules for every project: fix your seeds, keep a test set you never use for choices, compare against a simple baseline, and write down what you measured and on which machine ([lesson: reproducibility](26-research/04-reproducibility.md)).

## 1. Your own Arabic language model

Train a small tokenizer and transformer on Arabic text, then generate from it.

- Start from: [16. Train Your Model from Scratch](16-train-from-scratch/README.md), [`labs/llm/`](../../labs/llm/)
- Done when: validation perplexity is lower than a bigram baseline trained on the same text, and you can explain three samples it generates.

## 2. Fine-tune for an Arabic task

Fine-tune a small pretrained model to classify Arabic sentences (for example, sentiment or topic).

- Start from: [17. Fine-Tuning](17-fine-tuning/README.md), [18. Evaluation](18-evaluation/README.md)
- Done when: it beats the zero-shot model on a held-out test set, and the bootstrap confidence interval of the gain excludes zero.

## 3. An image classifier with an ablation study

Train a convolutional network on a small image dataset and test what each design choice contributes.

- Start from: [08. Computer Vision](08-computer-vision/README.md), [`labs/vision.py`](../../labs/vision.py), [`labs/shapes.py`](../../labs/shapes.py)
- Done when: you report test accuracy over at least five seeds, a confusion matrix, and an ablation table that removes one component at a time.

## 4. A question-answering assistant over this course

Build retrieval-augmented generation over the lessons of this repository.

- Start from: [21. Prompting, RAG and Memory](21-prompting-and-rag/README.md), [`labs/rag.py`](../../labs/rag.py)
- Done when: on a golden set of at least 30 questions you report recall@5, every answer cites its lesson, and questions outside the course get "I don't know".

## 5. A safe tool-using agent

Build an agent that calls tools through a validated schema, with a step limit and an approval gate for dangerous actions.

- Start from: [22. Agents and MCP](22-agents/README.md), [`labs/agent.py`](../../labs/agent.py), [`labs/toolkit.py`](../../labs/toolkit.py)
- Done when: you report pass@1 and pass^3 on at least 20 checkable tasks, and zero dangerous actions are executed without approval.

## 6. A deployed model with monitoring

Serve a trained model as an HTTP API in a container, and watch its inputs for drift.

- Start from: [23. Deployment and MLOps](23-mlops/README.md)
- Done when: invalid inputs are rejected with clear errors, tests run in CI, and a drift check (PSI or KS) raises an alert on shifted data and stays quiet on fresh data from the same source.

## 7. Quantise and benchmark a language model

Compress a model and measure what you gained and lost.

- Start from: [19. Quantization and Speed](19-optimization/README.md), [`labs/llm/compress.py`](../../labs/llm/compress.py), [`labs/llm/gguf.py`](../../labs/llm/gguf.py)
- Done when: one table shows size, tokens per second and perplexity for each precision, all measured on your own hardware with the settings written down.

## 8. Balance the pole

Train a reinforcement learning agent on CartPole.

- Start from: [15. Reinforcement Learning](15-reinforcement-learning/README.md), [`labs/cartpole.py`](../../labs/cartpole.py)
- Done when: the average return over 100 evaluation episodes reaches 475 or more, reported over several seeds.

## 9. A spoken keyword classifier

Classify short spoken words from their spectrograms.

- Start from: [13. Audio and Speech](13-audio/README.md)
- Done when: you report test accuracy, and how much it drops when you add background noise at three levels.

## 10. A fairness and privacy audit

Audit a model you trained: performance per group, a membership inference test, and a model card.

- Start from: [24. Safety, Privacy and Ethics](24-safety/README.md)
- Done when: the model card states intended use, per-group metrics, the membership attack's accuracy against a 0.5 baseline, and known limitations.

## 11. A robot in a noisy world

Plan a path on a grid map and follow it with a controller and a filter, in simulation.

- Start from: [25. Robotics and World Models](25-robotics-and-world-models/README.md)
- Done when: over 100 runs with noise and randomised physics, you report the success rate and compare it with the same robot without the filter.

## 12. Reproduce a paper

Choose one paper from the [reference index](references.md) and reproduce one of its claims at small scale.

- Start from: [26. Research](26-research/README.md)
- Done when: you report the claim, your result with its spread over seeds, every difference in setup, a four-sentence abstract, and the limitations.
