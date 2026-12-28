<div align="center">

![AI Learning From Scratch: 144 model weights before and after training](assets/cover.png)

<a href="README.md"><img src="assets/readme/en-on.svg" alt="English" height="48"></a>&nbsp;<a href="README.ar.md"><img src="assets/readme/ar-off.svg" alt="العربية" height="48"></a>&nbsp;<a href="https://d0shi-eng.github.io/AI-Learning-From-Scratch/en/"><img src="assets/readme/site-en.svg" alt="Open the website" height="48"></a>

# AI Learning From Scratch

**From your first line of Python to a model you trained yourself.**

[![Course checks](https://github.com/D0shi-Eng/AI-Learning-From-Scratch/actions/workflows/check.yml/badge.svg)](https://github.com/D0shi-Eng/AI-Learning-From-Scratch/actions/workflows/check.yml)

</div>

A free, open course and reference for beginners. It explains artificial intelligence field by field, in plain language, with code you can run. Every lesson exists in English and Arabic.

## What is inside

| Content | Count |
|---|---|
| Modules, from the first steps to research | 27 |
| [Lessons](docs/en/README.md), each in both languages | 200 |
| Exercises with solutions | 600 |
| Diagrams | 200 |
| [Glossary](docs/en/glossary.md) terms | 309 |
| [References](docs/en/references.md), each one checked | 509 |
| [Capstone projects](docs/en/projects.md) with a measurable finish line | 12 |

Every lesson follows the same path: the problem, an everyday example, a diagram, the explanation, a hand calculation, working code, common mistakes, three solved exercises, and references.

## Where to start

| You are | Start here |
|---|---|
| Curious, with no coding | [Quick tour](docs/en/quick-tour/README.md) |
| New to programming | [Start here](docs/en/00-start-here/README.md) |
| A developer | [Prompting and RAG](docs/en/21-prompting-and-rag/README.md) |
| Training your own model | [Train from scratch](docs/en/16-train-from-scratch/README.md) |
| A researcher | [Research](docs/en/26-research/README.md) |

```mermaid
flowchart LR
    A["A. From zero"] --> B["B. Foundations"]
    B --> C["C. Fields of AI"]
    B --> D["D. Train your model"]
    C --> E["E. Build and research"]
    D --> E
```

## How to use it

### 1. Read

Open [the website](https://d0shi-eng.github.io/AI-Learning-From-Scratch/en/) for search and dark mode, or read [the course contents](docs/en/README.md) here on GitHub.

### 2. Train your first model in seconds

You need Python 3.12 or later. No packages, no GPU.

```bash
git clone https://github.com/D0shi-Eng/AI-Learning-From-Scratch.git
cd AI-Learning-From-Scratch
python labs/train.py data/en --out runs/en.json
python labs/generate.py runs/en.json
```

This is the 144-weight language model in the cover image. Its weights start random. After 30 epochs it has learned that a name is followed by a verb, and a verb by an object.

### 3. Run the lessons

From the project folder, create an environment and activate it.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope Process RemoteSigned` and activate again. It affects the current window only.

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then install the packages and run a whole module. The command compares each result with the one printed in the lesson.

```bash
pip install -r requirements.txt
python tools/course.py run 05-machine-learning
```

New to this? Follow the [installation lesson](docs/en/00-start-here/02-install-python.md) step by step.

### 4. Check what a lesson needs

| Badge | Meaning |
|---|---|
| 📖 | Reading only |
| 🟢 | Runs on any computer |
| 🟡 | Runs on free Google Colab |
| 🔴 | Needs a graphics card |

<details>
<summary>Build the website on your computer</summary>

```bash
python tools/course.py site
python -m http.server -d site
```

Then open http://localhost:8000.

</details>

## How the lessons are checked

- **Code:** lesson code runs automatically, and its output is compared with the page.
- **Languages:** both versions of a lesson share the same structure, code and references.
- **Numbers:** performance figures are measured, with the hardware and settings stated.
- **References:** arXiv titles, DOIs and links were all checked.
- **Platforms:** the checks run on Linux and Windows with every push.

## Contributing

Corrections and new ideas are welcome. Read the [contributing guide](CONTRIBUTING.md) first, and report security problems as described in the [security policy](SECURITY.md).

## Licence

| Part | Licence |
|---|---|
| Code | [MIT](LICENSE) |
| Lessons and diagrams | [CC BY 4.0](LICENSE-CONTENT.txt): use and adapt them with credit |
