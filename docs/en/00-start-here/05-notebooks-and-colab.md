<!-- nav -->
[Contents](README.md) · [العربية](../../ar/00-start-here/05-notebooks-and-colab.md) · [Previous: Git and GitHub for beginners](../00-start-here/04-git-and-github.md) · [Next: What is artificial intelligence?](../01-ai-fundamentals/01-what-is-ai.md)
<!-- /nav -->

# Jupyter and Colab: your free lab

## What you will learn

- What a notebook is, and how it differs from an ordinary Python file.
- How to use a graphics card from your browser without buying one.
- Why a notebook sometimes gives a result nobody can repeat, and how to prevent that.

## The problem

You want to try two lines of code, see a chart, and then change one line without reloading data that took two minutes to load. You also want to train an image model, but your computer is old.

Notebooks solve the first problem and Colab solves the second. Each has a trap that catches beginners, and we will watch it happen.

## An everyday example

A Python file is like a printed recipe: you carry it out from the first line to the last, every time.

A notebook is like a kitchen while you are cooking. The ingredients are on the table, and you can taste and adjust a single step. That flexibility is useful, but you may forget that you added salt twice, and nobody who reads your recipe later will know.

Colab is a fully equipped kitchen that you borrow over the internet, and you must take your food with you before it closes.

## The idea in a picture

```mermaid
flowchart LR
    subgraph B["Your browser"]
        C1["Cell 1<br/>load data"]
        C2["Cell 2<br/>train"]
        C3["Cell 3<br/>plot the result"]
    end
    C1 --> K["Kernel<br/>one shared memory"]
    C2 --> K
    C3 --> K
    K --- H["Your computer with Jupyter<br/>or a Google server with Colab"]
```

All cells write to one memory. What determines the result is the **order in which you run them**, not their order on the page.

## Explanation

**A notebook** is a file with the extension `.ipynb`, made of cells. Some contain code and some contain formatted text. You run each cell on its own and its result appears below it, whether that is a number, a table or a chart. The **kernel** is the Python program running in the background that remembers your variables.

**Jupyter** is the open-source program that runs notebooks on your computer. Install it inside the course environment and start it:

```bash
pip install jupyterlab
jupyter lab
```

VS Code can also open notebooks directly.

**Google Colab** is a service that runs notebooks on Google's servers. It needs no installation, only a Google account and a browser:

1. Open [colab.research.google.com](https://colab.research.google.com/) and create a new notebook.
2. To request a graphics card, open the Runtime menu, then Change runtime type, and choose GPU.
3. Write code in a cell and press Shift+Enter.
4. To run a terminal command, start the line with an exclamation mark, such as `!pip install tokenizers`.

**Limits of free Colab.** The official page [1] states the following, which we checked in December 2026:

| Limit | What it means for you |
|---|---|
| Resources are not guaranteed | You may not get a graphics card when you ask for one |
| At most 12 hours, possibly less | Split long training runs and save your progress |
| The machine is deleted after a period of inactivity | Any file you did not move is lost |

So save your results as you go: download them, or connect the notebook to your Google Drive. In the training module you will learn to save a **checkpoint** from which training can continue after an interruption.

**Privacy.** With Colab your data travels to a server outside your computer. Do not upload customer or patient data without permission. Never type a secret key into a cell, because a notebook stores the code and its output together, and sharing it shares both. Colab has a dedicated section for secrets in its sidebar.

**When should you choose each tool?**

| Task | Suitable tool |
|---|---|
| Exploring data, plotting, trying an idea | A notebook |
| Training that takes hours | A `.py` file run from the terminal |
| Code you use more than once | A `.py` file with functions, imported into the notebook |
| You have no graphics card | Colab |

## Try it in code

Let us build the trap ourselves. This code simulates a notebook with three cells, and we run them in two different orders:

```python
cells = {
    "A": "price = 100",
    "B": "price = price * 0.9      # 10% discount",
    "C": "result = price",
}

def run(order):
    memory = {}                    # the kernel: one memory for all cells
    for name in order:
        exec(cells[name], memory)
    return round(memory["result"], 2)

print("top to bottom :", run("ABC"))
print("B pressed twice:", run("ABBC"))
```

```text
top to bottom : 90.0
B pressed twice: 81.0
```

The page shows the same three cells in both cases, but the result differs because the discount cell ran twice. Imagine that cell was cleaning your training data. You would end up with a model that nobody could reproduce, including you.

**The cure is a simple habit:** before you trust any result, choose Restart and then Run All. If the same result appears, the notebook is sound. If you get an error or a different number, you were relying on a hidden order.

There is a second habit: do not modify a variable in place. Write `discounted = price * 0.9` instead of `price = price * 0.9`, and the result will not change however many times you run the cell.

## Common mistakes

- **Running cells in a random order and then sharing the notebook.** Rerun it completely before sharing.
- **Deleting a cell and thinking its variables are gone.** They stay in the kernel's memory until you restart it.
- **Leaving training on Colab and shutting your computer.** The session may be cut off and everything you did not save is lost.
- **Forgetting to choose the GPU.** The code runs slowly on the processor without telling you. Check at the start of the notebook.
- **Uploading a notebook to GitHub with its output.** The output may contain private data. Clear it before uploading.

## Exercises

**1.** In the code, what does the order `ABCB` give? Think before you run it.

<details>
<summary>Solution</summary>

90. Cell C stored the result before the second discount, so the last discount changed `price` and did not change `result`. This is another kind of confusion: the number on display is out of date.

</details>

**2.** What happens if you start with cell B in a fresh kernel?

<details>
<summary>Solution</summary>

You see `NameError: name 'price' is not defined`, because the memory is empty. This error is useful, since it warns you that order matters.

</details>

**3.** Your training needs 20 hours and you want to use free Colab. What is your plan?

<details>
<summary>Solution</summary>

A single session lasts at most 12 hours and may end sooner. Save a checkpoint to Google Drive every half hour, and start each session by loading the latest one. Also look for a way to shrink the problem: a smaller model or less data for the first experiments.

</details>

## Summary

- A notebook is a set of cells sharing one memory, and the result follows the order of execution.
- Use Restart and then Run All before trusting any result.
- Colab gives you a free graphics card, but it is not guaranteed and files there are temporary.
- Use notebooks to explore, and `.py` files for long or repeated work.

## References

1. Google, [Colab FAQ](https://research.google.com/colaboratory/faq.html), the official limits of the service.
2. [JupyterLab Documentation](https://jupyterlab.readthedocs.io/en/stable/).
3. Pimentel et al. (2019), [A Large-Scale Study About Quality and Reproducibility of Jupyter Notebooks](https://doi.org/10.1109/MSR.2019.00077), a study of how hard it is to reproduce published notebooks.

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/00-start-here/05-notebooks-and-colab.md) · [Previous: Git and GitHub for beginners](../00-start-here/04-git-and-github.md) · [Next: What is artificial intelligence?](../01-ai-fundamentals/01-what-is-ai.md)
<!-- /nav -->
