<!-- nav -->
[Contents](README.md) · [العربية](../../ar/00-start-here/04-git-and-github.md) · [Previous: The terminal and the editor without fear](../00-start-here/03-terminal-and-editor.md) · [Next: Jupyter and Colab: your free lab](../00-start-here/05-notebooks-and-colab.md)
<!-- /nav -->

# Git and GitHub for beginners

## What you will learn

- The difference between Git and GitHub.
- The commands that save your work and take you back to any earlier version.
- Why a secret key you uploaded by mistake does not disappear when you delete it, and what to do then.

## The problem

Your folder now contains `train.py`, `train_final.py`, `train_final_2.py` and `train_works_dont_touch.py`. The model was excellent on Tuesday. Then you changed something, it stopped working, and you cannot remember what you changed.

This is worse when training models than in other work, because changing one number can change the whole result. You need an exact record of what changed, when, and why.

## An everyday example

In adventure games you save your progress before facing the boss. If you lose, you return to the save point and not to the beginning. You can keep several save points and describe each one.

**Git** is the system of save points on your computer. **GitHub** is a website where you upload those points to share them or keep a backup. Git works on its own without the internet, and other websites can play GitHub's role.

## The idea in a picture

```mermaid
flowchart LR
    W["Your files<br/>edit freely"] -->|"git add"| S["Staging area<br/>what you will save"]
    S -->|"git commit"| C["Local history<br/>permanent save points"]
    C -->|"git push"| G["GitHub<br/>a copy on the internet"]
    G -->|"git pull"| W
```

## Explanation

**One-time setup.** Install Git from the [official site](https://git-scm.com/downloads), then tell it your name and email, because both are written into each save point:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

Anyone who opens a public repository you pushed to can see this email. If you want to hide it, use the `noreply` address that GitHub provides on the Emails page of your account settings.

**The daily cycle.** Open the terminal in your project folder:

| Command | When to use it |
|---|---|
| `git init` | Once, to turn the folder into a repository |
| `git status` | Always, to see what changed and what is not saved |
| `git add train.py` | To choose what goes into the save point |
| `git commit -m "message"` | To create the save point |
| `git log --oneline` | To show the history |
| `git diff` | To see the changes line by line |

**A good message answers "why".** "Changes" will not help you a month from now. Write something like "Lower the learning rate because the loss was oscillating".

**Going back.** To restore a file to its state at the last save point:

```bash
git restore train.py
```

Be careful: this command throws away the unsaved changes in that file. Use `git diff` before it.

**Uploading to GitHub.** Create an empty repository on the website and it will show you the right commands. The most important is `git push`, which uploads your save points. To download an existing project, such as this course, use `git clone` with its address.

**The `.gitignore` file.** This is a list of what must stay out of the history. In AI projects it usually contains:

```text
.venv/
.env
data/private/
*.safetensors
```

The first line is the environment, which is large and can be recreated. The second is for secret keys. The third is for private data. The fourth is for weight files, which are huge, and GitHub blocks files larger than 100 MiB [1]. Weights are published on sites made for them, such as Hugging Face.

## Try it in code

We will prove the most important rule in this lesson by experiment. The program creates a temporary repository, saves a **fake** key in it, then deletes the key and saves again:

```python
import subprocess
from pathlib import Path

def git(*args):
    who = ["-c", "user.name=Sara", "-c", "user.email=sara@example.com"]
    done = subprocess.run(["git", *who, *args], capture_output=True, encoding="utf-8", check=True)
    return done.stdout.strip()

git("init", "--quiet")
file = Path("settings.py")

file.write_text('KEY = "not-a-real-key"\n')
git("add", "settings.py")
git("commit", "--quiet", "-m", "Add settings")

file.write_text("KEY = None\n")
git("commit", "--quiet", "-am", "Remove the key")

print("commits:", git("rev-list", "--count", "HEAD"))
print("in the file now:", "not-a-real-key" in file.read_text())
print("in the history: ", "not-a-real-key" in git("log", "-p"))
```

```text
commits: 2
in the file now: False
in the history:  True
```

The key is gone from the file and still present in the history, where anyone who downloads the repository can read it. The same feature that rescues your work also preserves your mistakes.

**If you upload a real key:** revoke it immediately on the site that issued it, and create a new one. That is the most important step. Cleaning the history comes afterwards, because the key may have been copied within minutes.

## Common mistakes

- **Using `git add .` without looking.** Type `git status` first, since the files may include something you do not want to publish.
- **One save point a week.** Save after each small step that works, so it is easy to find what broke the program.
- **Believing that `commit` uploads your work.** It saves only on your computer. Uploading needs `git push`.
- **Adding a file to `.gitignore` after saving it.** A file already in the history stays tracked. Stop tracking it with `git rm --cached` and its name.
- **Uploading people's data.** Everyone can read a public repository, and you cannot take back what has been copied from it.

## Exercises

**1.** Order these commands to save a changed file and then upload it: `git push`, `git add`, `git status`, `git commit`.

<details>
<summary>Solution</summary>

`git status` to see what changed, then `git add`, then `git commit`, then `git push`.

</details>

**2.** Write a good message for a save point in which you added 200 sentences to the training data because the model kept failing on questions.

<details>
<summary>Solution</summary>

For example: "Add 200 question sentences because the model fails on questions". It says what changed and why, and later you can connect it to a change in results.

</details>

**3.** Your colleague uploaded a `.env` file containing the database password, deleted it five minutes later, and said the problem is over. What do you reply?

<details>
<summary>Solution</summary>

The password is still in the history, as the experiment showed, and it may have been copied. Change it now, add `.env` to `.gitignore`, review the database's access log, and clean the history after that.

</details>

## Summary

- Git keeps save points on your computer, and GitHub hosts them on the internet.
- The daily cycle is `status`, `add`, `commit`, `push`.
- Do not upload secrets, private data or huge files, and use `.gitignore` from the first day.
- A leaked key must be revoked. Deleting it is not enough.

## References

1. GitHub Docs, [About large files on GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
2. [Pro Git](https://git-scm.com/book/en/v2), a free book.
3. GitHub Docs, [Removing sensitive data from a repository](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository).

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/00-start-here/04-git-and-github.md) · [Previous: The terminal and the editor without fear](../00-start-here/03-terminal-and-editor.md) · [Next: Jupyter and Colab: your free lab](../00-start-here/05-notebooks-and-colab.md)
<!-- /nav -->
