<!-- nav -->
[Contents](README.md) · [العربية](../../ar/00-start-here/03-terminal-and-editor.md) · [Previous: Install Python and run your first program](../00-start-here/02-install-python.md) · [Next: Git and GitHub for beginners](../00-start-here/04-git-and-github.md)
<!-- /nav -->

# The terminal and the editor without fear

## What you will learn

- What the terminal is, and why anyone who trains models needs it.
- Five commands that are enough for most of this course.
- The difference between an absolute path and a relative path.
- How to set up a code editor and run a program from it.

## The problem

A dark window with a blinking cursor, no buttons and no menus. Many people are afraid of it and think a wrong command will break the computer. In fact most commands only read and display, and the dangerous ones are few and well known. Many beginners' errors here have one cause: the terminal is standing in a different folder from the one you think.

## An everyday example

In a restaurant you can point to a picture on the menu, or you can speak to the cook directly. Pictures are easier at first, but they limit you to what is drawn. Speaking is more precise: "no onions, extra sauce, and repeat the same order ten times".

Buttons are the pictures, and the terminal is speaking. Graphics cards in the cloud usually have no buttons at all, so you have to speak.

## The idea in a picture

```mermaid
flowchart TD
    R["course folder"] --> L["labs"]
    R --> D["docs"]
    R --> DA["data"]
    L --> T["train.py"]
    DA --> AR["ar"]
    AR --> TR["train.txt"]
```

Files form a tree, and the terminal always stands in **one folder** of that tree. It is called the working directory, and each command you type starts looking from there.

## Explanation

**Opening the terminal.** On Windows, open the course folder in File Explorer, right-click an empty area and choose Open in Terminal. On macOS, open the Terminal app. On Linux, try Ctrl+Alt+T.

**Five commands are enough.** These work in PowerShell and on macOS and Linux:

| Command | Meaning | Example |
|---|---|---|
| `pwd` | Where am I now? | `pwd` |
| `ls` | What is here? | `ls labs` |
| `cd` | Move to a folder | `cd labs` |
| `mkdir` | Create a folder | `mkdir experiments` |
| `python` | Run a file | `python labs/train.py data/ar` |

**Read a command like a sentence.** For example:

```bash
python labs/train.py data/ar --epochs 50
```

- `python` is the program that will do the work.
- `labs/train.py` is the file to run.
- `data/ar` is the main input, here the data folder.
- `--epochs 50` is an option with a name and a value. Anything that starts with two dashes is a setting you can change. Type `--help` to see all the options.

**Absolute and relative paths.** An absolute path is a full address starting at the root, such as `C:\Users\Sara\course\labs`, and it works from anywhere. A relative path starts from where you are now, such as `labs`. Two symbols matter here: one dot `.` means "here", and two dots `..` mean "the folder above". We prefer relative paths in code because they work on anyone's computer.

**Tricks that save time:**

- The **Tab** key completes a file name and prevents typing errors.
- The **up arrow** brings back the previous command.
- **Ctrl+C** stops the running program. You will need it when you want to end a long training run.
- If a path contains a space, put it inside quotation marks: `cd "my files"`.

**Commands that deserve care.** The command `rm` deletes permanently without going through the recycle bin. On macOS and Linux, `sudo` gives a command full privileges. Do not copy a command containing either of them from the internet until you understand each word in it.

**The code editor.** You can write code in any text editor, but a specialised one colours the code, reveals mistakes before you run it, and completes names. We suggest [Visual Studio Code](https://code.visualstudio.com/) because it is free and works on all three systems:

1. Install it, then open the **whole course folder** with File and then Open Folder, not a single file.
2. Install Microsoft's Python extension from the extensions list.
3. Choose the `.venv` environment with the command Python: Select Interpreter.
4. Open the built-in terminal from the Terminal menu. It starts in the course folder automatically, which avoids many problems.

## Try it in code

Python can see what the terminal sees. This program builds a small tree, then moves around in it and prints where it is:

```python
import os
from pathlib import Path

Path("course/labs").mkdir(parents=True)
Path("course/labs/hello.py").write_text("print('hi')")
start = Path.cwd()

def here():
    return Path.cwd().relative_to(start).as_posix()

os.chdir("course")
print("1)", here(), "| labs/hello.py exists:", Path("labs/hello.py").exists())

os.chdir("labs")
print("2)", here(), "| labs/hello.py exists:", Path("labs/hello.py").exists())
print("3)", here(), "| hello.py exists:", Path("hello.py").exists())

os.chdir("../..")
print("4)", here())
```

```text
1) course | labs/hello.py exists: True
2) course/labs | labs/hello.py exists: False
3) course/labs | hello.py exists: True
4) .
```

Compare lines 1 and 2. The file did not move and the path we wrote is the same, but the result changed because **where we stand** changed. This explains the message `No such file or directory` in most cases.

## Common mistakes

- **Running a command from the wrong folder.** Type `pwd` and then `ls` before you look for any other cause.
- **Copying the `$` or `>` sign with the command.** Some tutorials show it at the start of a line to indicate the terminal. It is not part of the command.
- **Typing a terminal command inside Python.** If you see `>>>` you are inside Python. Type `exit()` to go back.
- **Opening one file in the editor instead of the folder.** The editor then cannot find the other files or the environment.

## Exercises

**1.** You are in `course/labs` and want to run the file `course/tools/check.py`. Write the command with a relative path.

<details>
<summary>Solution</summary>

`python ../tools/check.py`. The two dots take you up to `course`, and then you go down into `tools`.

</details>

**2.** What does each part of the command `python labs/generate.py runs/ar.json --seed 15` do?

<details>
<summary>Solution</summary>

It runs the generation file, gives it the saved model file as input, and sets the random seed to 15. Changing the seed changes the generated sentences.

</details>

**3.** You started a training run that will take an hour, and then noticed a mistake in the settings. What do you do?

<details>
<summary>Solution</summary>

Press Ctrl+C to stop it, press the up arrow to bring the command back, correct the setting and run it again.

</details>

## Summary

- The terminal always stands in one folder, and most errors come from standing in the wrong place.
- `pwd`, `ls`, `cd`, `mkdir` and `python` are enough for most of the course.
- A relative path starts from where you are, and an absolute path starts from the root.
- Open the whole course folder in the editor and use its built-in terminal.

## References

1. [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/), a free MIT course on the terminal and its tools.
2. [Python in Visual Studio Code](https://code.visualstudio.com/docs/languages/python), the official guide.
3. [pathlib](https://docs.python.org/3/library/pathlib.html), working with paths in Python.

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/00-start-here/03-terminal-and-editor.md) · [Previous: Install Python and run your first program](../00-start-here/02-install-python.md) · [Next: Git and GitHub for beginners](../00-start-here/04-git-and-github.md)
<!-- /nav -->
