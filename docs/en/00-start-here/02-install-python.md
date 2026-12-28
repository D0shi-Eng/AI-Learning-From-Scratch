<!-- nav -->
[Contents](README.md) · [العربية](../../ar/00-start-here/02-install-python.md) · [Previous: How to use this course](../00-start-here/01-how-to-use.md) · [Next: The terminal and the editor without fear](../00-start-here/03-terminal-and-editor.md)
<!-- /nav -->

# Install Python and run your first program

## What you will learn

- What Python is, and why the AI field uses it.
- How to install it on Windows, macOS and Linux, and check that it worked.
- How to write and run your first program, and create a separate environment for the course.

## The problem

The place where most beginners stop is not mathematics or neural networks. It is a message such as `python is not recognized`. Installation is a small step, but a mistake there blocks everything after it. We will go through it slowly and check each step.

## An everyday example

A computer understands neither English nor Arabic. It understands very simple numeric instructions. Python is like an interpreter sitting between the two of you: you write a clear sentence, and it turns that sentence into instructions the machine carries out.

When you install Python, you are hiring that interpreter. When the computer says it does not know `python`, the interpreter is missing, or is sitting in a room whose address the computer does not have.

## The idea in a picture

```mermaid
flowchart TB
    A["Text file<br/>hello.py"] --> B["Python interpreter"]
    B --> C["Machine instructions"]
    C --> D["Result on the screen"]
```

## Explanation

**Why Python?** It is easy to read, and the field's most important libraries, such as PyTorch, are available in it. Heavy calculations are done by libraries written in faster languages, and you control them from Python.

**Installing on Windows**

1. Open the [official download page](https://www.python.org/downloads/) and download Python 3.12 or newer.
2. Run the installer. If you see the option **Add python.exe to PATH**, turn it on. It tells the computer the interpreter's address.
3. Open PowerShell from the Start menu and type:

```powershell
py --version
```

**Installing on macOS**: download the installer from the same page and run it, then open the Terminal app and type `python3 --version`.

**Installing on Linux**: Python 3 is usually there already. Check with `python3 --version`. If you need to install it on Ubuntu or Debian, use:

```bash
sudo apt install python3 python3-venv
```

In all three cases you should see a line such as `Python 3.12.10`. The last number does not matter.

**The command name depends on your system.** In this course we write `python`. If that does not work, use `py` on Windows and `python3` on macOS and Linux.

**A virtual environment.** Each project needs libraries in particular versions. If you put every project's libraries in one place, they will conflict one day. A virtual environment is a folder that belongs to one project and holds only its libraries. Create one inside the course folder:

```bash
python -m venv .venv
```

Then activate it. On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

If a message says that running scripts is disabled, run this command and then activate again. It affects the current PowerShell window only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

On macOS and Linux:

```bash
source .venv/bin/activate
```

You will see `(.venv)` at the start of the line. From now on every library you install goes into this folder. If you break something, delete the folder and create it again with no risk to your computer. Install the course libraries with this command:

```bash
pip install -r requirements.txt
```

## Try it in code

Open any text editor, create a file named `hello.py` in the course folder and write the code below. Save it and run it from the same folder with `python hello.py`. The output is shown right under the code:

```python
name = "Sara"
days = 30
minutes_per_day = 45

print("Hello,", name)
print("After", days, "days you will have studied", days * minutes_per_day / 60, "hours")
```

```text
Hello, Sara
After 30 days you will have studied 22.5 hours
```

Put your own name in place of "Sara" and change the minutes. Notice that the computer calculates the result again each time. You have written a program.

Here is a second program that checks whether your version suits the course:

```python
import sys

ready = sys.version_info >= (3, 12)
print("Ready for the course" if ready else "Update Python to 3.12 or newer")
```

```text
Ready for the course
```

## Common mistakes

- **`python is not recognized`** on Windows: try `py`. If that fails, install again with the PATH option turned on, then **close the window and open a new one**.
- **The Microsoft Store opens instead of Python:** type `py` instead of `python`, or turn off the alias in Windows settings under App execution aliases.
- **`can't open file 'hello.py'`:** you are in a different folder. The next lesson, on the terminal, explains how to move between folders.
- **`running scripts is disabled on this system`** when activating the environment: PowerShell blocks script files by default. You can use the environment without activating it by typing `.venv\Scripts\python.exe hello.py`.
- **A file named `hello.py.txt`:** Windows hides file extensions. Turn on file name extensions from the View menu in File Explorer.
- **Naming your file `random.py` or `numpy.py`:** Python will import your file instead of the real library.

## Exercises

**1.** Change `hello.py` so that it prints the hours studied in a full year at 45 minutes a day.

<details>
<summary>Solution</summary>

Set `days = 365`. The result is $365 \times 45 \div 60 = 273.75$ hours.

</details>

**2.** Delete the last quotation mark on the first line of the program and run it. What is the error called, and on which line is it?

<details>
<summary>Solution</summary>

You see `SyntaxError: unterminated string literal` with line number 1. It means Python found text that began and never ended. Getting used to reading errors matters more than avoiding them.

</details>

**3.** You have two projects. The first needs version 1 of a library and the second needs version 2 of the same library. How do you solve this?

<details>
<summary>Solution</summary>

Create a virtual environment inside each project's folder and activate the one for the project you are working on. Each environment keeps its own version.

</details>

## Summary

- Python is an interpreter between you and the machine, and PATH is the address used to find it.
- Check the installation with the version command before doing anything else.
- Each project gets its own environment, and deleting one does not harm your computer.
- A program is an ordinary text file that you run with the `python` command.

## References

1. [Python Setup and Usage](https://docs.python.org/3/using/index.html), the official installation guide for each system.
2. [venv](https://docs.python.org/3/library/venv.html), the documentation for virtual environments.
3. [The Python Tutorial](https://docs.python.org/3/tutorial/index.html), the official introduction to the language.

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/00-start-here/02-install-python.md) · [Previous: How to use this course](../00-start-here/01-how-to-use.md) · [Next: The terminal and the editor without fear](../00-start-here/03-terminal-and-editor.md)
<!-- /nav -->
