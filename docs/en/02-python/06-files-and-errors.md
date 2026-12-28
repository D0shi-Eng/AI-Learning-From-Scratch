<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/06-files-and-errors.md) · [Previous: Functions](../02-python/05-functions.md) · [Next: Classes and objects](../02-python/07-classes.md)
<!-- /nav -->

# Files and error handling

## What you will learn

- Reading and writing text, CSV and JSON files.
- Reading an error message from its last line.
- Handling broken data without hiding the problem.

## The problem

Data lives in files, and real data is messy: an empty line, an age written as "thirty" instead of 30, a missing column. If you let the program stop at the first broken line, you make no progress. If you ignore every error, you may train on half your data without knowing. You need a middle way: skip the broken lines, count them, and tell the user.

## An everyday example

Someone is sorting mail. When a letter with no address arrives, they do not stop all the work, and they do not silently throw it away. They put it in a special box and write at the end of the day: "500 letters arrived, 3 without an address". And if 400 have no address, the problem is not the letters. It is where they came from.

## The idea in a picture

```mermaid
flowchart TB
    F["Data file"] --> R["Read a line"]
    R --> Q{"Is it valid?"}
    Q -->|"yes"| G["Add it to the data"]
    Q -->|"no"| B["Record its number and reason"]
    G --> S["Report: how many accepted and rejected"]
    B --> S
```

## Explanation

**Opening files.** The easiest way in modern Python is `Path`. Always write `encoding="utf-8"`, otherwise letters outside English may turn into strange symbols on Windows:

```python
from pathlib import Path

path = Path("people.csv")
path.write_text("name,age\nsara,31\nomar,thirty\n\nhuda,27\n", encoding="utf-8")
text = path.read_text(encoding="utf-8")
print(len(text.splitlines()), "lines")
```

```text
5 lines
```

If the file is larger than your memory, do not read it all at once. Write `with path.open(encoding="utf-8") as file:` and then `for line in file:`, which reads one line at a time. The word `with` guarantees that the file is closed even if an error happens in the middle.

| Format | What it looks like | When to use it |
|---|---|---|
| TXT | plain text | training text for a language model |
| CSV | a table separated by commas | tabular data |
| JSON | nested dictionaries and lists | settings and results |
| JSONL | one JSON object per line | large conversation data |

**Reading an error message.** Start from the **last line**, which has the type and the cause. Then move up to the first line that mentions your own file, which has the place. For example, `ValueError: invalid literal for int() with base 10: 'thirty'` says that `int` was given the text `thirty`.

Do not be afraid of a long message. Most of its lines describe the path through library code, and you do not have to understand them. These are the most common types and what they mean:

| Error | Usual cause |
|---|---|
| `NameError` | an undefined name or a typing mistake |
| `TypeError` | a type that does not suit the operation, such as adding text to a number |
| `ValueError` | the type is right but the value is not acceptable |
| `FileNotFoundError` | a wrong path, or the terminal is in another folder |

**Handling an error.** Python tries what is under `try`, and if the error named in `except` happens, it runs what is under that. The golden rule: **name** the error you expect, and keep what is under `try` as short as possible. A bare `except:` hides everything, including your own typing mistakes.

## Try it in code

```python
import csv, json

def load_people(path):
    good, bad = [], []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            try:
                good.append({"name": row["name"], "age": int(row["age"])})
            except ValueError as error:
                bad.append(f"{row['name']}: {error}")
    return good, bad

people, rejected = load_people(path)
print(f"accepted={len(people)} rejected={len(rejected)}")
for reason in rejected:
    print("  ", reason)

result = {"people": people, "rejected": len(rejected)}
Path("result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
print(json.loads(Path("result.json").read_text(encoding="utf-8")) == result)
```

```text
accepted=2 rejected=1
   omar: invalid literal for int() with base 10: 'thirty'
True
```

The `csv` tool skipped the empty line by itself, and we rejected one row and gave the reason. The last line checks that what we saved reads back unchanged. The option `ensure_ascii=False` keeps letters from other languages readable instead of codes such as `\u0645`.

Add a safety rule to your own project: if the rejected share passes a limit you choose, such as 5%, stop the program with `raise ValueError(...)`. A big problem deserves to stop the work.

## Common mistakes

- **Forgetting `encoding="utf-8"`.** The code works on your computer and fails on another.
- **Writing `except: pass`.** This hides the problem instead of solving it, and you may train on empty data.
- **Cutting CSV with `split(",")`.** It fails if the text contains a comma. Use `csv`.
- **Opening a file in mode `"w"` when you want to add to it.** That mode erases the old content. Use `"a"`.
- **A path that exists only on your computer**, such as `C:\Users\me\data.csv`. Use a relative path inside the project.

## Exercises

**1.** Which error appears if the file has no `age` column at all? Does the function catch it?

<details>
<summary>Solution</summary>

`KeyError: 'age'`, and the function does not catch it because it catches only `ValueError`. This is the right behaviour: a missing column means the whole file is wrong, so the program should stop.

</details>

**2.** One person's age is `-5`. Does the function reject it, and how would you fix that?

<details>
<summary>Solution</summary>

No, because `int("-5")` is valid. Add a check after converting: if the age is outside 0 to 120, raise `ValueError`. A correct type does not mean a sensible value.

</details>

**3.** You have a 40 GB text file and 16 GB of memory. How do you count its lines?

<details>
<summary>Solution</summary>

`with path.open(encoding="utf-8") as f: print(sum(1 for _ in f))`. It reads one line at a time, so memory stays close to the size of the longest line.

</details>

## Summary

- Use `Path` with UTF-8, and the `csv` and `json` libraries for those formats.
- Read an error message from its end.
- Catch the expected error by name, count what you reject, and report the number.
- Stop if the broken share is large.

## References

1. Python Docs, [Errors and Exceptions](https://docs.python.org/3/tutorial/errors.html)
2. Python Docs, [pathlib](https://docs.python.org/3/library/pathlib.html)
3. Python Docs, [csv](https://docs.python.org/3/library/csv.html)
4. Python Docs, [json](https://docs.python.org/3/library/json.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/06-files-and-errors.md) · [Previous: Functions](../02-python/05-functions.md) · [Next: Classes and objects](../02-python/07-classes.md)
<!-- /nav -->
