<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/04-lists-and-dicts.md) · [Previous: Loops and repetition](../02-python/03-loops.md) · [Next: Functions](../02-python/05-functions.md)
<!-- /nav -->

# Lists and dictionaries

## What you will learn

- Storing a collection of values in a list and reaching any part of it.
- Linking each name to its value in a dictionary.
- Building a vocabulary that turns words into numbers, the first step of every language model.

## The problem

A model does not read words. It reads numbers. When you write "Mary reads a book", the text must become something like `[4, 9, 0, 2]`, and we must be able to go back from numbers to words. You cannot do this with one variable per word. You need two structures: one that keeps order, and another that quickly finds the number for any word.

## An everyday example

A list is like the queue at a bakery: everyone has a position, order matters, and two people in it can share a name. A dictionary is like a phone book: you search by name and get the number directly. You do not care whether it is on the first page or the last, and the same key never appears twice.

## The idea in a picture

```mermaid
flowchart LR
    T["Mary reads books"] --> L["List of words"]
    L --> D["Dictionary: word to number"]
    D --> I["[2, 3, 1]"]
    I --> M["Model"]
```

## Explanation

**A list** is written in square brackets. Its items are ordered and can be changed. Counting starts at zero, and negative numbers count from the end:

```python
losses = [2.4, 1.8, 1.3, 1.1]
print(losses[0], losses[-1], len(losses))
print(losses[1:3])              # from position 1 up to but not including 3
losses.append(0.9)
print(min(losses), losses.index(min(losses)))
```

```text
2.4 1.1 4
[1.8, 1.3]
0.9 4
```

The operation `losses[1:3]` is called **slicing**. The start is included and the end is not, so the number of items is the end minus the start. Leave out the start to begin at the front of the list, and leave out the end to reach its last item. You will use slicing to split data into training and test sets and to take batches.

**A dictionary** is written in braces, and each entry has a key and a value. Access by key is very fast even with a million entries, because Python calculates where the key is stored instead of searching entry by entry.

| Operation | List | Dictionary |
|---|---|---|
| Access | `items[0]` | `config["lr"]` |
| Adding | `items.append(5)` | `config["lr"] = 0.01` |
| Is it there? | `5 in items`, slow for long lists | `"lr" in config`, fast |
| Going through | `for x in items` | `for key, value in config.items()` |

**An experiment's settings are a dictionary.** Researchers keep the settings of each experiment in one dictionary, such as `{"lr": 0.01, "epochs": 30}`. You can then print it and save it with the result, so you know later how you got there.

**A list of dictionaries.** This is the most common shape for data: each example is a dictionary and the whole dataset is a list, such as `[{"text": "good", "label": 1}, {"text": "bad", "label": 0}]`. To reach the text of the first example, write `data[0]["text"]`.

**Two more useful types.** A tuple such as `(28, 28)` is like a list that cannot change, and it is used for array dimensions. A set such as `{"a", "b"}` keeps neither order nor duplicates, and it is used to find the unique items.

## Try it in code

Now we build a vocabulary from three sentences. We reserve the number 0 for a special word that means "unknown word":

```python
sentences = ["sara reads books", "omar reads news", "sara writes news"]

words = sorted({word for s in sentences for word in s.split()})
to_id = {"<unk>": 0}
for word in words:
    to_id[word] = len(to_id)
to_word = {number: word for word, number in to_id.items()}

def encode(text):
    return [to_id.get(word, 0) for word in text.split()]

ids = encode("omar writes books")
print(to_id)
print(ids, [to_word[i] for i in ids])
print(encode("huda reads poems"))
```

```text
{'<unk>': 0, 'books': 1, 'news': 2, 'omar': 3, 'reads': 4, 'sara': 5, 'writes': 6}
[3, 6, 1] ['omar', 'writes', 'books']
[0, 4, 0]
```

The last sentence contains two words the vocabulary has never seen, so both became 0 and their meaning was lost. This is the problem that led researchers to split words into smaller pieces, which you will study in the language module. Notice `get(word, 0)`: it returns a fallback value instead of stopping the program.

Another popular use of a dictionary is **counting**. The standard library has a ready tool for it:

```python
from collections import Counter

counts = Counter(" ".join(sentences).split())
print(counts.most_common(3))
```

```text
[('sara', 2), ('reads', 2), ('news', 2)]
```

## Common mistakes

- **Thinking that `b = a` copies the list.** Both names point to the same list, and a change to one shows in the other. To copy, write `b = a.copy()`.
- **Asking for a position that does not exist.** In a list of 4 items the last position is 3, and asking for position 4 gives `IndexError`.
- **Asking for a missing key** gives `KeyError`. Use `get` if its absence is expected.
- **Searching a long list again and again.** Turn it into a set or a dictionary, and the time can drop from minutes to fractions of a second.

## Exercises

**1.** Given `data = list(range(10))`, take the first 8 items for training and the rest for testing.

<details>
<summary>Solution</summary>

`train, test = data[:8], data[8:]`. You get 8 items and 2, with none in common, because the first end is the second start.

</details>

**2.** What do these lines print: `a = [1, 2]`, then `b = a`, then `b.append(3)`, then `print(a)`?

<details>
<summary>Solution</summary>

`[1, 2, 3]`. The list was not copied, so both names refer to one list.

</details>

**3.** In the code, what happens to the numbers if you add a new sentence and rebuild the vocabulary? Why is this dangerous for a trained model?

<details>
<summary>Solution</summary>

The numbers may change, because the order is alphabetical. The trained model learned that 3 means one particular word, so if the vocabulary changes its predictions become meaningless. This is why the vocabulary is always saved with the weights.

</details>

## Summary

- A list keeps order, and a dictionary links a key to a value and reaches it quickly.
- A slice includes its start and excludes its end.
- Assignment does not copy lists.
- A vocabulary is two dictionaries: from word to number and from number to word.

## References

1. Python Docs, [Data Structures](https://docs.python.org/3/tutorial/datastructures.html)
2. Python Docs, [collections.Counter](https://docs.python.org/3/library/collections.html#collections.Counter)
3. Python Wiki, [TimeComplexity](https://wiki.python.org/moin/TimeComplexity)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/04-lists-and-dicts.md) · [Previous: Loops and repetition](../02-python/03-loops.md) · [Next: Functions](../02-python/05-functions.md)
<!-- /nav -->
