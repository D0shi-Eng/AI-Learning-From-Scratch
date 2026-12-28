<!-- nav -->
[Contents](README.md) · [العربية](../../ar/quick-tour/labs.md)
<!-- /nav -->

# Four experiments on your computer

Get the repository with `git clone https://github.com/D0shi-Eng/AI-Learning-From-Scratch.git` and then `cd AI-Learning-From-Scratch`. No Git? Press **Code** and then **Download ZIP** on the repository page, extract it, type powershell into the folder address bar and press Enter. Run commands in order. On macOS and Linux replace py -3.12 with python3. Only Python 3.12 is needed. If missing, install it from [Python](https://www.python.org/downloads/) and reopen the terminal.

```powershell
py -3.12 --version
py -3.12 -m unittest tests.test_toolkit
```

## 1. From zero to one learned weight

```powershell
py -3.12 labs/line.py
py -3.12 labs/line.py --rate 0.3
```

In Python = assigns a value, for repeats work and sum adds values. Open labs/line.py and locate weight. Prediction, loss calculation and updates repeat 40 times. Loss starts at 42 and approaches zero in the first run, predicting 12 for four minutes. The second run diverges. Review [the first step](03.md).

## 2. Computer vision: a hand-written rule, then a network that learns

```powershell
py -3.12 labs/vision.py
```

Draw a 3×3 grid and fill its middle row. One means lit. Maximum row and column sums are 3 and 1, giving horizontal. Change the final sample to 111000000 and predict before running.

So far nothing has been learned, because we wrote the rule. The last two lines of the output show two models trained on six clean lines and then tested on 36 images, each with one extra lit pixel:

| Model | Training images | Unseen images |
|---|---|---|
| One neuron | 0.50 | 0.56 |
| 6 hidden neurons | 1.00 | 0.83 |

Why does one neuron fail however long it trains? Add up its scores for the three horizontal lines: every pixel appears once, so the total is the sum of all weights plus 3 biases. Do the same for the vertical lines and you get exactly the same total. One number cannot be positive for horizontal and negative for vertical. A hidden layer removes that limit.

## 3. Train a language model from random weights

Open data/en/train.txt. Each line is synthetic. There are 21 training, 3 validation and 3 test sentences. They were combined mechanically from three names, three verbs and three objects. Always read your data before training.

```powershell
py -3.12 labs/train.py data/en --out runs/en.json
py -3.12 labs/generate.py runs/en.json
py -3.12 labs/generate.py runs/en.json --seed 15
```

1. pairs adds start and end markers. “Sara sends cards” gives four transitions: start to Sara, Sara to sends, sends to cards, and cards to end.

2. Nine words plus start, end and unknown give 12 tokens. Initialize a random 12 × 12 matrix with 144 parameters. Select the current word’s row and compute next-word probabilities.

3. Subtract 0.3 times probability minus target, with the difference taken before multiplication. The correct target is 1, others 0. A correct probability of 0.2 raises its pre-softmax score by 0.24.

4. After each pass evaluate validation loss and retain the best weights. Score test at the end. Expect about 0.929 validation and 0.941 test. Lower is better for the same data and vocabulary. These are losses, not percentages.

5. The generator reads the saved weights and samples until the end marker or ten words. Change the seed to vary output. Reusing an output path overwrites that checkpoint.

**Error study** Run seed 15 and you will see sentences such as “Sara Omar writes cards”. Training contains nothing like it. The weights give every word a small probability that is not zero, and sampling sometimes picks it. Train for more epochs and watch whether this error becomes rarer.

**A data experiment** In Arabic, verbs agree with the gender of the subject. Copy data/ar to data/my-omar, replace سارة with the masculine name عمر and train again. The model will confidently write “عمر ترسل رسالة”, which is ungrammatical. It knows no grammar rule and only repeats its data. A data error becomes a model error.

### Your own project

Create data/my with UTF-8 train.txt, valid.txt and test.txt. Write 30 short original sentences on one topic. Split 24, 3 and 3 without duplicates. Reuse vocabulary in different combinations and stay below 498 distinct words. Avoid private details and reserved markers. Use a new name for each experiment.

```powershell
py -3.12 labs/train.py data/my --epochs 20 --out runs/my.json
py -3.12 labs/generate.py runs/my.json
```

Compare validation loss with its initial value. Inspect unknown_targets for unseen test targets. If you tune after viewing test results, reserve a fresh final test. Record five generations and classify each error. Explain why one-word context cannot answer a long question.

## 4. A corridor agent

```powershell
py -3.12 labs/agent.py
```

At state 2 expect roughly 0.88 for right. Pay 0.02 then receive 1 discounted by 0.9. Choose the higher value. Swap terminal rewards in a copy and observe the direction change.

## Troubleshooting

Missing file? Check your working directory and train before generating. Duplicate across splits? Replace the repeated line with an independent sample. Garbled Arabic? Run the following in the same PowerShell session and retry.

```powershell
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
```
