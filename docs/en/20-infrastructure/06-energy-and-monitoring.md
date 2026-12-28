<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/06-energy-and-monitoring.md) · [Previous: Distributed training](../20-infrastructure/05-distributed-training.md) · [Next: How to write a good prompt](../21-prompting-and-rag/01-prompt-basics.md)
<!-- /nav -->

# Energy and monitoring

## What you will learn

- Measuring energy use during training, and turning it into joules per token.
- Monitoring temperature, power and utilisation with nvidia-smi.
- Estimating the carbon footprint honestly.

## The problem

Training uses electricity, and large models use enough for small cities. On your machine, a long run raises the temperature, and the card may slow itself down to stay safe without you knowing. You cannot manage what you do not measure: how many watts does training really draw? And is the card working at full capacity or waiting for data?

## An everyday example

The electricity meter at home does not tell you which appliance uses most. Read it before and after a wash cycle, and you know what one cycle costs. We read the card's power many times during training and add it up over time, so we know the energy it cost.

## The idea in a picture

```mermaid
flowchart TB
    S["nvidia-smi every 0.1 s"] --> W["Power in watts"]
    W --> J["Integrate over time: joules"]
    J --> T["÷ tokens"]
    J --> K["÷ 3.6 million: kWh"]
    K --> C["× grid carbon intensity"]
```

## Explanation

**Power and energy.** Power in watts: the instantaneous rate. Energy in joules: power multiplied by time. We read power from `nvidia-smi` several times a second, and compute the area under the curve with the trapezoid rule. This measures the card alone: the processor, memory, fans and power supply usually add 30–60% on top.

**What we monitor.** Utilisation: the share of time a kernel runs on the card; if it is low, the card is waiting for data or Python. Temperature with its margin from the slowdown limit (`temperature.gpu.tlimit`), and the thermal slowdown flags. And power against its limit. A hot card lowers its clock, so training slows without any error message.

**Carbon.** Kilowatt-hours turn into carbon by multiplying by the grid's carbon intensity, which varies a lot: from under 50 grams per kilowatt-hour on grids relying on hydro, wind and nuclear, to over 700 on coal-based grids. Any carbon figure without the grid stated is meaningless. And running a model for millions of users may, over its lifetime, use more than training it.

## Work it out by hand

During 400 training steps of our model we measured an average of 116.5 watts for 11.2 seconds: $116.5 \times 11.2 \approx 1305$ joules, and the exact integral gave 1290. The tokens were $400 \times 32 \times 256 = 3.28$ million, so energy was 0.39 joules per thousand tokens. The full run of 114.7 million tokens: $114.7 \times 10^6 \times 0.39 / 1000 \approx 45{,}000$ joules, or $45000 / 3.6 \times 10^6 = 0.0125$ kilowatt-hours for the card alone, a 10-watt bulb for an hour and a quarter.

## Try it in code

```python
import numpy as np

def energy_joules(times, watts):
    return float(np.trapezoid(watts, times))      # area under the power curve

# made-up samples: 15 W idle then about 115 W of training for 10 s
times = np.arange(0, 12, 0.1)
watts = np.where((times > 1) & (times < 11), 115.0, 15.0)
total = energy_joules(times, watts)
training = energy_joules(times, watts - 15.0)
print(f"total {total:.0f} J, above idle {training:.0f} J")

def carbon_grams(joules, grams_per_kwh, overhead=1.4):
    return joules / 3.6e6 * overhead * grams_per_kwh

full_run = 0.394 / 1000 * 114.7e6                 # joules per token from our measurement × training tokens
for grid, intensity in (("low-carbon grid", 40), ("average grid", 450), ("coal-heavy grid", 800)):
    print(f"full 10M training, {grid}: {carbon_grams(full_run, intensity):.1f} g CO2 (card + 40% for the rest of the machine)")
```

```text
total 1168 J, above idle 990 J
full 10M training, low-carbon grid: 0.7 g CO2 (card + 40% for the rest of the machine)
full 10M training, average grid: 7.9 g CO2 (card + 40% for the rest of the machine)
full 10M training, coal-heavy grid: 14.1 g CO2 (card + 40% for the rest of the machine)
```

The energy above idle is what training itself costs; the rest is paid even when the machine is idle. Training our model in full cost a few grams of carbon, and the figure changes twenty-fold between grids. Now the real measurement on the card:

> This block needs files on your computer. Create them first with the commands in [Train a 1M model](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs a graphics card; measured with the card otherwise idle -->
```python
import subprocess, threading, time
import numpy as np, torch
from labs.llm.model import GPT, SIZES

text = np.memmap("datasets/tokens/train.bin", dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)
def batch(n):
    return torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, n)]).astype(np.int64)).cuda()
def read(fields):
    return subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout

samples, stop = [], threading.Event()
def poll():
    while not stop.is_set():
        power, util, temp = (float(v) for v in read("power.draw,utilization.gpu,temperature.gpu").split(","))
        samples.append((time.perf_counter(), power, util, temp))
        time.sleep(0.1)

idle = [float(read("power.draw")) for _ in range(5)]      # read right after earlier work
torch.manual_seed(0)
model = GPT(SIZES["10m"]).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
thread = threading.Thread(target=poll)
thread.start()
start = time.perf_counter()
for step in range(400):
    chunk = batch(32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(chunk[:, :-1], chunk[:, 1:])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
torch.cuda.synchronize()
seconds = time.perf_counter() - start
stop.set()
thread.join()
watts = [s[1] for s in samples]
joules = np.trapezoid(watts, [s[0] for s in samples])
tokens = 400 * 32 * 256
print(f"idle reading {np.mean(idle):.0f} W, training {seconds:.1f} s, mean {np.mean(watts):.1f} W, max {max(watts):.0f} W")
print(f"utilisation {np.mean([s[2] for s in samples]):.0f}%, max temperature {max(s[3] for s in samples):.0f} C, {len(samples)} samples")
print(f"energy {joules:.0f} J for {tokens:,} tokens = {joules / tokens * 1000:.3f} J per 1000 tokens")
```

```text
idle reading 101 W, training 11.2 s, mean 116.5 W, max 120 W
utilisation 95%, max temperature 49 C, 79 samples
energy 1290 J for 3,276,800 tokens = 0.394 J per 1000 tokens
```

The card runs at 95% utilisation, so it is not waiting for data, the temperature is 49 degrees, and power is far from its 180-watt limit, because our small model does not occupy all the card's units. Note the idle reading: 101 watts, close to training, because it was read right after earlier work while the card was still in a high performance state; this card's real idle is about 5 watts. That is the second mistake in the list below, so do not subtract a reading like that from the energy. When we repeated the measurement while another model was running on the card, the figures were meaningless: measure with the card doing your work alone. Energy per token is a figure fit for comparison: repeat the measurement after any optimisation, and if it drops you have really saved energy.

## Common mistakes

- **Reading power once.** Power fluctuates; take many samples and integrate over time.
- **Measuring idle right after load.** The card stays in a high performance state for seconds after work.
- **Forgetting the rest of the machine.** The card is not all of the consumption.
- **A carbon figure without the grid stated.**
- **Ignoring temperature in long runs.** Thermal slowdown is silent.

## Exercises

**1.** A card draws 300 watts for 24 hours. How many kilowatt-hours?

<details>
<summary>Solution</summary>

$0.3 \times 24 = 7.2$ kilowatt-hours.

</details>

**2.** Utilisation is 40% during training. What does it mean?

<details>
<summary>Solution</summary>

The card is idle 60% of the time, usually waiting for data loading or Python instructions. Improve data loading or grow the batch.

</details>

**3.** Why measure the energy above idle?

<details>
<summary>Solution</summary>

Because idle power is used even without training, and the difference is what training itself costs, the figure your optimisations change.

</details>

## Summary

- Energy = power integrated over time; divide by tokens for comparison.
- Monitor utilisation, temperature, slowdown flags and power.
- Carbon = energy × grid intensity, and the grid changes the figure twenty-fold.
- Our model: about 0.39 joules per thousand tokens on the card.

## References

1. Strubell et al. (2019), [Energy and Policy Considerations for Deep Learning in NLP](https://arxiv.org/abs/1906.02243)
2. Patterson et al. (2021), [Carbon Emissions and Large Neural Network Training](https://arxiv.org/abs/2104.10350)
3. Luccioni et al. (2022), [Estimating the Carbon Footprint of BLOOM, a 176B Parameter Language Model](https://arxiv.org/abs/2211.02001)
4. NVIDIA, [nvidia-smi documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/06-energy-and-monitoring.md) · [Previous: Distributed training](../20-infrastructure/05-distributed-training.md) · [Next: How to write a good prompt](../21-prompting-and-rag/01-prompt-basics.md)
<!-- /nav -->
