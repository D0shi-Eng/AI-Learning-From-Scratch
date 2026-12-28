<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/03-cuda-setup.md) · [Previous: VRAM arithmetic](../20-infrastructure/02-vram-math.md) · [Next: Cloud and cost](../20-infrastructure/04-cloud-and-cost.md)
<!-- /nav -->

# Setting up CUDA

## What you will learn

- The three layers: the card driver, the CUDA runtime inside PyTorch, and the developer toolkit.
- Compute capability, and why our card needed the cu128 build.
- Checking the whole environment with a few commands.

## The problem

"torch.cuda.is_available() returns False" is one of the most common beginner problems, along with "no kernel image is available for execution on the device". The cause is usually not a fault but a mismatch between three layers of software, each with its own version number. This lesson explains the layers, builds a function that checks compatibility, and shows this machine's environment as it is.

## An everyday example

An imported appliance. It needs a wall socket with the right voltage (the driver), a plug adapter matching the socket (the CUDA runtime), and the appliance itself must be designed for that voltage (compute capability). If you want to repair it yourself you need an extra toolkit (the developer toolkit), but running it does not.

## The idea in a picture

```mermaid
flowchart TB
    D["Driver: sets the highest supported CUDA"] --> R["CUDA inside the PyTorch wheel: cu128"]
    R --> K["Kernels compiled for given compute capabilities"]
    K --> G["Card: compute capability 12.0"]
    T["Toolkit nvcc: only to compile extensions"] -.-> K
```

## Explanation

**The driver.** Software installed with the operating system that sets the highest CUDA version programs may use. A newer driver runs older CUDA programs. Its number and the highest supported CUDA appear at the top of `nvidia-smi` output.

**CUDA inside PyTorch.** PyTorch wheels carry their own CUDA libraries: the version shown in `torch.version.cuda`. You do not need a separate CUDA install to use PyTorch. You choose the version from the install link, such as `cu128`, and its only requirement is that the driver supports it.

**Compute capability.** A number describing the card's generation: 8.6 for the RTX 30 series, 8.9 for the 40 series, and 12.0 for the Blackwell 50 series. PyTorch kernels are precompiled for a given list of capabilities. A card newer than the list shows up as available but fails at the first computation with "no kernel image". The first PyTorch builds with kernels for 12.0 came with CUDA 12.8. That is why we installed `torch==2.11.0+cu128` in this course.

**The toolkit.** `nvcc` and its libraries are only needed if you compile CUDA code yourself, such as a C++ extension or a library that ships no prebuilt wheels. For training and running with PyTorch it is not needed. In CI, where there is no card, we install the processor-only PyTorch wheel, which is much smaller.

```bash
# check the driver and the highest supported CUDA
nvidia-smi
# install PyTorch with CUDA 12.8 in an isolated environment
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

On Linux, write `.venv/bin/python` instead of `.venv/Scripts/python`. The `+cu128` suffix matters: without it, pip treats an installed processor-only build as good enough and does not replace it.

## Work it out by hand

A card with capability 12.0 and a PyTorch wheel compiled for capabilities 8.0, 8.6 and 9.0 only. The card shows in `is_available()`, but there is no kernel compiled for 12.0. Sometimes the driver can compile intermediate PTX code at run time if the wheel has it, but the safe path is a wheel that includes 12.0 explicitly. The fix: a cu128 wheel or newer, provided the driver supports CUDA 12.8, that is, driver 570 or newer.

## Try it in code

```python
def parse_smi(line):
    """parses one line of nvidia-smi --query-gpu=... --format=csv,noheader"""
    name, driver, cap, memory = (part.strip() for part in line.split(","))
    return {"name": name, "driver": float(driver.split(".")[0]), "cap": tuple(int(x) for x in cap.split(".")), "memory_mib": int(memory.split()[0])}

# minimum CUDA with kernels per generation, and minimum driver per CUDA
MIN_CUDA = {(8, 6): 11.1, (8, 9): 11.8, (9, 0): 11.8, (12, 0): 12.8}
MIN_DRIVER = {11.8: 520, 12.1: 530, 12.4: 550, 12.6: 560, 12.8: 570}

def check(card, wheel_cuda):
    problems = []
    if wheel_cuda < MIN_CUDA.get(card["cap"], 0):
        problems.append(f"wheel CUDA {wheel_cuda} has no kernels for capability {card['cap']}: use cu{str(MIN_CUDA[card['cap']]).replace('.', '')} or newer")
    if card["driver"] < MIN_DRIVER.get(wheel_cuda, 0):
        problems.append(f"driver {card['driver']:.0f} is too old for CUDA {wheel_cuda}: needs {MIN_DRIVER[wheel_cuda]}+")
    return problems or ["compatible"]

cards = ["NVIDIA GeForce RTX 5060 Ti, 621.47, 12.0, 16311 MiB", "NVIDIA GeForce RTX 3060, 535.10, 8.6, 12288 MiB"]
for line in cards:
    card = parse_smi(line)
    for wheel in (12.1, 12.8):
        print(f"{card['name']} with cu{str(wheel).replace('.', '')}: {'; '.join(check(card, wheel))}")
```

```text
NVIDIA GeForce RTX 5060 Ti with cu121: wheel CUDA 12.1 has no kernels for capability (12, 0): use cu128 or newer
NVIDIA GeForce RTX 5060 Ti with cu128: compatible
NVIDIA GeForce RTX 3060 with cu121: compatible
NVIDIA GeForce RTX 3060 with cu128: driver 535 is too old for CUDA 12.8: needs 570+
```

The 50-series card needs cu128, and the 30-series card with an old driver works with cu121 and not with cu128 until its driver is updated. Now this machine's environment as it is:

<!-- skip: needs a graphics card -->
```python
import subprocess, sys, torch

print("python:", sys.version.split()[0], " torch:", torch.__version__, " CUDA in wheel:", torch.version.cuda, " cuDNN:", torch.backends.cudnn.version())
print("card available:", torch.cuda.is_available())
props = torch.cuda.get_device_properties(0)
print(f"card: {props.name}  capability: {props.major}.{props.minor}  units: {props.multi_processor_count}  memory: {props.total_memory / 2 ** 30:.1f} GiB")
print("capabilities compiled into this wheel:", torch.cuda.get_arch_list())
print("bfloat16 supported:", torch.cuda.is_bf16_supported())
query = "driver_version,compute_cap,temperature.gpu.tlimit,power.limit"
print("nvidia-smi:", subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
x = torch.randn(1024, 1024, device="cuda")
print("first computation works:", torch.isfinite(x @ x).all().item())
```

```text
python: 3.12.10  torch: 2.11.0+cu128  CUDA in wheel: 12.8  cuDNN: 91900
card available: True
card: NVIDIA GeForce RTX 5060 Ti  capability: 12.0  units: 36  memory: 15.9 GiB
capabilities compiled into this wheel: ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']
bfloat16 supported: True
nvidia-smi: 621.47, 12.0, 54, 180.00 W
first computation works: True
```

Every layer is compatible: the wheel carries CUDA 12.8 with kernels for capability 12.0, the driver is newer than 570, and the first computation succeeded. These few lines are the first thing to run for any card problem.

## Common mistakes

- **Installing the CUDA Toolkit to use PyTorch.** The wheel carries what it needs.
- **An old wheel for a new card.** The card shows up and the kernels fail.
- **Installing the processor wheel by mistake.** `pip install torch` without the index link may install a build without CUDA on Windows.
- **Updating the driver mid-project without need.** It may break other tools. Update when needed and with a way back.
- **Mixing Python environments.** Install in an isolated environment per project.

## Exercises

**1.** `torch.version.cuda` returns None. What is wrong?

<details>
<summary>Solution</summary>

The installed wheel is processor-only. Reinstall from the cu128 link or the version suited to your card.

</details>

**2.** A card with capability 8.9 and driver 560. Does cu128 work?

<details>
<summary>Solution</summary>

No, the driver is older than 570. Either update the driver, or use cu126, which needs 560 and has kernels for 8.9.

</details>

**3.** Why does CI install the processor wheel?

<details>
<summary>Solution</summary>

Because CI servers have no card, the processor wheel is much smaller and faster to install, and the code that runs in CI is written for the processor.

</details>

## Summary

- Three layers: the driver, CUDA inside the PyTorch wheel, and the optional toolkit.
- The driver sets the highest CUDA, and compute capability sets the minimum wheel with kernels for the card.
- Our card is 12.0, so it needed cu128 and driver 570 or newer.
- Check with a few lines before searching any error.

## References

1. NVIDIA, [CUDA Toolkit Release Notes: driver compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)
2. NVIDIA, [CUDA GPUs: compute capability](https://developer.nvidia.com/cuda-gpus)
3. PyTorch, [Get Started Locally](https://pytorch.org/get-started/locally/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/03-cuda-setup.md) · [Previous: VRAM arithmetic](../20-infrastructure/02-vram-math.md) · [Next: Cloud and cost](../20-infrastructure/04-cloud-and-cost.md)
<!-- /nav -->
