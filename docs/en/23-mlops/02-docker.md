<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/02-docker.md) · [Previous: Serve your model as an API](../23-mlops/01-serve-an-api.md) · [Next: ONNX](../23-mlops/03-onnx.md)
<!-- /nav -->

# Docker

## What you will learn

- Why "works on my machine" is not enough, and how containers (Docker) fix it.
- Writing a good Dockerfile: a pinned base image, an order that uses layers well, and an unprivileged user.
- Checking a Dockerfile automatically with written rules, and computing what gets rebuilt on each change.

## The problem

The model server from the previous lesson works on your machine: Python 3.12, sklearn 1.10, and certain system libraries. The company server has Python 3.9 and an old sklearn, so loading fails or, worse, works with slightly different results. Your colleague is on Windows, and the server on Linux. How do you ship "the whole environment" with the code, so it runs the same way everywhere?

## An everyday example

The shipping container: before it, goods were loaded piece by piece, and every port handled them its own way. After it, a metal box of a standard size: loaded once at the factory, moved by ship, train or truck without being opened. A Docker container is a standard box for software: the code, libraries and settings together, running as-is on any machine with Docker.

## The idea in a picture

```mermaid
flowchart TB
    D["Dockerfile"] --> B["Build the image: one layer per instruction"]
    B --> L1["1. base image: python:3.12-slim"]
    L1 --> L2["2. libraries: requirements.txt"]
    L2 --> L3["3. the code: changes often"]
    L3 --> R["Run a container: an isolated copy of the image"]
```

## Explanation

**The image and the container.** An "image" is a fixed, read-only template: a small file system with Python, the libraries and the code. A "container" is a running copy of the image, isolated from the machine and from other containers. You build the image once and run many containers from it. And a container is not a virtual machine: it shares the host's kernel, so it starts in seconds and uses little memory.

**The Dockerfile and layers.** A Dockerfile is the build recipe: every instruction (`FROM`, `COPY`, `RUN`) creates a "layer". Docker caches layers: if nothing changed in an instruction and those before it, the layer is taken from the cache without rebuilding. But if a layer changes, every layer after it is rebuilt. So order matters: what changes rarely (the base image, the libraries) first, and what changes often (the code) last. A wrong order means reinstalling all libraries with every one-line code edit.

**Safety and stability rules.** Pin the base image version (`python:3.12-slim`, not `python:latest`), or the environment changes under your feet. Pin library versions in requirements.txt. Do not put secrets in the image (`ENV API_KEY=...`): anyone who gets the image reads them; pass them at run time. Run the program as a normal user (`USER`), not root, so an attacker does not own everything if they break into the server. And a `.dockerignore` file prevents copying large data and secret files into the image.

## Work it out by hand

A bad order: `FROM`, then `COPY . .` (all the code), then `RUN pip install`. Editing a line of code changes the `COPY` layer, so it and everything after it is rebuilt: reinstalling the libraries, minutes each time. A good order: `FROM`, then `COPY requirements.txt`, then `RUN pip install`, then `COPY . .`. A code edit changes only the last layer: seconds.

## Try it in code

```python
import re

bad = """FROM python:latest
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
ENV API_KEY=sk-123
CMD python serve.py"""

good = """FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "serve.py"]"""

def lint(dockerfile):
    lines = [l.strip() for l in dockerfile.splitlines() if l.strip()]
    rules = {
        "base image pinned": lambda: re.match(r"FROM \S+:(?!latest)\S+", lines[0]) is not None,
        "libraries installed before the code is copied": lambda: (
            min([i for i, l in enumerate(lines) if l.startswith("RUN pip")], default=99)
            < min([i for i, l in enumerate(lines) if re.match(r"COPY \. ", l)], default=99)),
        "no secrets in ENV": lambda: not any(re.match(r"ENV \S*(KEY|TOKEN|PASSWORD|SECRET)", l, re.I) for l in lines),
        "runs as a non-root user": lambda: any(l.startswith("USER ") and l != "USER root" for l in lines),
        "has a health check": lambda: any(l.startswith("HEALTHCHECK") for l in lines),
    }
    return [name for name, passes in rules.items() if not passes()]   # the rules that failed

def rebuilt(dockerfile, changed):
    """the first layer affected by the change, and all after it, are rebuilt"""
    lines = [l.strip() for l in dockerfile.splitlines() if l.strip() and not l.startswith(("EXPOSE", "CMD", "HEALTHCHECK", "USER", "ENV", "WORKDIR"))]
    first = next(i for i, l in enumerate(lines) if l.startswith("COPY") and (". " in l or changed in l))
    return lines[first:]

print("bad Dockerfile fails:", lint(bad))
print("good Dockerfile fails:", lint(good))
for name, dockerfile in (("bad", bad), ("good", good)):
    layers = rebuilt(dockerfile, "serve.py")
    print(f"{name}: editing serve.py rebuilds {len(layers)} layers, reinstalls libraries: {any('pip install' in l for l in layers)}")
```

```text
bad Dockerfile fails: ['base image pinned', 'libraries installed before the code is copied', 'no secrets in ENV', 'runs as a non-root user', 'has a health check']
good Dockerfile fails: []
bad: editing serve.py rebuilds 2 layers, reinstalls libraries: True
good: editing serve.py rebuilds 2 layers, reinstalls libraries: False
```

The linter found five errors in the bad file: an unpinned image, libraries after the code, a secret in ENV, running as root, and no health check. The good file passed every rule. And in the layer calculation: editing the code file in the bad file reinstalls all libraries, while in the good one it only recopies the code and the layer after it. These rules are checked automatically in CI (lesson 06), because people forget them.

## Common mistakes

- **A `latest` base image.** The environment changes without warning.
- **Copying code before installing libraries.** Every edit reinstalls.
- **Secrets in the image.** Anyone with the image reads them; pass them at run time.
- **Running as root.** Breaking into the server means owning everything.
- **Copying huge data and weights into the image without .dockerignore.** Gigabyte images and leaked secrets.

## Exercises

**1.** What is the difference between an image and a container?

<details>
<summary>Solution</summary>

The image is a fixed read-only template, and the container is an isolated running copy of it; one image runs many containers.

</details>

**2.** A Dockerfile has 6 layers, and the third layer changed. How many layers are rebuilt?

<details>
<summary>Solution</summary>

4: the third and everything after it.

</details>

**3.** How do you give the container an API key without putting it in the image?

<details>
<summary>Solution</summary>

At run time, as an environment variable or a secrets file provided by the deployment system, such as `docker run -e API_KEY=...` from a secrets store.

</details>

## Summary

- A container ships the whole environment with the code.
- Every instruction is a layer; what changes rarely goes first.
- Pin versions, keep secrets out of the image, and run as a normal user.
- We measured: the good order avoids reinstalling libraries with every edit.

## References

1. Docker, [Dockerfile best practices](https://docs.docker.com/build/building/best-practices/)
2. Docker, [Dockerfile reference](https://docs.docker.com/reference/dockerfile/)
3. Docker, [What is Docker? An overview](https://docs.docker.com/get-started/docker-overview/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/02-docker.md) · [Previous: Serve your model as an API](../23-mlops/01-serve-an-api.md) · [Next: ONNX](../23-mlops/03-onnx.md)
<!-- /nav -->
