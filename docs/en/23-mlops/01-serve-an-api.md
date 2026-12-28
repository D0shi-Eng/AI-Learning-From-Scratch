<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/01-serve-an-api.md) · [Previous: Evaluating agents](../22-agents/07-evaluating-agents.md) · [Next: Docker](../23-mlops/02-docker.md)
<!-- /nav -->

# Serve your model as an API

## What you will learn

- How your model reaches people: an API that receives a request and returns a prediction.
- Building a small HTTP server with Python's standard library: a prediction endpoint, a health endpoint, and input validation.
- Why the model is loaded once, and why the API rejects bad input with code 400.

## The problem

You trained an excellent model in a Jupyter notebook. Your friend wants to use it from a mobile app, and your colleague from a website. You will not send them the notebook and ask them to install Python and PyTorch. You want an address on the network: they send data to it, and the prediction comes back. And you want it to reject wrong data clearly, not crash, or worse: silently return a meaningless prediction.

## An everyday example

An order window at a fast-food restaurant: the customer does not enter the kitchen. They place an order in a known format ("burger, no onions"), and the clerk checks the order is on the menu, then comes back with the meal. If they order something not available, they are told immediately. The kitchen (the model) is ready all day; it is not rebuilt for every order.

## The idea in a picture

```mermaid
sequenceDiagram
    participant A as App
    participant S as Server
    participant M as Model (loaded once)
    A->>S: POST /predict {"features": [...]}
    S->>S: validate: count and type
    S->>M: predict
    M->>S: class + probability
    S->>A: 200 {"label": "...", "probability": ...}
    A->>S: POST /predict {"features": "abc"}
    S->>A: 400 {"error": "..."}
```

## Explanation

**HTTP in two sentences.** The client sends a request with a method (GET to read, POST to send), a path such as `/predict`, and a data body, usually JSON. The server returns a status code and a body: 200 success, 400 "your request is wrong", 404 "no such path", and 500 "error on my side". The right code matters: the client app decides from it whether to retry or fix its request.

**Load the model once.** Loading the model from disk may take seconds, and loading it with every request makes every request slow. We load it once when the server starts and keep it in memory. And a `/health` endpoint tells whoever runs the server "I am ready": deployment systems check it before sending requests, and restart the server if it stops responding.

**Validate every input.** The API is a trust boundary: anyone may send anything. We check that the body is valid JSON, the field exists, the number of features is right, and every value is a number. Most importantly: we check that the values are in a sensible range. A flower model trained on lengths between 0 and 8 centimetres will return a confident prediction for a length of 9,000, and that is more dangerous than an error message.

**From experiment to production.** Here we use `http.server` from Python's standard library so the code runs without any installation, and so you see every step. In production, frameworks such as FastAPI are used; they generate validation and documentation from data types automatically and serve many requests in parallel. The idea is the same: load once, validate, predict, return the right code.

## Work it out by hand

A model taking 4 features. The request `{"features": [5.1, 3.5, 1.4]}` has only 3: 400. And `{"features": [5.1, 3.5, 1.4, "x"]}`: the fourth is not a number: 400. And `{"features": [5.1, 3.5, 1.4, 900]}`: a number, but outside the training range (the maximum is about 2.5 for the fourth feature): also 400. Only `{"features": [5.1, 3.5, 1.4, 0.2]}` reaches the model.

## Try it in code

```python
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
model = LogisticRegression(max_iter=1000).fit(iris.data, iris.target)   # loaded once when the server starts
low, high = iris.data.min(0), iris.data.max(0)
margin = (high - low) * 0.25                                           # a margin around the training range

def validate(body):
    try:
        features = json.loads(body)["features"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None, 'send JSON like {"features": [4 numbers]}'
    if not isinstance(features, list) or len(features) != 4:
        return None, "features must be a list of 4 numbers"
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in features):
        return None, "every feature must be a number"
    x = np.array(features, float)
    if np.any(x < low - margin) or np.any(x > high + margin):
        return None, "values outside the range the model was trained on"
    return x, None

class Handler(BaseHTTPRequestHandler):
    def reply(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200, {"status": "ok"}) if self.path == "/health" else self.reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, {"error": "not found"})
        x, error = validate(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if error:
            return self.reply(400, {"error": error})                    # a wrong request never reaches the model
        probabilities = model.predict_proba([x])[0]
        best = int(probabilities.argmax())
        self.reply(200, {"label": str(iris.target_names[best]), "probability": round(float(probabilities[best]), 3)})

    def log_message(self, *args):
        pass

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)               # port 0: the system picks a free port
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_address[1]}"

def call(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode() if not isinstance(payload, str) else payload.encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data), timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())

print("GET  /health ->", *call("/health"))
for payload in ({"features": [5.1, 3.5, 1.4, 0.2]}, {"features": [6.7, 3.0, 5.2, 2.3]}, {"features": [5.1, 3.5, 1.4]},
                {"features": [5.1, 3.5, 1.4, "x"]}, {"features": [5.1, 3.5, 1.4, 900]}, "not json"):
    print(f"POST /predict {json.dumps(payload):38} ->", *call("/predict", payload))
print("GET  /train  ->", *call("/train"))
server.shutdown()
```

```text
GET  /health -> 200 {'status': 'ok'}
POST /predict {"features": [5.1, 3.5, 1.4, 0.2]}     -> 200 {'label': 'setosa', 'probability': 0.982}
POST /predict {"features": [6.7, 3.0, 5.2, 2.3]}     -> 200 {'label': 'virginica', 'probability': 0.92}
POST /predict {"features": [5.1, 3.5, 1.4]}          -> 400 {'error': 'features must be a list of 4 numbers'}
POST /predict {"features": [5.1, 3.5, 1.4, "x"]}     -> 400 {'error': 'every feature must be a number'}
POST /predict {"features": [5.1, 3.5, 1.4, 900]}     -> 400 {'error': 'values outside the range the model was trained on'}
POST /predict "not json"                             -> 400 {'error': 'send JSON like {"features": [4 numbers]}'}
GET  /train  -> 404 {'error': 'not found'}
```

The server started on a free port, and the health endpoint replied 200. The two correct requests returned the class and its probability. The four wrong requests were all rejected with 400 and a message telling the client exactly what is wrong, including the length of 900 that the model would have given a confident prediction had it reached it. And the non-existent path returned 404. This is the skeleton of every model API in production, however big.

## Common mistakes

- **Loading the model with every request.** Every request becomes slow.
- **No input validation.** The API is a trust boundary; anyone sends anything.
- **Accepting values outside the training range.** A confident meaningless prediction is more dangerous than an error.
- **Code 200 with an error message.** The client does not know its request failed.
- **No health endpoint.** The deployment system cannot tell when the server is ready or down.

## Exercises

**1.** What is the right code when the server runs out of memory during prediction?

<details>
<summary>Solution</summary>

500: the error is on the server's side, not in the client's request.

</details>

**2.** Why do we use port 0 in the code?

<details>
<summary>Solution</summary>

So the system picks a free port, and the server does not fail if a specific port is busy.

</details>

**3.** A feature's training range is 1 to 7, and the margin is 25% of the range. What is the maximum accepted value?

<details>
<summary>Solution</summary>

$7 + 0.25 \times 6 = 8.5$.

</details>

## Summary

- The API: an HTTP request with JSON, and a prediction returned with the right status code.
- Load the model once, and add a health endpoint.
- Validate shape, type and range; we measured: four wrong requests rejected with 400.
- In production, frameworks such as FastAPI; the same idea.

## References

1. Python documentation, [http.server: HTTP servers](https://docs.python.org/3/library/http.server.html)
2. Fielding, Nottingham & Reschke (2022), [RFC 9110: HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110)
3. FastAPI, [First steps](https://fastapi.tiangolo.com/tutorial/first-steps/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/01-serve-an-api.md) · [Previous: Evaluating agents](../22-agents/07-evaluating-agents.md) · [Next: Docker](../23-mlops/02-docker.md)
<!-- /nav -->
