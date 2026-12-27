"""قراءة وكتابة رأس ملف GGUF (الإصدار 3)، الصيغة التي يقرؤها llama.cpp: بيانات وصفية ثم وصف المصفوفات ثم بياناتها."""
import struct

import numpy as np

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16"}
ALIGNMENT = 32


def _string(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _value(f, kind):
    if kind == STRING:
        return _string(f)
    if kind == ARRAY:
        item, n = struct.unpack("<IQ", f.read(12))
        values = [_value(f, item) for _ in range(n)]
        return values if n <= 8 else values[:8] + [f"... {n} items"]   # المصفوفات الكبيرة كمفردات الـtokenizer تُختصر
    fmt = SCALARS[kind]
    return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]


def read_header(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, tensors, kvs = struct.unpack("<IQQ", f.read(20))
        meta = {}
        for _ in range(kvs):
            key = _string(f)
            (kind,) = struct.unpack("<I", f.read(4))
            meta[key] = _value(f, kind)
        info = []
        for _ in range(tensors):
            name = _string(f)
            (dims,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack(f"<{dims}Q", f.read(8 * dims))
            kind, offset = struct.unpack("<IQ", f.read(12))
            info.append((name, shape, TYPES.get(kind, kind), offset))
    return version, meta, info


def _pack_value(v):
    if isinstance(v, str):
        b = v.encode("utf-8")
        return struct.pack("<I", STRING) + struct.pack("<Q", len(b)) + b
    if isinstance(v, int):
        return struct.pack("<IQ", 10, v)
    return struct.pack("<If", 6, v)


def write(path, meta, tensors):
    """يكتب ملف GGUF بمصفوفات float32. الأبعاد تُكتب معكوسة لأن ggml يبدأ بالبعد الأسرع تغيرًا."""
    blobs, offset, head = [], 0, b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, v in meta.items():
        k = key.encode()
        head += struct.pack("<Q", len(k)) + k + _pack_value(v)
    for name, array in tensors.items():
        a = np.ascontiguousarray(array, dtype=np.float32)
        n = name.encode()
        head += struct.pack("<Q", len(n)) + n + struct.pack("<I", a.ndim) + struct.pack(f"<{a.ndim}Q", *a.shape[::-1])
        head += struct.pack("<IQ", 0, offset)
        blobs.append(a.tobytes())
        offset += -(-len(blobs[-1]) // ALIGNMENT) * ALIGNMENT
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % ALIGNMENT))
        for b in blobs:
            f.write(b + b"\0" * (-len(b) % ALIGNMENT))
