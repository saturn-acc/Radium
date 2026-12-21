"""Read GGUF architecture metadata for Radium adapter exports."""
from functools import lru_cache
import json
from pathlib import Path
import struct

GGUF_ROOT = Path(__file__).resolve().parent / "layers" / "llamacpp_v1"


@lru_cache(maxsize=1)
def gguf_catalog():
    """GGUF architecture and Hugging Face class names shared by the exporters."""
    return json.loads((GGUF_ROOT / "catalog.json").read_text(encoding="utf8"))


def gguf_architecture(path, *, require_weights=False):
    """Read only v2/v3 metadata. Skip token arrays and never load tensors."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with path.open("rb") as file:
        size = path.stat().st_size

        def read(n):
            data = file.read(n)
            if len(data) != n:
                raise ValueError(f"Truncated GGUF metadata in {path}")
            return data

        if read(4) != b"GGUF":
            raise ValueError(f"Invalid GGUF magic in {path}")
        version = read(4)
        order = "<" if version[0] else ">"
        if struct.unpack(order + "I", version)[0] not in (2, 3):
            raise ValueError("Expected GGUF v2 or v3")

        def number(fmt="Q"):
            return struct.unpack(order + fmt, read(struct.calcsize(fmt)))[0]

        def string():
            length = number()
            if length > 65535:
                raise ValueError("Invalid GGUF key or architecture length")
            return read(length).decode("utf8")

        def skip(n):
            if n > size - file.tell():
                raise ValueError("Truncated GGUF metadata")
            file.seek(n, 1)

        tensor_count = number()
        count = number()
        if count > 1_000_000:
            raise ValueError("Excessive GGUF metadata count")
        fields = {}
        for _ in range(count):
            key = string()
            kind = number("I")
            if key in ("general.architecture", "general.type", "adapter.type"):
                if kind != 8 or key in fields:
                    raise ValueError(f"Invalid GGUF {key}")
                fields[key] = string()
                continue
            length = 1
            if kind == 9:
                kind, length = number("I"), number()
            if kind == 8:
                if length > 10_000_000:
                    raise ValueError("Excessive GGUF string count")
                for _ in range(length):
                    skip(number())
            elif kind in sizes:
                skip(length * sizes[kind])
            else:
                raise ValueError(f"Unsupported GGUF metadata type {kind}")
    if fields.get("general.type", "model") != "model" or "adapter.type" in fields:
        raise ValueError(f"Expected a base GGUF model, got an adapter or auxiliary file: {path.name}")
    if not fields.get("general.architecture"):
        raise ValueError(f"Missing general.architecture in {path}")
    if require_weights and not tensor_count:
        raise ValueError("Missing graph weights in this GGUF. Use --llamacpp-reference for metadata only.")
    return fields["general.architecture"]
