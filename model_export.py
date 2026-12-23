"""Write native SGLang and llama.cpp source files."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def write_source(path, source):
    """Validate the entire generated module before replacing an existing adapter."""
    compile(source, str(path), "exec")
    write_text_atomic(path, source)


def write_text_atomic(path, source):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            temp.write(source)
            temp.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
