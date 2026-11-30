import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically using a temporary file in the target directory."""
    directory = path.parent.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8", delete_on_close=False) as output:
        output.write(content)
        output.close()
        Path(output.name).replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Serialize JSON and write it atomically."""
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
