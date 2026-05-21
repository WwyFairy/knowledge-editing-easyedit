from __future__ import annotations

import os
from pathlib import Path


def find_nethook() -> Path:
    candidates = []
    env_home = os.environ.get("EASYEDIT_HOME")
    if env_home:
        candidates.append(Path(env_home))
    candidates.extend([Path.cwd() / "EasyEdit", Path.cwd().parent / "EasyEdit"])

    for root in candidates:
        path = root / "easyeditor" / "util" / "nethook.py"
        if path.exists():
            return path
    raise SystemExit(
        "Cannot find EasyEdit/easyeditor/util/nethook.py. "
        "Run this from the project root or set EASYEDIT_HOME."
    )


def main() -> None:
    path = find_nethook()
    text = path.read_text(encoding="utf-8")

    old = "def retain_hook(m, inputs, output, kwargs=None):"
    new = "def retain_hook(m, inputs, kwargs_or_output, output=None):"
    if old not in text and new not in text:
        raise SystemExit("Unexpected nethook.py layout; please patch manually.")

    if old in text:
        text = text.replace(old, new, 1)
        marker = "            if retain_input:\n"
        replacement = (
            "            if output is None:\n"
            "                kwargs = None\n"
            "                output = kwargs_or_output\n"
            "            else:\n"
            "                kwargs = kwargs_or_output\n"
            "\n"
            "            if retain_input:\n"
        )
        if marker not in text:
            raise SystemExit("Cannot find retain_input block; please patch manually.")
        text = text.replace(marker, replacement, 1)
        path.write_text(text, encoding="utf-8")
        print(f"Patched {path}")
    else:
        print(f"{path} already appears patched")


if __name__ == "__main__":
    main()
