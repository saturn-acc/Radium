"""Terminal output shared by Radium's compiler backends."""

import os
import shutil
import sys
from pathlib import Path


_STYLES = {"success": "1;32", "accent": "1;36", "bold": "1", "muted": "2"}


def style(text, role):
    if not sys.stdout.isatty() or "NO_COLOR" in os.environ or os.getenv("TERM") == "dumb":
        return str(text)
    return f"\033[{_STYLES.get(role, role)}m{text}\033[0m"


# The two halves of the tile use single-cell block characters. Padding is
# applied before color so the right edge stays aligned with and without ANSI.
_TILE = (
    " ▄██▄   ▄██▄        ·    ▄",
    "██  ██ ██  ██    ▄      ▟█▙",
    " ▀██▀   ▀██▀    ▀█▀   ▀▀███▀▀",
    "██  ██ ██  ██    ▀   ·  ▝█▘",
    " ▀██▀   ▀██▀             ▀",
    "",
    "██████████▄",
    "████   ▀████        ▄██████▄",
    "████    ████      ▄██▀  ▀████",
    "████▄▄▄████▀             ▄███",
    "█████████▀       ▄███████████",
    "████  ▀███▄     ████     ████",
    "████    ▀███▄   ▀███▄▄▄▄█████",
    "████      ▀███    ▀████▀▀ ▀██",
    "",
    "R A D I U M     ───────── ░▒▓",
)
# Lime highlights, fluorescent green lettering and a darker frame.
_GRADIENT = (193, 193, 192, 156, 156, 155, 155, 119, 119, 118, 82, 82, 83, 83, 83, 77)


_SMALL_TILE = (
    "▄▀▄ ▄▀▄          ▄",
    "█▀█ █▀█     ▄  ▀███▀",
    " ▀   ▀           ▀",
    "██████▄      ▄▄▄▄",
    "██   ▄██   ▀▀   ██",
    "██████▀    ▄██████",
    "██  ▀██▄  ██    ██",
    "██    ▀██  ▀███▀▀█",
    "R A D I U M      ░▒▓",
)


def _indexed():
    return ("256color" in os.getenv("TERM", "") or os.getenv("COLORTERM") in ("truecolor", "24bit")
            or os.getenv("TERM_PROGRAM") == "Apple_Terminal")


def _utf8():
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return encoding.lower().replace("-", "") == "utf8"


def _interactive():
    return sys.stdout.isatty() and os.getenv("TERM") != "dumb" and _utf8()


def logo(*, small=False):
    colors = _indexed()
    edge = "38;5;34" if colors else "32"
    rows = _SMALL_TILE if small else _TILE
    width = max(map(len, rows))
    border = "─" * (width + 4)
    yield style(f"╭{border}╮", edge)
    side = style("│", edge)
    for i, row in enumerate(rows):
        color = _GRADIENT[i * (len(_GRADIENT) - 1) // (len(rows) - 1)]
        ink = f"38;5;{color}" if colors else "1;32"
        yield f"{side}  {style(row.ljust(width), ink)}  {side}"
    yield style(f"╰{border}╯", edge)


def show_logo():
    """An explicit preview always shows the full tile, even in a pipe."""
    if _utf8():
        print(*logo(), sep="\n")
    else:
        print("[ 88 Ra | RADIUM ]")


def welcome():
    edge = "38;5;34" if _indexed() else "32"
    green = "1;38;5;119" if _indexed() else "1;32"
    command = style("radium", "bold")
    title = f"{style('Radium', green)} model compiler"
    examples = (
        f"{command} OWNER/MODEL --backend sglang",
        f"{command} MODEL.gguf --backend llama.cpp",
        f"{command} --list",
        f"{command} --help",
    )
    hint = f"Use {style('-o FILE', 'bold')} to set the adapter path."
    columns, lines = shutil.get_terminal_size()
    interactive = _interactive()
    if interactive and columns >= 78 and lines >= 22:
        guide = {
            2: title,
            4: style("Compile", green),
            5: examples[0], 6: examples[1],
            8: style("Explore", green),
            9: examples[2], 10: examples[3],
            12: style("Output", green),
            13: hint,
        }
        for index, row in enumerate(logo()):
            print(row + ("    " + guide[index] if index in guide else ""))
    else:
        if interactive and columns >= 35 and lines >= 30:
            print(*logo(), sep="\n")
        elif interactive and columns >= 26 and lines >= 23:
            print(*logo(small=True), sep="\n")
        elif interactive and columns >= 22:
            print(style("╭──────────────╮", edge))
            print(style("│", edge) + style(" 88  Ra   ░▒▓ ", green) + style("│", edge))
            print(style("╰──────────────╯", edge))
        print(title + "\n")
        for example in examples:
            print("  " + example)
        print("\n" + hint)
    print("\nDefault output folder")
    print(style(Path.cwd(), green))


def engine_suffix(backend):
    return {"sglang": "-sglang-engine.py", "llama.cpp": "-llamacpp-engine.cpp"}.get(backend, "-engine.py")


def saved(output, backend, *, reference=False):
    """Keep the full filename on a line of its own, even in narrow terminals."""
    if reference:
        kind = "llama.cpp reference source"
    elif backend in ("llama.cpp", "sglang"):
        kind = "SGLang adapter" if backend == "sglang" else "llama.cpp adapter"
    else:
        kind = f"Python model adapter ({backend})"
    if _interactive():
        columns, lines = shutil.get_terminal_size()
        if columns >= 35 and lines >= 28:
            show_logo()
        elif columns >= 26 and lines >= 17:
            print(*logo(small=True), sep="\n")
        else:
            print(style("88 Ra", "success"))
    print(style("Saved", "success"), kind)
    print(style(output.resolve(), "accent"), flush=True)
