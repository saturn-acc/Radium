"""Terminal rendering for the compiler and generated inference engines."""

import sys
import textwrap


class Terminal:
    """Shared with standalone engines via inspect.getsource. Use only the stdlib."""

    palette = {
        "base": ("0D0E0F", 232), "panel": ("151718", 233),
        "text": ("F5F6F3", 255), "muted": ("AFB4B0", 249),
        "edge": ("313534", 237), "lime": ("E0FA89", 192),
    }

    def __init__(self, stream=None, width=None):
        import os
        import shutil

        self.out = stream or sys.stdout
        self.width = min(width or shutil.get_terminal_size().columns, 112)
        encoding = getattr(self.out, "encoding", None) or "utf-8"
        self.active = (self.out.isatty() and os.getenv("TERM") != "dumb" and self.width >= 28
                       and encoding.lower().replace("-", "") == "utf8")
        self.color = self.active and "NO_COLOR" not in os.environ
        self.indexed = os.getenv("TERM_PROGRAM") == "Apple_Terminal" and not os.getenv("COLORTERM")
        self.pending = False

    def ink(self, text, role="text", background="base"):
        if not self.color:
            return text

        def code(key):
            rgb, index = self.palette[key]
            if self.indexed:
                return f"5;{index}"
            return "2;" + ";".join(map(str, bytes.fromhex(rgb)))

        bold = "1;" if role == "title" else ""
        fg = code("text" if role == "title" else role)
        return f"\033[{bold}38;{fg};48;{code(background)}m{text}\033[0m"

    @staticmethod
    def cells(text):
        import unicodedata
        return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1
                   for c in text)

    def fit(self, text, size):
        text = "".join(c if c.isprintable() else " " for c in text)
        if self.cells(text) > size:
            end = max(0, size - 1)
            while end and self.cells(text[:end]) >= size:
                end -= 1
            text = text[:end] + "…"
        return text + " " * (size - self.cells(text))

    def line(self, *parts):
        """A row of (text, role) spans. Never count ANSI bytes as columns."""
        room = self.width
        row = []
        for text, role in parts:
            if room <= 0:
                break
            size = min(self.cells(text), room)
            row.append(self.ink(self.fit(text, size), role))
            room -= size
        print("".join(row) + self.ink(" " * room), file=self.out)

    def header(self, section, name=""):
        label = "  RADIUM  "
        section = "│  " + section
        room = self.width - len(label) - len(section) - 4
        print(file=self.out)
        if room > 8:
            name = self.fit(name, room).strip()
            suffix = " " * (room - self.cells(name) + 2) + name
        else:
            suffix = ""
        self.line((label, "title"), (section, "muted"), (suffix, "text"))
        if room <= 8 and name:
            self.line(("  " + name, "text"))
        self.line(("─" * self.width, "edge"))

    def stage(self, message=""):
        if self.pending:
            print("\r\033[2K", end="", file=self.out, flush=True)
            self.pending = False
        if message and self.color:
            print(self.ink("  › ", "lime") + self.ink(self.fit(message, self.width-5), "muted"),
                  end="", file=self.out, flush=True)
            self.pending = True
        elif message and self.active:
            self.line(("  › " + message, "muted"))
            self.out.flush()

    def facts(self, pairs):
        parts = []
        used = 0
        for label, value in pairs:
            label = "  " + label + "  "
            value = str(value)
            size = len(label) + self.cells(value) + 1
            if parts and used + size > self.width:
                self.line(*parts)
                parts, used = [], 0
            parts += [(label, "muted"), (value + " ", "text")]
            used += size
        if parts:
            self.line(*parts)

    def response(self, display, count, seconds):
        import textwrap

        label = "  Model  "
        for paragraph in display.expandtabs(4).split("\n"):
            for chunk in textwrap.wrap(paragraph, self.width - 11, drop_whitespace=False) or [""]:
                # A wrapped string can still be wider than the terminal in CJK text.
                line, used = "", 0
                for char in chunk:
                    size = self.cells(char)
                    if used + size > self.width - 11:
                        self.line((label, "title"), (line, "text"))
                        label, line, used = " " * 9, "", 0
                    line += char
                    used += size
                self.line((label, "title"), (line, "text"))
                label = " " * 9
        speed = count / max(seconds, 1e-9)
        stats = f"{count} token{'s' if count != 1 else ''}  ·  {seconds:.2f} s  ·  {speed:.1f} tok/s"
        if len(stats) + 9 > self.width:
            stats = f"{speed:.1f} tok/s"
        self.line((label + stats, "muted"))


class CompilerTerminal(Terminal):
    def panel(self, title, rows, width):
        def border(s):
            return self.ink(s, "edge", "panel")

        yield border("┌─") + self.ink(" " + title + " ", "title", "panel") + border("─" * (width-len(title)-5) + "┐")
        for prefix, body, note in rows:
            if body == "End repeat":
                yield border("│  " + "─" * (width - 6) + "  │")
                continue
            if body == "Repeat":
                yield border("│  ── ") + self.ink("Repeat " + note, "title", "panel") + border(
                    " " + "─" * (width - 17 - len(note)) + "  │")
                continue
            space = width - 6
            prefix = self.fit(prefix, min(space, self.cells(prefix)))
            space -= self.cells(prefix)
            gap = space - self.cells(body) - self.cells(note)
            if gap < 2:
                note = ""
            body = self.fit(body, space - self.cells(note)) if space else ""
            yield (border("│  ") + self.ink(prefix, "muted", "panel") +
                   self.ink(body, "text", "panel") + self.ink(note, "muted", "panel") + border("  │"))
        yield border("└" + "─" * (width - 2) + "┘")

    def diagram(self, rows):
        recipe, graph = zip(*rows)
        if self.width < 74:
            for title, data in (("Recipe", recipe), ("Inference graph", graph)):
                for row in self.panel(title, data, self.width):
                    print(row, file=self.out)
        else:
            left = self.width * 2 // 5
            for a, b in zip(self.panel("Recipe", recipe, left),
                            self.panel("Inference graph", graph, self.width-left-2)):
                print(a + self.ink("  ") + b, file=self.out)


def welcome(ui):
    motto = "Don’t write an inference engine. Compile it."
    if not ui.active:
        print("Radium\n" + motto + "\n\nradium --list\nradium MODEL --backend atomic [--chat]\n", file=ui.out)
        return
    ui.header("Compiler")
    for line in textwrap.wrap(motto, ui.width - 4):
        ui.line(("  " + line, "title"))
    ui.line()
    for label, command in (("Models", "radium --list"),
                           ("Compile", "radium MODEL --backend atomic"),
                           ("Chat", "radium MODEL --backend atomic --chat"),
                           ("Options", "radium --help")):
        prefix = f"  {label:<10}"
        if len(prefix + command) <= ui.width:
            ui.line((prefix, "muted"), (command, "text"))
        else:
            ui.line((prefix, "muted"))
            for part in textwrap.wrap(command, ui.width-4, break_on_hyphens=False):
                ui.line(("    " + part, "text"))
    ui.line()
    ui.line(("  Backends  " if ui.width >= 34 else "  ", "muted"),
            ("torch", "lime"), ("  mps  atomic  sgl", "text"))
    ui.line(("─" * ui.width, "edge"))


def folded(steps):
    """Collapse consecutive identical, balanced regions without crossing a residual."""
    i = 0
    while i < len(steps):
        step_count = min(64, (len(steps) - i) // 2)
        depth = 0
        repeat, length = 1, 1
        for size in range(1, step_count + 1):
            action = steps[i + size - 1][0]
            depth += (action == "save") - (action == "add")
            if depth < 0:
                break
            if depth or steps[i:i+size] != steps[i+size:i+2*size]:
                continue
            copies = 2
            block = steps[i:i+size]
            while steps[i+copies*size:i+(copies+1)*size] == block:
                copies += 1
            # Prefer the whole local/global cycle over just its local prefix.
            if copies * size > repeat * length:
                length, repeat = size, copies
        yield repeat, steps[i:i+length]
        i += repeat * length


def graph_rows(config, source):
    """Pair recipe operations with the resolved computation, including skip paths."""
    steps = [(op, tuple(config.layers[i] for i in group)) for op, group in config.execution_steps()]
    rows = []
    number = 0
    depth = 0

    def add(recipe, link, node, detail=""):
        nonlocal number
        if recipe:
            number += 1
        rows.append(((f"{number:02}  " if recipe else "", recipe, ""), (link, node, detail)))

    words = set(" ".join(line.partition("#")[0] for line in source.splitlines()).split())
    if "tokenizer" in words or config.tokenizer:
        add("tokenizer", "      ", "token IDs")
    implicit = (config.parallel_attention_mlp or config.tokenizer == "byte") and not source.lstrip().startswith("{")
    for repeat, block in folded(steps):
        if repeat > 1:
            rows.append((("", "Repeat", f"×{repeat}"), ("", "Repeat", f"×{repeat}")))
        for action, group in block:
            rail = "│  " * depth
            if action == "save":
                add("save input", rail + "┌──┤  ", "input")
                depth += 1
            elif action == "add":
                depth -= 1
                add("add input", "│  " * depth + "└─→⊕  ", "add")
            elif action == "parallel":
                add(group[0][0], rail + "┌──┬─→ ", group[0][0])
                add(group[1][0], rail + "│  └─→ ", group[1][0])
                add("", rail + "└────→ ", "add", "3 inputs")
            else:
                name, settings = group[0]
                note = ""
                if name == "attention":
                    note = f"{settings['heads']} Q · {settings['kv_heads']} KV"
                    if settings.get("gated") or settings.get("sliding_window"):
                        window = settings.get("sliding_window")
                        note = f"window {window}" if window else "full"
                        if settings.get("rotary_axes"):
                            note += " · M-RoPE"
                        else:
                            note += " · RoPE" if settings.get("rotary_frequencies") else " · NoPE"
                elif name == "gated_deltanet":
                    note = f"{settings['key_heads']} K · {settings['value_heads']} V · conv {settings['kernel_size']}"
                elif name == "causal_conv1d":
                    note = f"kernel {settings['kernel_size']}"
                elif name == "moe":
                    note = f"top {settings['top_k']} of {settings['experts']}"
                elif name in ("embedding", "lm_head"):
                    dims = (config.vocab, config.width)
                    a, b = dims if name == "embedding" else dims[::-1]
                    note = f"{a:,} → {b:,}"
                    if settings.get("softcap"):
                        note = f"softcap {settings['softcap']:g}"
                elif "inner_width" in settings:
                    note = f"{settings['inner_width']:,} hidden"
                skip = action == "layer" and name in {"attention", "gated_deltanet", "moe", "mlp", "swiglu", "geglu", "geglu_tanh"}
                label = name
                if name == "attention" and settings.get("gated"):
                    label = name = "gated_attention"
                if implicit and name in ("embedding", "lm_head") and name not in words:
                    label = ""
                elif name == "moe" and f"moe:{settings['experts']}:{settings['top_k']}" in words:
                    label = f"moe:{settings['experts']}:{settings['top_k']}"
                elif "inner_width" in settings and f"{name}:{settings['inner_width']}" in words:
                    label = f"{name}:{settings['inner_width']}"
                link = "┌──↓  " if skip else ("↓  " if depth else "   ↓  ")
                add(label, rail + link, name, note)
                if skip:
                    add("", rail + "└─→⊕  ", "add")
        if repeat > 1:
            rows.append((("", "End repeat", ""), ("", "End repeat", "")))
    return rows


def compilation(ui, config, recipe, source, backend, output):
    if not ui.active:
        return
    name = output.name.removesuffix("-engine.py") if output and output.name.endswith("-engine.py") else recipe.name
    ui.header("Compiler", name)
    ui.facts([("Backend", backend), ("Ops", len(config.layers)), ("Width", f"{config.width:,}"),
              ("Vocab", f"{config.vocab:,}")])
    ui.line()
    ui.diagram(graph_rows(config, source))
    ui.stage("Writing " + output.name if output else "Building graph")


def compiled(ui, recipe, output, backend):
    if ui.active:
        prefix = f"  Compiled {recipe.name} → "
        if ui.cells(prefix + output.name) > ui.width:
            print(ui.ink(prefix.rstrip()))
            prefix = "  "
        print(ui.ink(prefix) + ui.ink(output.name, "lime"), flush=True)
    else:
        arrow = "→" if "utf" in (getattr(ui.out, "encoding", "") or "").lower() else "->"
        print(f"Compiled {recipe.name} {arrow} {output.name} ({backend})", file=ui.out, flush=True)
