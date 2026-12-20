"""Run local instruction checkpoints through fresh Radium exports.

From the repository root, run .venv/bin/python tests/check_models.py
Add --reference to check every generated token with Transformers installed.
Add --backend atomic to exercise Metal from a Mac Terminal with MPS available.
Add --extended for eight more questions, or --native-weights for low-memory CPU tests.
"""
import argparse
import gc
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import torch
from model_cache import find_cached_model
from radium import engine_path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "llama3.2-1b")
CASES = (
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is 2 + 3?", "5"),
    ("What is 7 times 8?", "56"),
    ("What is the opposite of hot?", "cold"),
    ("Which planet is largest in our solar system?", "Jupiter"),
    ("Which day comes after Wednesday?", "Thursday"),
    ("What is the first letter of the word banana?", "b"),
)
REASONING = (
    ("Pencils come in packs of 6. What is the minimum number of packs needed for 31 pencils?", "6"),
    ("A train leaves at 09:45 and travels for 2 hours and 35 minutes. When does it arrive? Use HH:MM.", "12:20"),
    ("Mira is taller than Ben. Ada is shorter than Ben. Who is tallest?", "Mira"),
    ("All glims are green. No green things are round. Can a glim be round? Answer yes or no.", "No"),
    ("What does this Python expression evaluate to? sum(i*i for i in range(5) if i % 2)", "10"),
    ("What is 15% of 240?", "36"),
    ("A rectangle has perimeter 30 and width 6. What is its area?", "54"),
    ("Which is larger as a decimal number, 9.11 or 9.9?", "9.9"),
)
LIMIT = 16


def encode_question(tokenizer, question):
    content = question + " Reply with just the answer."
    if tokenizer.token_to_id("<|start_header_id|>") is not None:
        text = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                + content + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    elif tokenizer.token_to_id("<|im_start|>") is not None:
        text = "<|im_start|>user\n" + content + "<|im_end|>\n<|im_start|>assistant\n"
    else:
        raise ValueError("Expected a Llama 3 or ChatML tokenizer")
    return tokenizer.encode(text, add_special_tokens=False).ids


def run_engine(name, folder, config, backend, cases, native):
    eos = config.get("text_config", config).get("eos_token_id")
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, ROOT / "radium.py", name, "--backend", backend],
                       cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        engine = runpy.run_path(str(Path(tmp) / engine_path(name).name))
        checkpoint = (Path(tmp) / engine["DEFAULT_CHECKPOINT"]).resolve()
        if checkpoint != folder.resolve():
            raise ValueError(f"Unexpected checkpoint {checkpoint}")
        tokenizer = engine["load_tokenizer"](checkpoint, None, engine["VOCAB_SIZE"])
        with torch.device("meta" if native else "cpu"):
            model = engine["Model"]().eval()
        mapping = engine["DEFAULT_WEIGHT_MAP"]
        engine["load_checkpoint"](model, checkpoint, mapping if isinstance(mapping, dict) else Path(tmp) / mapping)
        if backend == "atomic":
            engine["require_atomic"]()
            model.to("mps")
        param = next(model.parameters())
        print(f"  {backend} on {param.device} · {param.dtype}", flush=True)
        rows = []
        for question, expected in cases:
            prompt = encode_question(tokenizer, question)
            output = []
            for _ in range(LIMIT):
                token, = engine["generate"](model, prompt + output, 1)
                output.append(token)
                if token in stop_ids:
                    break
            answer = tokenizer.decode(output).strip()
            print(f"  {question}  {answer!r}", flush=True)
            rows.append(dict(question=question, expected=expected, answer=answer,
                             exact=answer.strip(" .!").casefold() == expected.casefold(),
                             ended=output[-1] in stop_ids,
                             prompt_ids=prompt, token_ids=output))
        return rows


@torch.inference_mode()
def compare_reference(folder, config, rows, native):
    """Score all Radium prefixes in one causal forward pass per question."""
    from checkpoint import read_checkpoint_tensors
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    text = config.get("text_config", config)
    if text["model_type"] == "qwen3_5_text":
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        cfg, cls = Qwen3_5TextConfig, Qwen3_5ForCausalLM
    else:
        cfg, cls = {"llama": (LlamaConfig, LlamaForCausalLM),
                    "qwen2": (Qwen2Config, Qwen2ForCausalLM)}[text["model_type"]]
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    with torch.device("meta"):
        model = cls(cfg(**dict(text, tie_word_embeddings=tied)))
    model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config, device="cpu")
    required = set(model.state_dict())
    if tied:
        required.discard("lm_head.weight")
    prefix = "model.language_model." if "text_config" in config else "model."
    names = {k: k.replace("model.", prefix, 1) for k in required}
    tensors = read_checkpoint_tensors(folder, set(names.values()), exact=False)
    state = {k: tensors[src] for k, src in names.items()}
    del tensors
    if not native:
        state = {k: v.float() for k, v in state.items()}
    if tied:
        state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])
    model.load_state_dict(state, assign=True)
    model.eval()
    for row in rows:
        prompt, output = row["prompt_ids"], row["token_ids"]
        ids = torch.tensor([prompt + output[:-1]])
        logits = model(ids, use_cache=False).logits[0, len(prompt) - 1:]
        row["reference_ids"] = logits.argmax(-1).tolist()
        row["matches_reference"] = row["reference_ids"] == output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=MODELS)
    parser.add_argument("--backend", choices=("torch", "atomic"), default="torch")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--native-weights", action="store_true", help="Use the checkpoint dtype on CPU")
    parser.add_argument("--extended", action="store_true", help="Include reasoning questions")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.native_weights and args.backend != "torch":
        parser.error("--native-weights requires the Torch CPU backend")
    cases = CASES + REASONING if args.extended else CASES
    if args.backend == "atomic" and not torch.backends.mps.is_available():
        parser.error("Atomic needs an Apple GPU visible to PyTorch MPS.")
    if args.output is None:
        mode = "reference" if args.reference else "answers"
        if args.native_weights:
            mode += "-native"
        if args.extended:
            mode += "-extended"
        args.output = ROOT / "build" / "prompt-check" / f"{args.backend}-{mode}"
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    failed = False
    for name in args.models:
        folder = find_cached_model(name)
        if folder is None:
            if not name or Path(name).name != name or name == ".." or not (ROOT / "models" / name / "config.json").is_file():
                parser.error(f"Expected a cached model name, got {name!r}")
            folder = ROOT / "models" / name
        print(name, flush=True)
        config = json.loads((folder / "config.json").read_text())
        rows = run_engine(name, folder, config, args.backend, cases, args.native_weights)
        gc.collect()
        if args.reference:
            compare_reference(folder, config, rows, args.native_weights)
            gc.collect()
        for row in rows:
            if not row["answer"] or not row.get("matches_reference", True):
                failed = True
        (args.output / f"{name.replace('/', '--')}.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(f"  Short answers matched {sum(r['exact'] for r in rows)}/{len(rows)}")
        if args.reference:
            print(f"  Reference sequences matched {sum(r['matches_reference'] for r in rows)}/{len(rows)}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
