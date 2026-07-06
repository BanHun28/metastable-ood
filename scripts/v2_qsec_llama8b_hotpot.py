"""Appendix R Stage 3 — Llama-3.1-8B hotpot features (entropy + flatness, one forward).

Shares run()/flatness_layer()/user_span() with v2_qsec_llama8b_trivia.py (import = diff 0).
Section = FULL user turn (ctx + question), per the paper Q definition — same as the Qwen3
hotpot pipeline. Prompt identical to scripts/v2_regate_hotpot_llama8b.py (A.3 verbatim,
one-sentence-per-line full context). Label column = "em" (pre-check (a)).

  uv run python scripts/v2_qsec_llama8b_hotpot.py --check
  uv run python scripts/v2_qsec_llama8b_hotpot.py
"""
import sys, argparse, inspect
from pathlib import Path
import numpy as np
from datasets import load_dataset

sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/scripts")))
from v2_qsec_llama8b_trivia import run, RES, SEED, N
# F1: single source of truth — Stage 2 label script (main() is __name__-guarded; no model load)
import v2_regate_hotpot_llama8b as _stage2
from v2_regate_hotpot_llama8b import SYSTEM, build_ctx

JSONL = RES / "v2_regate_hotpot_llama8b_n600.jsonl"
OUT = RES / "v2_qsec_llama8b_hotpot.npz"
SUMM = RES / "v2_qsec_llama8b_hotpot_summary.json"


def build_user(x):
    return "Context: " + build_ctx(x) + "\n\n" + "Question: " + x["question"] + "\n"


# F1 module-load assert: Stage 2 has no build_user function (inline expression in its main),
# so verify our composition matches the Stage 2 SOURCE line verbatim.
_st2_src = inspect.getsource(_stage2.main)
_expected = 'user = "Context: " + build_ctx(x) + "\\n\\n" + "Question: " + x["question"] + "\\n"'
assert _expected in _st2_src, "Stage 2 user-string construction changed -- build_user no longer verified"


def build_prompt(tok, x):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_user(x)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    def loader():
        full = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        idx = np.random.default_rng(SEED).choice(len(full), size=N, replace=False)
        return full.select(idx)

    # Llama 3.1 chat template applies `| trim` to message content -> the trailing "\n" of
    # build_user() is absent in the RENDERED prompt (verified). Span must match what the
    # model actually saw: search the trimmed content (prompt string itself unchanged).
    run(loader, build_prompt, lambda x: build_user(x).strip(), JSONL, OUT, SUMM,
        check_only=args.check, check_prompt_tokens=True)  # F2


if __name__ == "__main__":
    main()
