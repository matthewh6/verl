"""Math environment for the rollout-replay replication: GSM8K + MATH.

  python math_env.py --out ~/datasets/replay_math        builds train.parquet / val.parquet
  reward: compute_score(data_source, solution_str, ground_truth, extra_info)  (verl custom_reward_function)

train: GSM8K train (7,473) + MATH train (7,500, all levels), shuffled.
val:   GSM8K test first 500 + MATH-500 (from the MATH test split, so disjoint from MATH train).
The answer is the last \\boxed{...} in the response; MATH answers are compared with verl's is_equiv
(Hendrycks normalisation), GSM8K answers numerically.
"""
import argparse, os, re

PROMPT = "{q}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def _boxed(s):
    from verl.utils.reward_score.math_reward import last_boxed_only_string, remove_boxed
    b = last_boxed_only_string(s or "")
    if b is None:
        return None
    try:
        return remove_boxed(b)
    except Exception:
        return None


def _num(s):
    s = s.replace("\\$", "").replace("\\!", "")
    s = re.sub(r"\\text\{[^}]*\}|\\[,!;: ]|\\%|%|\$|,|\\dollar", "", s).strip().rstrip(".")
    s = re.sub(r"^\\?\(|\\?\)$", "", s)
    try:
        return float(s)
    except ValueError:
        m = re.fullmatch(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", s)
        if m:
            return int(m.group(1)) / int(m.group(2))
        m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[A-Za-z][A-Za-z ]*", s)   # "18 dollars"
        return float(m.group(1)) if m else None


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    from verl.utils.reward_score.math_reward import is_equiv
    a = _boxed(solution_str)
    ok = 0.0
    if a is not None:
        if data_source == "gsm8k":
            x, y = _num(a), _num(ground_truth)
            ok = float(x is not None and y is not None and abs(x - y) < 1e-6 * max(1.0, abs(y)))
        else:
            try:
                ok = float(is_equiv(a, ground_truth))
            except Exception:
                ok = 0.0
    return {"score": ok, "acc": ok, "no_answer": float(a is None)}


def main():
    import pandas as pd
    from datasets import load_dataset
    p = argparse.ArgumentParser(); p.add_argument("--out", default=os.path.expanduser("~/datasets/replay_math")); p.add_argument("--gsm-val", type=int, default=500)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)

    def row(src, q, ans, split, level, idx):
        return dict(data_source=src, prompt=[{"role": "user", "content": PROMPT.format(q=q)}], ability="math",
                    reward_model=dict(style="rule", ground_truth=str(ans)), extra_info=dict(split=split, gen=src, level=int(level), idx=int(idx)))

    gtr, gte = load_dataset("openai/gsm8k", "main", split="train"), load_dataset("openai/gsm8k", "main", split="test")
    mtr = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    gans = lambda s: s.split("####")[-1].strip().replace(",", "")
    lvl = lambda s: int(re.sub(r"\D", "", str(s)) or 0)
    tr = [row("gsm8k", x["question"], gans(x["answer"]), "train", 0, i) for i, x in enumerate(gtr)]
    tr += [row("math", x["problem"], _boxed(x["solution"]), "train", lvl(x["level"]), i) for i, x in enumerate(mtr) if _boxed(x["solution"]) is not None]
    va = [row("gsm8k", x["question"], gans(x["answer"]), "val", 0, i) for i, x in enumerate(gte) if i < a.gsm_val]
    va += [row("math", x["problem"], x["answer"], "val", lvl(x["level"]), i) for i, x in enumerate(m500)]
    pd.DataFrame(tr).sample(frac=1.0, random_state=0).reset_index(drop=True).to_parquet(f"{a.out}/train.parquet")
    pd.DataFrame(va).to_parquet(f"{a.out}/val.parquet")
    print(len(tr), len(va), a.out)


if __name__ == "__main__":
    main()
