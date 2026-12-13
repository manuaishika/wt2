"""Run one open model on MGSM and write one CSV row per sampled answer.

Usage: python gen_mgsm.py --model Qwen/Qwen2.5-1.5B-Instruct --k 2 --out a.csv
Resumable: questions already in --out are skipped, so a crashed run can be restarted.
"""
import argparse, csv, json, os, re, time
import pandas as pd

LANGS = ["bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"]
SYSTEM = ("Solve the math word problem. Think step by step. "
          "On the last line write the final answer as a single number in the form "
          "'Answer: <number>'.")
# Systematic-uncertainty variant: same task, different wording, instruction moved into the user turn.
VARIANT_PREFIX = ("Work out the answer to this problem. Show your reasoning briefly, then finish with a line "
                  "'Answer: <number>'.\n\n")
ANS_RE = re.compile(r"answer[^0-9\-\n]{0,20}?(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def to_float(tok):
    try:
        return float(tok.replace(",", ""))   # float() also reads Bengali/Thai/etc. digits
    except (ValueError, AttributeError):
        return None


def parse_answer(text):
    """Last 'Answer: N' if present, else the last number in the output."""
    hits = ANS_RE.findall(text)
    if hits:
        return to_float(hits[-1])
    nums = NUM_RE.findall(text)
    return to_float(nums[-1]) if nums else None


def load_mgsm(data_dir, langs, n_questions=None):
    rows = []
    for lang in langs:
        df = pd.read_csv(os.path.join(data_dir, f"mgsm_{lang}.tsv"), sep="\t", header=None,
                         names=["question", "answer"], quoting=3, dtype=str)
        assert len(df) == 250, f"{lang}: expected 250 rows, got {len(df)}"
        df["question_id"] = range(250)          # line i is the same problem in every language
        df["lang"] = lang
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out["gold"] = out["answer"].map(to_float)
    assert out["gold"].notna().all()
    if n_questions:
        out = out[out["question_id"] < n_questions]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", default="mgsm")
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--n_questions", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", choices=["default", "variant"], default="default")
    ap.add_argument("--temperature", type=float, default=None, help="override the model's default")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    set_seed(args.seed)

    data = load_mgsm(args.data_dir, args.langs.split(","), args.n_questions)
    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = set(zip(prev.question_id, prev.lang))
    todo = data[[(q, l) not in done for q, l in zip(data.question_id, data.lang)]]
    print(f"[{args.model}] {len(todo)} questions to run ({len(done)} already done), K={args.k}", flush=True)
    if todo.empty:
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cuda:0", attn_implementation="sdpa")
    model.eval()
    gcfg = model.generation_config
    # Model's own default sampling settings: the paper warns against lowering temperature.
    temperature = args.temperature or (gcfg.temperature if gcfg.temperature else 1.0)
    top_p = gcfg.top_p if gcfg.top_p else 1.0
    print(f"[{args.model}] sampling with temperature={temperature}, top_p={top_p}", flush=True)

    def msgs(q):
        if args.prompt == "variant":
            return [{"role": "user", "content": VARIANT_PREFIX + q}]
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    prompts = [tok.apply_chat_template(msgs(q), tokenize=False, add_generation_prompt=True)
               for q in todo.question]
    todo = todo.assign(prompt=prompts, plen=[len(tok(p).input_ids) for p in prompts])
    todo = todo.sort_values("plen").reset_index(drop=True)   # similar lengths batch faster

    new_file = not os.path.exists(args.out)
    fcsv = open(args.out, "a", newline="")
    fraw = open(args.out.replace(".csv", "_raw.jsonl"), "a")
    w = csv.writer(fcsv)
    if new_file:
        w.writerow(["model", "question_id", "lang", "k", "gold", "pred", "correct", "n_tokens", "truncated"])

    t0, total = time.time(), len(todo)
    for start in range(0, total, args.batch_size):
        b = todo.iloc[start:start + args.batch_size]
        enc = tok(list(b.prompt), return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                                 max_new_tokens=args.max_new_tokens,
                                 num_return_sequences=args.k, pad_token_id=tok.pad_token_id)
        gen = out[:, enc.input_ids.shape[1]:]
        for j, row in enumerate(b.itertuples()):
            for k in range(args.k):
                ids = gen[j * args.k + k]
                ids = ids[ids != tok.pad_token_id]
                text = tok.decode(ids, skip_special_tokens=True)
                pred = parse_answer(text)
                correct = int(pred is not None and abs(pred - row.gold) < 1e-6)
                trunc = int(len(ids) >= args.max_new_tokens)
                w.writerow([args.model, row.question_id, row.lang, k, row.gold, pred, correct, len(ids), trunc])
                fraw.write(json.dumps({"question_id": row.question_id, "lang": row.lang, "k": k,
                                       "gold": row.gold, "pred": pred, "text": text},
                                      ensure_ascii=False) + "\n")
        fcsv.flush(); fraw.flush()
        doneq = min(start + args.batch_size, total)
        el = time.time() - t0
        print(f"[{args.model}] {doneq}/{total} questions | {el/60:.1f} min elapsed | "
              f"~{el/doneq*(total-doneq)/60:.1f} min left", flush=True)
    fcsv.close(); fraw.close()
    print(f"[{args.model}] finished", flush=True)


if __name__ == "__main__":
    main()
