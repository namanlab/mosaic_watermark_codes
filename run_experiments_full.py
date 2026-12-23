"""MOSAIC experiments that need a GPU.

Each stage is one --experiment value and loads one large model at a time. Every
stage saves the generated token ids to results/mosaic/, checkpoints as it goes,
and resumes from its own output. analysis/decode.py decodes the saved ids on CPU.

  generate      watermarked and plain texts for every prompt and payload size
  quality       perplexity of the watermarked and plain texts (Llama-3.1-8B oracle)
  paraphrase    DIPPER paraphrases of the watermarked texts on the shared prompts 0-999
  sweep-delta   texts at bias delta = 2..9 on a 10% prompt subset, with their perplexity
  sweep-tokens  texts of 225 tokens on the same subset, stored cut to each length T
  all           every stage in this order

Stages after generate read its output. Usage:
  python run_experiments_full.py --experiment generate --model meta-llama/Llama-2-7b-hf

Settings from the environment: MAIN_MAX_PROMPTS (0 = all prompts, else the first
N), ORACLE_MODEL, PARAPHRASE_MODEL, PARAPHRASE_TOK, QUANTIZE_8BIT=1 (load the
oracle and DIPPER in 8 bits), TORCH_DTYPE (precision of the generation model:
fp16, bf16, or fp32), and MOSAIC_QUICK=1 for a three-prompt smoke test.
"""
import argparse
import gc
import json
import logging
import math
import os
import re
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from src.mosaic import MosaicWatermark  # noqa: E402

# ------------------------------------------------------------- settings -----
DATA_PATH = os.path.join(HERE, "data", "opengen_data.parquet")
RESULTS_DIR = os.path.join(HERE, "results", "mosaic")
SECRET_KEY = "mosaic_opengen"
WATERMARK_SIZES = [16, 20, 24, 32, 48]
DELTA, GAMMA = 6.0, 0.5
TEMPERATURE, TOP_P = 0.8, 0.95          # the sampling protocol of Qu et al.
WINDOW = 2
MAX_NEW_TOKENS = 200
PROMPT_MAX_TOKENS = 128
SEED = 42
N_COMMON = 1000                          # shared prompts 0-999 (baselines, paraphrase)
SUBSET_FRAC = 0.1                        # prompt subset of the sweeps
DELTA_SWEEP, DELTA_KS = list(range(2, 10)), [16, 32]
TOKEN_SWEEP, TOKEN_KS = [100, 125, 150, 175, 200, 225], WATERMARK_SIZES
MAIN_MAX_PROMPTS = int(os.environ.get("MAIN_MAX_PROMPTS", "0"))
ORACLE_MODEL = os.environ.get("ORACLE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
PARAPHRASE_MODEL = os.environ.get("PARAPHRASE_MODEL", "kalpeshk2011/dipper-paraphraser-xxl")
PARAPHRASE_TOK = os.environ.get("PARAPHRASE_TOK", "google/t5-v1_1-xxl")
DIPPER_LEX = DIPPER_ORDER = 20           # lexical and order diversity
QUANTIZE_8BIT = os.environ.get("QUANTIZE_8BIT", "0") == "1"
QUICK = os.environ.get("MOSAIC_QUICK") == "1"
CHECKPOINT_EVERY = 10
if QUICK:                                # tiny stand-ins for a laptop smoke test
    N_COMMON, SUBSET_FRAC = 3, 1.0
    DELTA_SWEEP, TOKEN_SWEEP = [2, 6], [100, 200]
    ORACLE_MODEL, PARAPHRASE_MODEL, PARAPHRASE_TOK = "gpt2", "t5-small", "t5-small"

log = logging.getLogger("mosaic")


# -------------------------------------------------------------- helpers -----
def setup_logging(experiment, model):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"run_{experiment}_{model.replace('/', '_')}_"
                                     f"{time.strftime('%Y%m%d_%H%M%S')}.log")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        h.setFormatter(fmt)
        log.addHandler(h)


def make_wm(model, k, load_model=True):
    return MosaicWatermark(model_name=model, secret_key=SECRET_KEY, k_bits=k, delta=DELTA,
                           gamma=GAMMA, temperature=TEMPERATURE, top_p=TOP_P, window=WINDOW,
                           load_model=load_model)


def message_for(i, k):
    """The payload of prompt i at k bits, shared by MOSAIC and every baseline."""
    return np.random.default_rng([SEED, k, i]).integers(0, 2, k).tolist()


def path_for(name, model=None):
    tag = f"_{model.replace('/', '_')}" if model else ""
    return os.path.join(RESULTS_DIR, f"{name}{tag}{'_quick' if QUICK else ''}.json")


def save(path, obj):
    """Write JSON through a temporary file, so an interrupt never corrupts it."""
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(path + ".tmp", path)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_kwargs():
    """Loading arguments of the oracle and DIPPER: 8 bits when asked, else fp16 on a GPU."""
    if QUANTIZE_8BIT and device() == "cuda":
        return {"load_in_8bit": True, "device_map": "auto"}, True
    return ({"torch_dtype": torch.float16} if device() in ("cuda", "mps") else {}), False


def progress(tag, done, total, t0):
    el = time.time() - t0
    log.info("  [%s] %d/%d  elapsed %.0f min, about %.0f min left", tag, done, total,
             el / 60, el / max(done, 1) * (total - done) / 60)


def load_pool():
    """OpenGen prompts (prefixes) and human continuations, in dataset order."""
    t = pq.read_table(DATA_PATH, columns=["prefix", "targets"])
    pool = []
    for p, g in zip(t.column("prefix").to_pylist(), t.column("targets").to_pylist()):
        if isinstance(p, str) and p.strip():
            try:
                refs = json.loads(g) if isinstance(g, str) else g
                ref = str(refs[0]) if refs else ""
            except Exception:
                ref = ""
            pool.append((p, ref))
    return pool


def prompts_refs(tok, indices):
    """Prompts cut to PROMPT_MAX_TOKENS tokens, and the human continuations."""
    pool = load_pool()
    prompts, refs = [], []
    for i in indices:
        ids = tok(pool[i][0], truncation=True, max_length=PROMPT_MAX_TOKENS)["input_ids"]
        prompts.append(tok.decode(ids, skip_special_tokens=True))
        refs.append(pool[i][1])
    return prompts, refs


def subset_indices(n, frac):
    m = min(n, max(1, int(math.ceil(frac * n))))
    return sorted(np.random.default_rng([SEED, 7]).choice(n, size=m, replace=False).tolist())


class OracleScorer:
    """Perplexity of a continuation under an independent model (Llama-3.1-8B)."""

    def __init__(self, name):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        log.info("loading the perplexity oracle %s", name)
        self.tok = AutoTokenizer.from_pretrained(name)
        kw, quant = load_kwargs()
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw)
        if not quant:
            self.model.to(device())
        self.model.eval()
        self.device = "cuda" if quant else device()

    @torch.no_grad()
    def perplexity(self, prompt, text):
        pids = self.tok(prompt)["input_ids"]
        gids = self.tok(text, add_special_tokens=False)["input_ids"]
        if not text.strip() or not gids:
            return float("nan")
        full = (pids + gids)[:getattr(self.model.config, "max_position_embeddings", 2048) or 2048]
        ids = torch.tensor([full], device=self.device)
        logp = torch.log_softmax(self.model(ids).logits[0, :-1].float(), dim=-1)
        tok_lp = logp[torch.arange(len(full) - 1), torch.tensor(full[1:], device=self.device)]
        gen_lp = tok_lp[min(len(pids), len(full) - 1) - 1:]
        return float(math.exp(-gen_lp.mean().item())) if gen_lp.numel() else float("nan")

    def free(self):
        del self.model
        cleanup()


class DipperParaphraser:
    """DIPPER (Krishna et al., 2023): paraphrases three sentences at a time,
    each window conditioned on the paraphrase so far."""

    def __init__(self, name, tok_name):
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        log.info("loading the paraphraser %s", name)
        self.tok = T5Tokenizer.from_pretrained(tok_name)
        kw, quant = load_kwargs()
        self.model = T5ForConditionalGeneration.from_pretrained(name, **kw)
        if not quant:
            self.model.to(device())
        self.model.eval()
        self.device = "cuda" if quant else device()

    @torch.inference_mode()
    def paraphrase(self, text, interval=3):
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s.strip()]
        prefix = out = ""
        for i in range(0, max(1, len(sentences)), interval):
            window = " ".join(sentences[i:i + interval]) or text
            inp = f"lexical = {100 - DIPPER_LEX}, order = {100 - DIPPER_ORDER}"
            inp += (f" {prefix}" if prefix else "") + f" <sent> {window} </sent>"
            enc = self.tok([inp], return_tensors="pt", truncation=True, max_length=512).to(self.device)
            gen = self.model.generate(**enc, do_sample=True, top_p=0.75, max_length=512)
            dec = self.tok.batch_decode(gen, skip_special_tokens=True)[0]
            prefix += " " + dec
            out += " " + dec
        return out.strip()

    def free(self):
        del self.model
        cleanup()


# --------------------------------------------------------------- stages -----
def run_generate(model):
    """Watermarked texts at every payload size and one plain text per prompt."""
    path = path_for("opengen_main", model)
    total = len(load_pool())
    n = 3 if QUICK else (MAIN_MAX_PROMPTS if 0 < MAIN_MAX_PROMPTS < total else total)
    prev = load(path)
    samples = prev["samples"] if prev else []
    count = {}
    for s in samples:
        count[s["prompt_index"]] = count.get(s["prompt_index"], 0) + 1
    done = {i for i, c in count.items() if c == len(WATERMARK_SIZES)}
    samples = [s for s in samples if s["prompt_index"] in done]
    wm = make_wm(model, WATERMARK_SIZES[0])
    prompts, refs = prompts_refs(wm.tokenizer, range(n))
    todo = [i for i in range(n) if i not in done]
    log.info("[generate] %d prompts, %d done, %d to do", n, len(done), len(todo))

    def write():
        agg = []
        for k in WATERMARK_SIZES:
            rows = [s for s in samples if s["k"] == k]
            if rows:
                agg.append({"k": k, "match_rate": 100 * float(np.mean([r["match"] for r in rows])),
                            "bit_accuracy": 100 * float(np.mean([r["bit_accuracy"] for r in rows])),
                            "median_p_value": float(np.median([r["p_value"] for r in rows])),
                            "n": len(rows)})
        save(path, {"config": {"model": model, "delta": DELTA, "gamma": GAMMA,
                               "temperature": TEMPERATURE, "top_p": TOP_P, "window": WINDOW,
                               "tokens": MAX_NEW_TOKENS, "watermark_sizes": WATERMARK_SIZES,
                               "torch_dtype": os.environ.get("TORCH_DTYPE", "fp16"),
                               "n_prompts": len({s["prompt_index"] for s in samples}),
                               "dataset": "OpenGen"},
                    "aggregate": agg, "samples": samples})

    t0 = time.time()
    for j, i in enumerate(todo, 1):
        plain = wm.generate(prompts[i], [0] * wm.k_bits, max_new_tokens=MAX_NEW_TOKENS,
                            watermark=False)
        for k in WATERMARK_SIZES:
            wm.reconfigure(k_bits=k)
            msg = message_for(i, k)
            gen = wm.generate(prompts[i], msg, max_new_tokens=MAX_NEW_TOKENS)
            det = wm.detect_ids(gen["generated_ids"], prompt_ids=gen["prompt_ids"])
            samples.append({
                "prompt_index": i, "prompt": prompts[i], "reference": refs[i], "k": k,
                "message": msg, "decoded": det["message"], "match": det["message"] == msg,
                "bit_accuracy": float(np.mean(np.array(det["message"]) == np.array(msg))),
                "p_value": det["p_value"], "agreement": det["match_fraction"],
                "score": det["score"], "num_tokens": det["num_tokens"],
                "generated_ids": gen["generated_ids"], "watermarked_text": gen["generated_text"],
                "plain_text": plain["generated_text"]})
        wm.reconfigure(k_bits=WATERMARK_SIZES[0])
        if j % CHECKPOINT_EVERY == 0 or j == len(todo):
            write()
            progress("generate", j, len(todo), t0)
    write()
    del wm
    cleanup()


def run_quality(model):
    """Oracle perplexity of every watermarked text and of each prompt's plain text."""
    path = path_for("opengen_main", model)
    data = load(path)
    samples = data["samples"]
    todo = [s for s in samples if "ppl_watermarked" not in s]
    plain = {s["prompt_index"]: s["ppl_plain"] for s in samples if "ppl_plain" in s}
    log.info("[quality] %d texts, %d to score", len(samples), len(todo))
    if todo:
        oracle = OracleScorer(ORACLE_MODEL)
        t0 = time.time()
        for j, s in enumerate(todo, 1):
            s["ppl_watermarked"] = oracle.perplexity(s["prompt"], s["watermarked_text"])
            if s["prompt_index"] not in plain:
                plain[s["prompt_index"]] = oracle.perplexity(s["prompt"], s["plain_text"])
            s["ppl_plain"] = plain[s["prompt_index"]]
            if j % (CHECKPOINT_EVERY * 10) == 0 or j == len(todo):
                save(path, data)
                progress("quality", j, len(todo), t0)
        oracle.free()
    for a in data["aggregate"]:
        rows = [s for s in samples if s["k"] == a["k"]]
        a["mean_ppl_watermarked"] = float(np.nanmean([r["ppl_watermarked"] for r in rows]))
        a["mean_ppl_plain"] = float(np.nanmean([r["ppl_plain"] for r in rows]))
    data["config"]["oracle"] = ORACLE_MODEL
    save(path, data)


def run_paraphrase(model):
    """DIPPER paraphrases of the watermarked texts on the shared prompts, every
    payload size, stored as token ids of the generation model's tokenizer."""
    path = path_for("opengen_paraphrase", model)
    prev = load(path)
    items = prev["items"] if prev else []
    done = {(it["prompt_index"], it["k"]) for it in items}
    todo = [s for s in load(path_for("opengen_main", model))["samples"]
            if s["prompt_index"] < N_COMMON and (s["prompt_index"], s["k"]) not in done]
    log.info("[paraphrase] %d paraphrases done, %d to do", len(done), len(todo))

    def write():
        save(path, {"config": {"model": model, "paraphraser": PARAPHRASE_MODEL,
                               "lexical": DIPPER_LEX, "order": DIPPER_ORDER,
                               "n_prompts": N_COMMON}, "items": items})

    if todo:
        tok = make_wm(model, WATERMARK_SIZES[0], load_model=False).tokenizer
        dipper = DipperParaphraser(PARAPHRASE_MODEL, PARAPHRASE_TOK)
        t0 = time.time()
        for j, s in enumerate(todo, 1):
            text = dipper.paraphrase(s["watermarked_text"])
            items.append({"prompt_index": s["prompt_index"], "k": s["k"], "text": text,
                          "para_ids": tok(text, add_special_tokens=False)["input_ids"]})
            if j % CHECKPOINT_EVERY == 0 or j == len(todo):
                write()
                progress("paraphrase", j, len(todo), t0)
        dipper.free()
    write()


def sweep_setup(model, todo):
    wm = make_wm(model, WATERMARK_SIZES[0], load_model=bool(todo))
    idx = subset_indices(3 if QUICK else len(load_pool()), SUBSET_FRAC)
    config = {"model": model, "n_prompts": len(idx), "subset_frac": SUBSET_FRAC,
              "tokens": MAX_NEW_TOKENS, "window": WINDOW}
    return wm, idx, prompts_refs(wm.tokenizer, idx)[0], config


def run_sweep_delta(model):
    """Texts at each bias delta on the prompt subset, then their perplexity."""
    path = path_for("sweep_data_delta")
    prev = load(path)
    entries = {float(e["delta"]): e for e in (prev["data"]["delta"] if prev else [])}
    todo = [d for d in DELTA_SWEEP if float(d) not in entries]
    wm, idx, prompts, config = sweep_setup(model, todo)

    def write():
        save(path, {"config": config, "data": {"delta": [entries[d] for d in sorted(entries)]}})

    log.info("[sweep-delta] %d prompts, %d deltas to do", len(idx), len(todo))
    t0 = time.time()
    for j, d in enumerate(todo, 1):
        results = {}
        for k in DELTA_KS:
            wm.reconfigure(k_bits=k, delta=float(d))
            rows = []
            for i, p in zip(idx, prompts):
                gen = wm.generate(p, message_for(i, k), max_new_tokens=MAX_NEW_TOKENS)
                rows.append({"idx": int(i), "prompt": p, "true_message": message_for(i, k),
                             "generated_ids": gen["generated_ids"],
                             "watermarked_text": gen["generated_text"]})
            results[str(k)] = {"results": rows}
        entries[float(d)] = {"delta": float(d), "results": results}
        write()
        progress("sweep-delta", j, len(todo), t0)
    del wm
    cleanup()
    rows = [r for e in entries.values() for v in e["results"].values() for r in v["results"]
            if "perplexity" not in r]
    if rows:
        oracle = OracleScorer(ORACLE_MODEL)
        t0 = time.time()
        for j, r in enumerate(rows, 1):
            r["perplexity"] = oracle.perplexity(r["prompt"], r["watermarked_text"])
            if j % (CHECKPOINT_EVERY * 10) == 0 or j == len(rows):
                write()
                progress("sweep-delta perplexity", j, len(rows), t0)
        oracle.free()
    write()


def run_sweep_tokens(model):
    """Texts of max(TOKEN_SWEEP) tokens on the prompt subset, stored cut to each T."""
    path = path_for("sweep_data_tokens")
    prev = load(path)
    hmap = prev["data"]["heatmap"] if prev else {}
    todo = [k for k in TOKEN_KS if str(k) not in hmap]
    wm, idx, prompts, config = sweep_setup(model, todo)
    log.info("[sweep-tokens] %d prompts, %d payload sizes to do", len(idx), len(todo))
    t0 = time.time()
    for j, k in enumerate(todo, 1):
        wm.reconfigure(k_bits=k)
        kres = {}
        for i, p in zip(idx, prompts):
            msg = message_for(i, k)
            ids = wm.generate(p, msg, max_new_tokens=max(TOKEN_SWEEP))["generated_ids"]
            kres[str(i)] = {"results": [{"T": T, "prompt": p, "true_message": msg,
                                         "generated_ids": ids[:T]} for T in TOKEN_SWEEP]}
        hmap[str(k)] = kres
        save(path, {"config": config, "data": {"heatmap": hmap}})
        progress("sweep-tokens", j, len(todo), t0)
    del wm
    cleanup()


STAGES = {"generate": run_generate, "quality": run_quality, "paraphrase": run_paraphrase,
          "sweep-delta": run_sweep_delta, "sweep-tokens": run_sweep_tokens}


def main():
    ap = argparse.ArgumentParser(description="MOSAIC experiments that need a GPU")
    ap.add_argument("--experiment", required=True, choices=list(STAGES) + ["all"])
    ap.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    args = ap.parse_args()
    setup_logging(args.experiment, args.model)
    for name in (list(STAGES) if args.experiment == "all" else [args.experiment]):
        log.info("=== %s, %s", name, args.model)
        STAGES[name](args.model)
        cleanup()


if __name__ == "__main__":
    main()
