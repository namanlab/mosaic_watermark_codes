#!/usr/bin/env python3
"""Decode the stored texts of every experiment on CPU.

The GPU runners save the token ids of every generated text. This script decodes
them with each method's own detector and writes one CSV per study, one row per
text, to results/derived/. make_paper_assets.R computes every statistic from
these CSVs. No language model is loaded: only tokenizers and keys.

    python analysis/decode.py <step> [model id]      (default Llama-2-7B)

  step        reads                                   writes
  mosaic      MOSAIC's main texts                     mosaic_<tag>.csv
  baselines   the baselines' texts                    baselines_<tag>.csv
  null        unwatermarked and human text            null_<tag>.csv
  robustness  all texts on prompts 0-999, edited      robustness_<tag>.csv
  paraphrase  DIPPER paraphrases of MOSAIC's texts    paraphrase_<tag>.csv
  sweeps      the delta and length sweeps (Llama-2)   sweep_delta.csv, sweep_tokens.csv

Each step appends rows to <output>.tmp as it goes. A rerun keeps the rows
already written and adds only the missing ones, so an interrupted step resumes
and a step with new settings (say, another payload size) fills in the gap.
Memory stays below about 0.5 GB: result files are read one sample at a time.
"""
import csv
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
MOS, BASE, OUT = (os.path.join(RES, d) for d in ("mosaic", "baselines", "derived"))
DATA = os.path.join(ROOT, "data", "opengen_data.parquet")

MODELS = {"meta-llama/Llama-2-7b-hf": "llama", "mistralai/Mistral-7B-v0.1": "mistral",
          "Qwen/Qwen2.5-7B": "qwen"}
KEY = "mosaic_opengen"            # secret key of both runners
GAMMA = 0.5
PROMPT_MAX_TOKENS = 128
KS = (16, 20, 24, 32, 48)
N_COMMON = 1000                   # the shared prompts 0-999
BASELINES = ("qu", "janas", "mpac", "cyclic", "wang", "cohen_adapted", "cohen")
WINDOW = 2

# Token-level edits. MOSAIC is edited at every payload size and each baseline at
# 16, 32, and 48 bits (Fernandez et al. and Wang et al. reach 16 and 20 bits only).
EDIT_PAYLOADS = {"mosaic": KS}
EDIT_PAYLOADS_BASELINE = (16, 32, 48)
ATTACKS = ([("clean", 0.0)]
           + [(a, e) for a in ("substitution", "insertion", "deletion")
              for e in (0.05, 0.10, 0.20, 0.30)]
           + [("reordering", float(b)) for b in (2, 5, 10)])
ACODE = {"clean": 0, "substitution": 1, "insertion": 2, "deletion": 3, "reordering": 4}
SEED = 42


# ------------------------------------------------------------- reading files --
def iter_samples(path, fields=None, chunk=1 << 20):
    """Yield the objects of the top-level "samples" array of a result JSON one at
    a time, keeping only `fields` when given. Memory stays near one chunk."""
    dec = json.JSONDecoder()
    with open(path) as f:
        buf = ""
        while '"samples"' not in buf:
            more = f.read(chunk)
            if not more:
                return
            buf += more
        pos = buf.index('"samples"')
        while "[" not in buf[pos:]:
            buf += f.read(chunk)
        pos = buf.index("[", pos) + 1
        eof = False
        while True:
            while True:                      # skip whitespace and commas
                while pos < len(buf) and buf[pos] in " \t\n\r,":
                    pos += 1
                if pos < len(buf) or eof:
                    break
                more = f.read(chunk)
                eof = not more
                buf, pos = buf[pos:] + more, 0
            if pos >= len(buf) or buf[pos] == "]":
                return
            try:
                obj, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                more = f.read(chunk)
                eof = not more
                buf, pos = buf[pos:] + more, 0
                continue
            pos = end
            if pos > chunk:
                buf, pos = buf[pos:], 0
            yield {k: obj[k] for k in fields} if fields else obj


def main_file(model):
    return os.path.join(MOS, f"opengen_main_{model.replace('/', '_')}.json")


def baseline_files(model):
    tag = model.replace("/", "_")
    paths = {m: os.path.join(BASE, f"opengen_baseline_{m}_{tag}.json") for m in BASELINES}
    return {m: p for m, p in paths.items() if os.path.exists(p)}


def prompt_ids(tok, n):
    """Token ids of the first n prompts exactly as the runners build them: the
    OpenGen prefix cut to 128 tokens, decoded, and tokenized again."""
    import pyarrow.parquet as pq
    prefixes = [p for p in pq.read_table(DATA, columns=["prefix"]).column("prefix").to_pylist()
                if isinstance(p, str) and p.strip()]
    out = []
    for p in prefixes[:n]:
        ids = tok(p, truncation=True, max_length=PROMPT_MAX_TOKENS)["input_ids"]
        out.append(tok(tok.decode(ids, skip_special_tokens=True))["input_ids"])
    return out


# ------------------------------------------------------------------ detectors --
def mosaic_detector(model, k):
    from src.mosaic import MosaicWatermark
    return MosaicWatermark(model, secret_key=KEY, k_bits=k, window=WINDOW, load_model=False)


def baseline_detector(method, k, model, tok):
    from src_baselines.cohen import CohenWatermark
    from src_baselines.cohen_adapted import CohenAdaptedWatermark
    from src_baselines.cyclic_shift import CyclicShiftWatermark
    from src_baselines.janas_lagrange import JanasWatermark
    from src_baselines.mpac import MPACWatermark
    from src_baselines.qu_segment import QuSegmentWatermark, newline_id_of
    from src_baselines.wang_hash import WangHashWatermark
    vocab = len(tok)
    if method == "qu":
        d = QuSegmentWatermark(KEY, k, vocab, GAMMA, model_name=model,
                               newline_id=newline_id_of(tok))
    elif method == "mpac":
        d = MPACWatermark(KEY, k, vocab)
    else:
        cls = {"janas": JanasWatermark, "cyclic": CyclicShiftWatermark,
               "wang": WangHashWatermark, "cohen": CohenWatermark,
               "cohen_adapted": CohenAdaptedWatermark}[method]
        d = cls(KEY, k, vocab, GAMMA)
    d.reconfigure(k)
    return d


def repeated_share(pids, ids):
    """Share of positions whose sorted window of the previous two tokens already
    occurred earlier in the text."""
    ctx, seen = list(pids), set()
    for t in ids:
        seen.add(tuple(sorted(ctx[-WINDOW:])))
        ctx.append(int(t))
    return 1 - len(seen) / len(ids)


# --------------------------------------------------------------- output rows --
class Rows:
    """The rows of one output CSV, written as they are computed. A rerun keeps
    the complete groups already written (a group is the rows sharing the first
    key_len columns; group_size rows each) and adds the rest."""

    def __init__(self, name, header, key_len, group_size=1):
        self.path = os.path.join(OUT, name)
        self.tmp = self.path + ".tmp"
        os.makedirs(OUT, exist_ok=True)
        if os.path.exists(self.path):
            os.replace(self.path, self.tmp)
        rows = []
        if os.path.exists(self.tmp):
            with open(self.tmp, newline="") as f:
                rows = [r for r in list(csv.reader(f))[1:] if len(r) == len(header)]
        count = {}
        for r in rows:
            count[tuple(r[:key_len])] = count.get(tuple(r[:key_len]), 0) + 1
        self.done = {g for g, c in count.items() if c == group_size}
        self.key_len = key_len
        self.f = open(self.tmp, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(header)
        self.w.writerows(r for r in rows if tuple(r[:key_len]) in self.done)
        self.f.flush()
        self.n, self.t0 = 0, time.time()
        print(f"{name}: {len(self.done)} groups already done", flush=True)

    def has(self, *key):
        return tuple(str(x) for x in key) in self.done

    def add(self, rows):
        self.w.writerows(rows)
        self.f.flush()
        self.n += 1
        if self.n % 500 == 0:
            print(f"  {os.path.basename(self.path)}: {self.n} new, "
                  f"{time.time() - self.t0:.0f}s", flush=True)

    def close(self):
        self.f.close()
        os.replace(self.tmp, self.path)
        print(f"wrote {self.path} ({self.n} new, {time.time() - self.t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------- steps --
def step_mosaic(model, tag):
    """MOSAIC's main texts: the deployed decoder (one position per distinct
    (window, token) pair), a decoder that counts every position, the flip rate
    against the true payload, and repetition."""
    out = Rows(f"mosaic_{tag}.csv",
               ["prompt_index", "k", "match", "bit_accuracy", "p_value", "match_all",
                "p_value_all", "num_distinct", "num_tokens", "flip_rate", "repeated",
                "max_repeat", "min_cover"], 2)
    dets = {}
    pids = None
    for s in iter_samples(main_file(model), ("prompt_index", "k", "prompt", "message",
                                             "generated_ids")):
        i, k = s["prompt_index"], s["k"]
        if out.has(i, k):
            continue
        if k not in dets:
            dets[k] = mosaic_detector(model, k)
        wm = dets[k]
        if pids is None:
            pids = prompt_ids(wm.tokenizer, 1 << 30)
        assert wm.tokenizer(s["prompt"])["input_ids"] == pids[i], f"prompt {i} differs"
        ids, msg = [int(t) for t in s["generated_ids"]], np.array(s["message"])
        wm.prf.clear_cache()
        d = wm.detect_ids(ids, prompt_ids=pids[i])
        a = wm.detect_ids(ids, prompt_ids=pids[i], distinct=False)
        ctx, mult, seen = list(pids[i]), {}, set()
        cover, agree = np.zeros(k, dtype=int), 0
        for t in ids:
            w = tuple(sorted(ctx[-WINDOW:]))
            mult[w] = mult.get(w, 0) + 1
            sub = wm.prf.check_subset(ctx)
            if w not in seen:
                seen.add(w)
                cover[sub] += 1
            want = int(np.bitwise_xor.reduce(msg[sub])) ^ wm.prf.chip(ctx)
            green = bool(wm.prf.green_mask(ctx)[t]) if t < wm.vocab_size else False
            agree += int(green == bool(want))
            ctx.append(t)
        wm.prf.clear_cache()
        out.add([[i, k, int(d["message"] == s["message"]),
                  float(np.mean(np.array(d["message"]) == msg)), d["p_value"],
                  int(a["message"] == s["message"]), a["p_value"], d["num_tokens"],
                  len(ids), 1 - agree / len(ids), 1 - len(mult) / len(ids),
                  max(mult.values()), int(cover.min())]])
    out.close()


def step_baselines(model, tag):
    """Each baseline's stored outcome on its own texts (its detector counts
    integer votes, so decoding again gives the same result) and repetition."""
    from transformers import AutoTokenizer
    out = Rows(f"baselines_{tag}.csv",
               ["method", "prompt_index", "k", "match", "bit_accuracy", "repeated"], 3)
    pids = prompt_ids(AutoTokenizer.from_pretrained(model), N_COMMON)
    for m, path in baseline_files(model).items():
        for s in iter_samples(path, ("prompt_index", "k", "match", "bit_accuracy",
                                     "generated_ids")):
            i, k = s["prompt_index"], s["k"]
            if i >= N_COMMON or out.has(m, i, k):
                continue
            out.add([[m, i, k, int(s["match"]), s["bit_accuracy"],
                      repeated_share(pids[i], s["generated_ids"])]])
    out.close()


def step_null(model, tag):
    """MOSAIC's detector on text without a watermark: the unwatermarked
    generation and the human continuation of each shared prompt, every payload."""
    out = Rows(f"null_{tag}.csv", ["source", "prompt_index", "k", "p_value", "num_distinct",
                                   "p_value_all", "num_tokens"], 3)
    wm = mosaic_detector(model, KS[0])
    pids = prompt_ids(wm.tokenizer, N_COMMON)
    for s in iter_samples(main_file(model), ("prompt_index", "k", "plain_text", "reference")):
        i = s["prompt_index"]
        if i >= N_COMMON or s["k"] != KS[0]:       # the same two texts at every payload
            continue
        for src in ("plain_text", "reference"):
            ids = wm.tokenizer(s[src] or "", add_special_tokens=False)["input_ids"]
            for k in KS:
                if not ids or out.has(src, i, k):
                    continue
                wm.reconfigure(k_bits=k)
                d = wm.detect_ids(ids, prompt_ids=pids[i])
                a = wm.detect_ids(ids, prompt_ids=pids[i], distinct=False)
                wm.prf.clear_cache()
                out.add([[src, i, k, d["p_value"], d["num_tokens"], a["p_value"], len(ids)]])
    out.close()


def attack(ids, name, strength, rng, vocab):
    ids = list(ids)
    n = int(round(strength * len(ids)))
    if name == "substitution":
        for p in rng.choice(len(ids), size=n, replace=False):
            ids[p] = int(rng.integers(0, vocab))
    elif name == "insertion":
        for _ in range(n):
            ids.insert(int(rng.integers(0, len(ids) + 1)), int(rng.integers(0, vocab)))
    elif name == "deletion":
        drop = set(rng.choice(len(ids), size=n, replace=False).tolist())
        ids = [t for j, t in enumerate(ids) if j not in drop]
    elif name == "reordering":
        b = int(strength)
        if len(ids) >= b:
            cuts = [0] + sorted(rng.choice(range(1, len(ids)), size=b - 1,
                                           replace=False).tolist()) + [len(ids)]
            blocks = [ids[cuts[j]:cuts[j + 1]] for j in range(b)]
            ids = [t for o in rng.permutation(b) for t in blocks[o]]
    return ids


def step_robustness(model, tag):
    """Every method under the same token-level edits on the shared prompts. The
    randomness is seeded per (prompt, payload, attack, strength), so all methods
    face the same edit pattern on a given prompt."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    vocab = len(tok)
    pids = prompt_ids(tok, N_COMMON)
    out = Rows(f"robustness_{tag}.csv", ["method", "k", "prompt_index", "attack", "strength",
                                         "match", "bit_accuracy"], 3, len(ATTACKS))
    sources = {"mosaic": main_file(model), **baseline_files(model)}
    for method, path in sources.items():
        dets = {}
        for s in iter_samples(path, ("prompt_index", "k", "message", "generated_ids")):
            i, k = s["prompt_index"], s["k"]
            if (i >= N_COMMON or k not in EDIT_PAYLOADS.get(method, EDIT_PAYLOADS_BASELINE)
                    or out.has(method, k, i)):
                continue
            if k not in dets:
                dets[k] = (mosaic_detector(model, k) if method == "mosaic"
                           else baseline_detector(method, k, model, tok))
            det, rows = dets[k], []
            for name, strength in ATTACKS:
                rng = np.random.default_rng([SEED, i, k, ACODE[name], int(round(strength * 100))])
                ids = attack(s["generated_ids"], name, strength, rng, vocab)
                if method == "mosaic":
                    det.prf.clear_cache()
                    dec = det.detect_ids(ids, prompt_ids=pids[i])["message"]
                else:
                    dec = det.detect(ids, pids[i])["message"]
                rows.append([method, k, i, name, strength, int(dec == s["message"]),
                             float(np.mean(np.array(dec) == np.array(s["message"])))])
            out.add(rows)
    out.close()


def step_paraphrase(model, tag):
    """MOSAIC's DIPPER paraphrases (run_experiments_full.py --experiment paraphrase)."""
    path = os.path.join(MOS, f"opengen_paraphrase_{model.replace('/', '_')}.json")
    if not os.path.exists(path):
        print("no paraphrases yet:", path)
        return
    para = {(it["prompt_index"], it["k"]): it["para_ids"] for it in json.load(open(path))["items"]}
    out = Rows(f"paraphrase_{tag}.csv", ["prompt_index", "k", "match", "bit_accuracy", "p_value"], 2)
    dets, pids = {}, None
    for s in iter_samples(main_file(model), ("prompt_index", "k", "message")):
        i, k = s["prompt_index"], s["k"]
        if (i, k) not in para or out.has(i, k):
            continue
        if k not in dets:
            dets[k] = mosaic_detector(model, k)
        wm = dets[k]
        if pids is None:
            pids = prompt_ids(wm.tokenizer, N_COMMON)
        wm.prf.clear_cache()
        d = wm.detect_ids(para[(i, k)], prompt_ids=pids[i])
        out.add([[i, k, int(d["message"] == s["message"]),
                  float(np.mean(np.array(d["message"]) == np.array(s["message"]))),
                  d["p_value"]]])
    out.close()


def sweep_texts(path):
    """Yield (keys, delta, record) for every text of a sweep file. keys lists the
    numeric keys enclosing the record (payload, and the prompt in the length
    sweep). The files are pretty-printed JSON of a few hundred MB, so they are
    read line by line and one record is parsed at a time."""
    key_line = re.compile(r'^( *)"([^"]+)": (.*?),?\s*$')
    open_keys, delta, list_indent, buf, rec_indent = {}, None, None, None, None
    with open(path) as f:
        for line in f:
            ind = len(line) - len(line.lstrip(" "))
            if buf is not None:
                buf.append(line)
                if ind == rec_indent and line.strip().startswith("}"):
                    keys = [int(v) for _, v in sorted(open_keys.items()) if v.isdigit()]
                    yield keys, delta, json.loads("".join(buf).rstrip().rstrip(","))
                    buf = None
                continue
            if list_indent is not None and ind == list_indent + 2 and line.strip() == "{":
                buf, rec_indent = [line], ind
                continue
            if list_indent is not None and ind == list_indent and line.strip().startswith("]"):
                list_indent = None
                continue
            m = key_line.match(line)
            if not m:
                continue
            ind, key, val = len(m.group(1)), m.group(2), m.group(3)
            for j in [j for j in open_keys if j >= ind]:
                del open_keys[j]
            if val in ("{", "["):
                open_keys[ind] = key
            if key == "delta" and re.fullmatch(r"-?[0-9.]+", val):
                delta = float(val)
            if key == "results" and val == "[":
                list_indent = ind


def step_sweeps(model, tag):
    """The delta sweep (texts at each bias, with their perplexity) and the length
    sweep (each text cut to T tokens), both on the 10% prompt subset."""
    for name, header in (("delta", ["delta", "k", "prompt_index", "match", "perplexity"]),
                         ("tokens", ["k", "prompt_index", "T", "match"])):
        src = os.path.join(MOS, f"sweep_data_{name}.json")
        head = open(src).read(4096).split('"data"')[0].rstrip().rstrip(",") + "}"
        sweep_model = json.loads(head)["config"]["model"]
        out = Rows(f"sweep_{name}.csv", header, 3)
        dets, pids = {}, {}
        for keys, delta, r in sweep_texts(src):
            k = keys[0]
            key = (delta, k, r["idx"]) if name == "delta" else (k, keys[1], r["T"])
            if out.has(*key):
                continue
            if k not in dets:
                dets[k] = mosaic_detector(sweep_model, k)
            wm = dets[k]
            if r["prompt"] not in pids:
                pids = {r["prompt"]: wm.tokenizer(r["prompt"])["input_ids"]}
            wm.prf.clear_cache()
            dec = wm.detect_ids(r["generated_ids"], prompt_ids=pids[r["prompt"]])["message"]
            match = int(dec == r["true_message"])
            out.add([list(key) + [match] + ([r.get("perplexity", "")] if name == "delta" else [])])
        out.close()


STEPS = {"mosaic": step_mosaic, "baselines": step_baselines, "null": step_null,
         "robustness": step_robustness, "paraphrase": step_paraphrase, "sweeps": step_sweeps}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit(__doc__)
    model = sys.argv[2] if len(sys.argv) > 2 else "meta-llama/Llama-2-7b-hf"
    STEPS[sys.argv[1]](model, MODELS[model])
