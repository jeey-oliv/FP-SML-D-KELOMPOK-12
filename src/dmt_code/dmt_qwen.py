# ═════════ MODUL dmt_qwen.py — Qwen3-8B few-shot (vLLM / transformers / 4-bit), resume per chunk ═════════
"""dmt_qwen — Qwen3-8B instruction/few-shot tanpa fine-tuning (direct dan pivot).
Seed (42, 123, 2026) mengubah PEMILIHAN CONTOH few-shot; decoding greedy (deterministik).
Contoh hanya diambil dari partisi training rotasi yang sama. Prediksi disimpan per chunk.
Backend (vLLM / transformers / kuantisasi) dikunci pada percobaan pertama agar seluruh unit
memakai konfigurasi inferensi yang sama.
"""
from __future__ import annotations

import re
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from dmt_core import LOG, JsonlStore, atomic_write_json, read_json, StepBlocked
from dmt_data import DIALECTS, NAMES, tgt_col
from dmt_neural import predict_direct_pivot

LANG_DESC = {"ind": "Indonesian"}
for _d in DIALECTS:
    LANG_DESC[_d] = f"{NAMES[_d]} Javanese (a regional dialect of Javanese)"


def resolve_backend(qc):
    import torch
    want = qc["backend"]
    ngpu = torch.cuda.device_count()
    vram = [torch.cuda.get_device_properties(i).total_memory / 2 ** 30 for i in range(ngpu)]
    cc = [torch.cuda.get_device_capability(i) for i in range(ngpu)]
    if want == "auto":
        try:
            import vllm  # noqa
            has_vllm = True
        except Exception:
            has_vllm = False
        if has_vllm and ngpu and min(c[0] for c in cc) >= 7 and sum(vram) >= 30:
            want = "vllm"
        else:
            want = "hf"
    if want == "vllm":
        tp = 1 if (vram and vram[0] >= 30) else min(2, ngpu)
        dtype = "bfloat16" if cc and cc[0][0] >= 8 else "float16"
        return {"backend": "vllm", "tensor_parallel": tp, "dtype": dtype, "quant": "none"}
    if ngpu and max(vram) >= 22:
        return {"backend": "hf", "dtype": "bfloat16" if cc[0][0] >= 8 else "float16", "quant": "none", "device_map": "cuda:0"}
    if ngpu >= 2 and sum(vram) >= 30:
        return {"backend": "hf", "dtype": "float16", "quant": "none", "device_map": "auto"}
    if ngpu:
        return {"backend": "hf", "dtype": "float16", "quant": "bnb4", "device_map": "cuda:0"}
    return {"backend": "hf", "dtype": "float32", "quant": "none", "device_map": "cpu"}


class QwenEngine:
    def __init__(self, qc, be):
        self.qc, self.be = qc, be
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(qc["hf_id"])
        if be["backend"] == "vllm":
            from vllm import LLM
            self.llm = LLM(model=qc["hf_id"], dtype=be["dtype"], tensor_parallel_size=be["tensor_parallel"],
                           max_model_len=int(qc["max_model_len"]), gpu_memory_utilization=float(qc["gpu_memory_utilization"]),
                           seed=0, enforce_eager=bool(qc.get("enforce_eager", False)))
        else:
            import torch
            from transformers import AutoModelForCausalLM
            kw = {"torch_dtype": getattr(torch, be["dtype"]), "device_map": be["device_map"]}
            if be["quant"] == "bnb4":
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=torch.float16)
            self.model = AutoModelForCausalLM.from_pretrained(qc["hf_id"], **kw).eval()
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token

    def prompt(self, messages):
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, prompts):
        mx = int(self.qc["max_new_tokens"])
        if self.be["backend"] == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(temperature=0.0, max_tokens=mx)
            outs = self.llm.generate(prompts, sp, use_tqdm=False)
            return [o.outputs[0].text for o in outs]
        import torch
        res = []
        bs = int(self.qc["hf_batch_size"])
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=mx, do_sample=False, temperature=None, top_p=None, top_k=None,
                                          pad_token_id=self.tok.pad_token_id)
            res += self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return res


def clean_output(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.replace("<think>", "").replace("</think>", "")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    s = lines[0]
    s = re.sub(r"^(translation|terjemahan|output)\s*:\s*", "", s, flags=re.I)
    if len(s) >= 2 and s[0] in "\"'“" and s[-1] in "\"'”":
        s = s[1:-1].strip()
    return s


def example_pools(train_rows: pd.DataFrame):
    """Pool contoh per arah, hanya dari partisi training."""
    pools = {}
    for s in DIALECTS:
        rs = train_rows[train_rows["dialek"] == s]
        for t in DIALECTS:
            if t != s:
                pools[(s, t)] = list(zip(rs["teks_dialek"], rs[tgt_col(t)]))
        pools[(s, "ind")] = list(zip(rs["teks_dialek"], rs["teks_indonesia"]))
    for t in DIALECTS:
        pools[("ind", t)] = [(r["teks_indonesia"], r["teks_dialek"] if r["dialek"] == t else r[tgt_col(t)])
                             for _, r in train_rows.iterrows()]
    return pools


def pick_examples(pool, k, seed, key, query_text):
    h = int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng(h)
    cand = [i for i, (src, _) in enumerate(pool) if src.strip() != query_text.strip()]
    sel = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
    return [pool[cand[i]] for i in sorted(sel)]


def build_messages(qc, src_lang, tgt_lang, text, examples):
    sys_msg = qc["system_prompt"].format(src=LANG_DESC[src_lang], tgt=LANG_DESC[tgt_lang])
    msgs = [{"role": "system", "content": sys_msg}]
    for a, b in examples:
        msgs.append({"role": "user", "content": a})
        msgs.append({"role": "assistant", "content": b})
    msgs.append({"role": "user", "content": text})
    return msgs


def run_qwen_step(ctx, splits_dir, smoke=False):
    import torch
    cfg = ctx.cfg
    qc = dict(cfg["qwen"])
    if smoke:
        qc["hf_id"] = cfg["smoke"]["qwen_hf_id"]
    lock_p = ctx.path("backend_lock.json")
    lock = read_json(lock_p)
    be = resolve_backend(qc)
    if lock and not qc.get("allow_backend_change", False):
        if {k: lock[k] for k in ("backend", "dtype", "quant")} != {k: be[k] for k in ("backend", "dtype", "quant")}:
            raise StepBlocked(f"Backend Qwen sesi ini ({be}) berbeda dari yang dikunci ({lock}). Pakai GPU/instalasi yang sama "
                              f"agar seluruh fold x seed sebanding, atau set qwen.allow_backend_change=True secara sadar.")
        be = dict(lock, **{k: be[k] for k in be if k not in ("backend", "dtype", "quant")})
    else:
        atomic_write_json(lock_p, dict(be, hf_id=qc["hf_id"]))
    ctx.add_output("backend_lock.json")
    LOG.info("Qwen backend: %s", be)
    units = [ctx.unit(f"qwen_r{k}_s{seed}", {"model": "qwen", "rotation": k, "seed": seed, "k_shot": qc["k_shot"],
                                              "backend": {x: be[x] for x in ("backend", "dtype", "quant")}, "hf_id": qc["hf_id"]})
             for k in (1, 2, 3) for seed in cfg["seeds"][:1]]
    engine = None
    master = pd.read_csv(Path(splits_dir) / "master_for_splits.csv", dtype=str, keep_default_na=False)
    for u in units:
        if u.is_done():
            LOG.info("  ✔ %s sudah selesai (dilewati)", u.id)
            ctx.add_output(f"units/{u.id}/predictions.csv")
            ctx.add_output(f"units/{u.id}/pivot_stage1_predictions.csv")
            continue
        k, seed = u.params["rotation"], u.params["seed"]
        u.start()
        if engine is None:
            engine = QwenEngine(qc, be)
        split = pd.read_csv(Path(splits_dir) / f"split_r{k}.csv", dtype=str, keep_default_na=False)
        train_rows = master[master["utt_id"].isin(split.loc[split["split"] == "train", "utt_id"])]
        test = pd.read_csv(Path(splits_dir) / f"test_r{k}.csv", dtype=str, keep_default_na=False)
        pools = example_pools(train_rows)

        def translate(part):
            prompts = []
            for it in part:
                ex = pick_examples(pools[(it["src_lang"], it["tgt_lang"])], int(qc["k_shot"]), seed, it["key"] + "|" + it["tgt_lang"], it["src_text"])
                prompts.append(engine.prompt(build_messages(qc, it["src_lang"], it["tgt_lang"], it["src_text"], ex)))
            return [clean_output(o) for o in engine.generate(prompts)]

        predict_direct_pivot(u.dir, test, translate, int(qc["chunk_size"]), ctx.check_time)
        u.done(["predictions.csv", "pivot_stage1_predictions.csv"], {"backend": be})
        ctx.add_output(f"units/{u.id}/predictions.csv")
        ctx.add_output(f"units/{u.id}/pivot_stage1_predictions.csv")
        if ctx.pipe.cfg.get("backup", {}).get("after_each_unit") and ctx.pipe.on_interrupt:
            try:
                ctx.pipe.on_interrupt(ctx.pipe, ctx.name, light=True)
            except Exception as e:
                LOG.warning("Backup setelah unit gagal (tidak fatal): %s", e)
    return ctx.unit_status(units)