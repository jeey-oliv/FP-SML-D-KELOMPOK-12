# ═════════ MODUL dmt_neural.py — Fine-tuning & inferensi NLLB/mBART/mT5 dengan resume penuh ═════════
"""dmt_neural — fine-tuning multiarah (Setting S) dan inferensi direct/pivot untuk
NLLB-200-distilled-600M, mBART-50, dan mT5-small, dengan checkpoint & resume penuh:
bobot model, optimizer, scheduler, GradScaler (AMP), RNG, posisi epoch/batch, riwayat training.

torch/transformers hanya di-import di dalam fungsi agar modul dapat diimpor tanpa GPU.
"""
from __future__ import annotations

import os
import math
import json
import time
import copy
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from dmt_core import (
    LOG, TrainStateStore, JsonlStore, atomic_write_json, atomic_write_csv,
    read_json, stable_hash, cached_artifact, TimeBudgetExceeded, now_iso
)
from dmt_data import DIALECTS, NAMES, test_directions

LANGS = DIALECTS + ["ind"]


# ----------------------------------------------------------------------------- helpers
def set_all_seeds(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state():
    import torch
    st = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state()
    }
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    import torch
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except Exception as e:
            LOG.warning("RNG CUDA tidak dapat dipulihkan: %s", e)


def make_grad_scaler(enabled):
    import torch
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


# ----------------------------------------------------------------------------- codec
class Codec:
    """Membentuk input/label sesuai keluarga model."""

    def __init__(self, tok, mcfg):
        self.tok = tok
        self.family = mcfg["family"]
        self.max_src = int(mcfg["max_source_len"])
        self.max_tgt = int(mcfg["max_target_len"])
        self.lang_tok = {}

        if self.family in ("nllb", "mbart"):
            for d in DIALECTS:
                self.lang_tok[d] = mcfg["dialect_token_fmt"].format(d=d)
            self.lang_tok["ind"] = mcfg["ind_lang_code"]

        self.eos = tok.eos_token_id
        self.pad = tok.pad_token_id

    def lang_id(self, code):
        tid = self.tok.convert_tokens_to_ids(self.lang_tok[code])
        if tid is None or tid == self.tok.unk_token_id:
            raise ValueError(f"Token bahasa {self.lang_tok[code]} tidak ada di tokenizer")
        return tid

    def encode_src(self, text, src, tgt):
        if self.family == "t5":
            return self.tok(
                f"translate {NAMES[src]} to {NAMES[tgt]}: {text}",
                truncation=True,
                max_length=self.max_src
            )["input_ids"]

        ids = self.tok(text, add_special_tokens=False)["input_ids"][: self.max_src - 2]
        return [self.lang_id(src)] + ids + [self.eos]

    def encode_tgt(self, text, tgt):
        if self.family == "t5":
            return self.tok(
                text_target=text,
                truncation=True,
                max_length=self.max_tgt
            )["input_ids"]

        ids = self.tok(text, add_special_tokens=False)["input_ids"][: self.max_tgt - 2]
        return [self.lang_id(tgt)] + ids + [self.eos]

    def gen_kwargs(self, tgt):
        return (
            {"forced_bos_token_id": self.lang_id(tgt)}
            if self.family in ("nllb", "mbart") else {}
        )


def load_tokenizer_and_model(mcfg, from_dir=None, for_training=True):
    """Muat base model atau model dari checkpoint."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    if from_dir:
        tok = AutoTokenizer.from_pretrained(str(Path(from_dir) / "tokenizer"))
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(Path(from_dir) / "model"),
            torch_dtype=torch.float32
        )
        return tok, model

    tok = AutoTokenizer.from_pretrained(mcfg["hf_id"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        mcfg["hf_id"],
        torch_dtype=torch.float32
    )

    if mcfg["family"] in ("nllb", "mbart"):
        new = [mcfg["dialect_token_fmt"].format(d=d) for d in DIALECTS]
        added = tok.add_tokens(new, special_tokens=True)

        if added:
            model.resize_token_embeddings(len(tok))
            init_id = tok.convert_tokens_to_ids(mcfg["init_dialect_from"])

            with torch.no_grad():
                emb = model.get_input_embeddings().weight
                for t in new:
                    emb[tok.convert_tokens_to_ids(t)] = emb[init_id].clone()

                out = model.get_output_embeddings()
                if out is not None and out.weight.data_ptr() != emb.data_ptr():
                    for t in new:
                        out.weight[tok.convert_tokens_to_ids(t)] = out.weight[init_id].clone()

        LOG.info(
            "  token dialek ditambahkan (%d), diinisialisasi dari %s",
            added, mcfg["init_dialect_from"]
        )

    return tok, model


# ----------------------------------------------------------------------------- data
def tokenize_pairs(codec, pairs: pd.DataFrame):
    src = [
        codec.encode_src(s, a, b)
        for s, a, b in zip(pairs["src_text"], pairs["src_lang"], pairs["tgt_lang"])
    ]
    tgt = [
        codec.encode_tgt(t, b)
        for t, b in zip(pairs["tgt_text"], pairs["tgt_lang"])
    ]

    trunc_src = sum(len(x) >= codec.max_src for x in src)
    trunc_tgt = sum(len(x) >= codec.max_tgt for x in tgt)

    return {
        "src": src,
        "tgt": tgt,
        "trunc_src": trunc_src,
        "trunc_tgt": trunc_tgt
    }


def epoch_batches(lengths, batch_size, seed, epoch):
    """Urutan batch deterministik per seed dan epoch."""
    rng = np.random.default_rng(seed * 100003 + epoch)
    idx = rng.permutation(len(lengths))
    block = batch_size * 50
    batches = []

    for i in range(0, len(idx), block):
        chunk = sorted(idx[i:i + block], key=lambda j: lengths[j])
        batches += [
            chunk[k:k + batch_size]
            for k in range(0, len(chunk), batch_size)
        ]

    order = rng.permutation(len(batches))
    return [batches[o] for o in order]


def collate(idx, data, pad_id, device):
    import torch

    src = [data["src"][i] for i in idx]
    tgt = [data["tgt"][i] for i in idx]

    ms = max(map(len, src))
    mt = max(map(len, tgt))

    ii = torch.full((len(idx), ms), pad_id, dtype=torch.long)
    am = torch.zeros((len(idx), ms), dtype=torch.long)
    lb = torch.full((len(idx), mt), -100, dtype=torch.long)

    for k, (s, t) in enumerate(zip(src, tgt)):
        ii[k, :len(s)] = torch.tensor(s)
        am[k, :len(s)] = 1
        lb[k, :len(t)] = torch.tensor(t)

    return ii.to(device), am.to(device), lb.to(device)


# ----------------------------------------------------------------------------- training
def train_unit(
    unit, mcfg, ckcfg, seed, train_data, val_data,
    tok, model, device, check_time, log_prefix=""
):
    """Training dengan resume. Mengembalikan path folder bobot terbaik."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    hp = mcfg["train"]
    bs = int(hp["batch_size"])
    accum = int(hp["grad_accum"])

    amp = bool(hp.get("fp16", False)) and device.type == "cuda"

    store = TrainStateStore(
        unit.dir / "train_state",
        keep_previous=ckcfg["keep_previous_train_ckpt"],
        full_max_mb=ckcfg.get("train_ckpt_full_hash_max_mb", 64)
    )

    best_dir = unit.dir / "best"
    hist_path = unit.dir / "training_history.csv"
    done_marker = unit.dir / "_TRAINING_DONE.json"
    hp_hash = stable_hash(hp)

    if (
        read_json(done_marker, {}).get("hp_hash") == hp_hash
        and (best_dir / "_COMPLETE.json").exists()
    ):
        LOG.info("%s training sudah selesai sebelumnya -> lanjut ke prediksi", log_prefix)
        return best_dir

    if not val_data["src"]:
        raise ValueError("data validasi kosong; early stopping tidak dapat dihitung")

    lengths = [
        len(s) + len(t)
        for s, t in zip(train_data["src"], train_data["tgt"])
    ]

    n_opt_steps_epoch = math.ceil(math.ceil(len(lengths) / bs) / accum)
    total_steps = n_opt_steps_epoch * int(hp["max_epochs"])

    ck_dir, marker = store.load_latest_valid(deep=True)

    if ck_dir is not None:
        if marker.get("hp_hash") != hp_hash:
            raise RuntimeError(
                "Checkpoint training memakai hyperparameter berbeda; "
                "hapus train_state atau kembalikan CONFIG."
            )

        LOG.info(
            "%s RESUME dari checkpoint global_step=%s (epoch %s, batch %s)",
            log_prefix,
            marker["global_step"],
            marker["epoch"],
            marker["opt_step_in_epoch"]
        )

        tok, model = load_tokenizer_and_model(mcfg, from_dir=ck_dir)

    model.to(device)

    # Gradient checkpointing khusus mT5.
    # Batch size, grad_accum, dan FP32 tidak diubah.
    if hp.get("gradient_checkpointing") or mcfg.get("family") == "t5":
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]

    groups = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": float(hp["weight_decay"])
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0
        }
    ]

    optim = torch.optim.AdamW(
        groups,
        lr=float(hp["lr"]),
        betas=(0.9, 0.999),
        eps=1e-8
    )

    warm = (
        int(hp["warmup_ratio"] * total_steps)
        if hp.get("warmup_ratio") is not None
        else int(hp.get("warmup_steps", 0))
    )

    sched = get_linear_schedule_with_warmup(optim, warm, total_steps)
    scaler = make_grad_scaler(amp)

    state = {
        "epoch": 0,
        "opt_step_in_epoch": 0,
        "global_step": 0,
        "best_val": float("inf"),
        "bad_epochs": 0,
        "history": [],
        "hp_hash": hp_hash,
        "seed": seed
    }

    if ck_dir is not None:
        optim.load_state_dict(
            torch.load(ck_dir / "optimizer.pt", map_location=device, weights_only=False)
        )
        sched.load_state_dict(
            torch.load(ck_dir / "scheduler.pt", weights_only=False)
        )

        if (ck_dir / "scaler.pt").exists():
            scaler.load_state_dict(
                torch.load(ck_dir / "scaler.pt", weights_only=False)
            )

        state = json.loads((ck_dir / "trainer_state.json").read_text())
        set_rng_state(torch.load(ck_dir / "rng.pt", weights_only=False))
    else:
        set_all_seeds(seed)

    def save_ckpt(reason):
        def writer(tmp):
            model.save_pretrained(str(tmp / "model"))
            tok.save_pretrained(str(tmp / "tokenizer"))
            torch.save(optim.state_dict(), tmp / "optimizer.pt")
            torch.save(sched.state_dict(), tmp / "scheduler.pt")
            torch.save(scaler.state_dict(), tmp / "scaler.pt")
            torch.save(get_rng_state(), tmp / "rng.pt")
            (tmp / "trainer_state.json").write_text(json.dumps(state))

        t0 = time.time()

        store.save(
            {
                "global_step": state["global_step"],
                "epoch": state["epoch"],
                "opt_step_in_epoch": state["opt_step_in_epoch"],
                "hp_hash": hp_hash,
                "reason": reason
            },
            writer
        )

        LOG.info(
            "%s checkpoint disimpan (step %d, %s, %.0f s)",
            log_prefix,
            state["global_step"],
            reason,
            time.time() - t0
        )

    # -------------------------------------------------------------------------
    # Evaluasi: batch mT5 diperkecil hanya pada evaluasi, bukan training.
    # -------------------------------------------------------------------------
    def evaluate():
        model.eval()

        tot, ntok = 0.0, 0

        vlen = [
            len(s) + len(t)
            for s, t in zip(val_data["src"], val_data["tgt"])
        ]

        order = sorted(range(len(vlen)), key=lambda i: vlen[i])

        eval_bs = 4 if mcfg.get("family") == "t5" else bs * 2

        with torch.inference_mode():
            for k in range(0, len(order), eval_bs):
                ii, am, lb = collate(
                    order[k:k + eval_bs],
                    val_data,
                    tok.pad_token_id,
                    device
                )

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp
                ):
                    out = model(
                        input_ids=ii,
                        attention_mask=am,
                        labels=lb
                    )

                n = int((lb != -100).sum())
                tot += float(out.loss) * n
                ntok += n

        model.train()
        return tot / max(ntok, 1)

    def save_best():
        tmp = unit.dir / "best_tmp"

        if tmp.exists():
            shutil.rmtree(tmp)

        model.save_pretrained(str(tmp / "model"))
        tok.save_pretrained(str(tmp / "tokenizer"))

        from dmt_core import build_manifest

        files = [
            str(p.relative_to(tmp))
            for p in tmp.rglob("*")
            if p.is_file()
        ]

        atomic_write_json(
            tmp / "_COMPLETE.json",
            {
                "global_step": state["global_step"],
                "val_loss": state["best_val"],
                "manifest": build_manifest(tmp, files, 64)
            }
        )

        if best_dir.exists():
            shutil.rmtree(best_dir)

        os.replace(tmp, best_dir)

    ck_every = 60 * float(ckcfg["train_ckpt_every_minutes"])
    last_save = time.time()
    debug_stop = ckcfg.get("debug_interrupt_at_step")

    model.train()
    stop = False

    while state["epoch"] < int(hp["max_epochs"]) and not stop:
        ep = state["epoch"]

        batches = epoch_batches(lengths, bs, seed, ep)

        opt_batches = [
            batches[i:i + accum]
            for i in range(0, len(batches), accum)
        ]

        run_loss, run_n = 0.0, 0

        for oi in range(state["opt_step_in_epoch"], len(opt_batches)):
            n_tok_total = sum(
                int(sum(len(train_data["tgt"][j]) for j in b))
                for b in opt_batches[oi]
            )

            for b in opt_batches[oi]:
                ii, am, lb = collate(
                    b,
                    train_data,
                    tok.pad_token_id,
                    device
                )

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp
                ):
                    out = model(
                        input_ids=ii,
                        attention_mask=am,
                        labels=lb
                    )

                    n = int((lb != -100).sum())
                    loss = out.loss * (n / max(n_tok_total, 1))

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"loss NaN/inf pada step {state['global_step']} "
                        f"(cek fp16 untuk {mcfg['family']})"
                    )

                scaler.scale(loss).backward()

                run_loss += float(out.loss.detach()) * n
                run_n += n

            scaler.unscale_(optim)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(hp["max_grad_norm"])
            )

            scaler.step(optim)
            scaler.update()
            sched.step()
            optim.zero_grad(set_to_none=True)

            state["global_step"] += 1
            state["opt_step_in_epoch"] = oi + 1

            if state["global_step"] % int(hp.get("log_every", 200)) == 0:
                LOG.info(
                    "%s ep %d step %d/%d loss %.4f lr %.2e",
                    log_prefix,
                    ep,
                    oi + 1,
                    len(opt_batches),
                    run_loss / max(run_n, 1),
                    sched.get_last_lr()[0]
                )

            try:
                check_time()

                if debug_stop and state["global_step"] == int(debug_stop):
                    raise TimeBudgetExceeded(
                        f"[debug] interupsi buatan pada step {debug_stop}"
                    )

            except TimeBudgetExceeded:
                save_ckpt("time_budget")
                raise

            if time.time() - last_save > ck_every:
                save_ckpt("periodic")
                last_save = time.time()

        vloss = evaluate()
        train_loss = run_loss / max(run_n, 1)

        improved = (
            vloss < state["best_val"] - float(hp.get("min_delta", 0.0))
        )

        state["history"].append(
            {
                "epoch": ep,
                "global_step": state["global_step"],
                "train_loss": train_loss,
                "val_loss": vloss,
                "improved": improved,
                "time": now_iso()
            }
        )

        if improved:
            state["best_val"] = vloss
            state["bad_epochs"] = 0
            save_best()
        else:
            state["bad_epochs"] += 1

        LOG.info(
            "%s epoch %d selesai: train %.4f val %.4f %s",
            log_prefix,
            ep,
            train_loss,
            vloss,
            "★" if improved else ""
        )

        state["epoch"] = ep + 1
        state["opt_step_in_epoch"] = 0

        if state["bad_epochs"] >= int(hp["early_stopping_patience"]):
            LOG.info(
                "%s early stopping (patience %s)",
                log_prefix,
                hp["early_stopping_patience"]
            )
            stop = True

        atomic_write_csv(pd.DataFrame(state["history"]), hist_path)

        if not stop and state["epoch"] < int(hp["max_epochs"]):
            save_ckpt("epoch_end")

        last_save = time.time()

    atomic_write_csv(pd.DataFrame(state["history"]), hist_path)

    atomic_write_json(
        done_marker,
        {
            "hp_hash": hp_hash,
            "best_val": state["best_val"],
            "global_step": state["global_step"],
            "epochs": state["epoch"],
            "finished_at": now_iso()
        }
    )

    if ckcfg.get("delete_train_state_after_training", True):
        store.clear()

    return best_dir


# ----------------------------------------------------------------------------- inference
def generate_batch(model, codec, srcs, src_lang, tgt_lang, device, gcfg):
    import torch

    enc = [
        codec.encode_src(s, src_lang, tgt_lang)
        for s in srcs
    ]

    m = max(map(len, enc))

    ii = torch.full((len(enc), m), codec.pad, dtype=torch.long)
    am = torch.zeros_like(ii)

    for k, e in enumerate(enc):
        ii[k, :len(e)] = torch.tensor(e)
        am[k, :len(e)] = 1

    with torch.no_grad():
        out = model.generate(
            input_ids=ii.to(device),
            attention_mask=am.to(device),
            num_beams=int(gcfg["num_beams"]),
            max_new_tokens=int(gcfg["max_new_tokens"]),
            **codec.gen_kwargs(tgt_lang)
        )

    return [
        s.strip()
        for s in codec.tok.batch_decode(out, skip_special_tokens=True)
    ]


def run_generation(store: JsonlStore, items, translate_fn, chunk, check_time, label):
    """Memproses item yang belum tersimpan."""
    done = store.keys()
    todo = [it for it in items if it["key"] not in done]

    if not todo:
        return 0

    LOG.info(
        "  %s: %d item (%d sudah tersimpan)",
        label,
        len(todo),
        len(items) - len(todo)
    )

    todo.sort(
        key=lambda it: (
            it["src_lang"],
            it["tgt_lang"],
            len(it["src_text"])
        )
    )

    t0, n = time.time(), 0

    for k in range(0, len(todo), chunk):
        part = todo[k:k + chunk]
        hyps = translate_fn(part)

        store.append_many(
            [
                {"key": it["key"], "hyp": h}
                for it, h in zip(part, hyps)
            ]
        )

        n += len(part)

        LOG.info(
            "    %s %d/%d (%.1f item/s)",
            label,
            n,
            len(todo),
            n / max(time.time() - t0, 1e-6)
        )

        check_time()

    return n


def predict_direct_pivot(unit_dir, test: pd.DataFrame, translate_fn, chunk, check_time):
    """Inferensi direct dan pivot dua tahap."""
    unit_dir = Path(unit_dir)

    dirs = test_directions(test)

    s_direct = JsonlStore(unit_dir / "pred_direct.jsonl")
    s_p1 = JsonlStore(unit_dir / "pred_pivot_stage1.jsonl")
    s_p2 = JsonlStore(unit_dir / "pred_pivot_stage2.jsonl")

    items = [
        {
            "key": r.key,
            "src_lang": r.src,
            "tgt_lang": r.tgt,
            "src_text": r.src_text
        }
        for r in dirs.itertuples()
    ]

    run_generation(
        s_direct, items, translate_fn, chunk, check_time, "direct"
    )

    st1 = [
        {
            "key": f"{r.utt_id}|{r.dialek}>ind",
            "src_lang": r.dialek,
            "tgt_lang": "ind",
            "src_text": r.teks_dialek
        }
        for r in test.itertuples()
    ]

    run_generation(
        s_p1,
        st1,
        translate_fn,
        chunk,
        check_time,
        "pivot tahap-1 (sumber->Indonesia)"
    )

    p1 = {
        r["key"]: r["hyp"]
        for r in s_p1.load()
    }

    if len(p1) < len(st1):
        raise RuntimeError("pivot tahap-1 belum lengkap")

    st2 = [
        {
            "key": f"{r.utt_id}|{r.src}>{r.tgt}",
            "src_lang": "ind",
            "tgt_lang": r.tgt,
            "src_text": p1[f"{r.utt_id}|{r.src}>ind"]
        }
        for r in dirs.itertuples()
    ]

    run_generation(
        s_p2,
        st2,
        translate_fn,
        chunk,
        check_time,
        "pivot tahap-2 (Indonesia->target)"
    )

    hd = {
        r["key"]: r["hyp"]
        for r in s_direct.load()
    }

    hp2 = {
        r["key"]: r["hyp"]
        for r in s_p2.load()
    }

    rows = []

    for r in dirs.itertuples():
        base = {
            "key": r.key,
            "utt_id": r.utt_id,
            "group": r.group,
            "fold": r.fold,
            "src": r.src,
            "tgt": r.tgt,
            "ref": r.ref,
            "src_text": r.src_text,
            "ind_ref": r.ind_ref
        }

        rows.append(
            dict(
                base,
                mode="direct",
                hyp=hd[r.key],
                pivot_ind_hyp=""
            )
        )

        rows.append(
            dict(
                base,
                mode="pivot",
                hyp=hp2[r.key],
                pivot_ind_hyp=p1[f"{r.utt_id}|{r.src}>ind"]
            )
        )

    pred = pd.DataFrame(rows)

    if pred["hyp"].isna().any():
        raise RuntimeError("ada prediksi kosong/NaN")

    atomic_write_csv(pred, unit_dir / "predictions.csv")

    stage1 = pd.DataFrame(
        [
            {
                "utt_id": k.split("|")[0],
                "src": k.split("|")[1].split(">")[0],
                "hyp_ind": v
            }
            for k, v in p1.items()
        ]
    )

    atomic_write_csv(
        stage1.sort_values("utt_id"),
        unit_dir / "pivot_stage1_predictions.csv"
    )

    return pred


# ----------------------------------------------------------------------------- step body
def run_neural_step(ctx, model_key, splits_dir, pairs_dir, smoke=False):
    """Satu tahap model neural = 9 unit."""
    import torch

    cfg = ctx.cfg
    mcfg = copy.deepcopy(cfg["models"][model_key])
    ckcfg = cfg["checkpoint"]

    if smoke:
        mcfg["train"].update(cfg["smoke"]["train_overrides"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cpu":
        LOG.warning(
            "Training %s di CPU: sangat lambat.",
            model_key
        )

    units = [
        ctx.unit(
            f"{model_key}_r{k}_s{seed}",
            {
                "model": model_key,
                "rotation": k,
                "seed": seed
            }
        )
        for k in (1, 2, 3)
        for seed in cfg["seeds"]
    ]

    for u in units:
        if u.is_done():
            LOG.info("  ✔ %s sudah selesai (dilewati)", u.id)

            ctx.add_output(f"units/{u.id}/predictions.csv")
            ctx.add_output(f"units/{u.id}/pivot_stage1_predictions.csv")
            ctx.add_output(
                f"units/{u.id}/training_history.csv",
                in_digest=False
            )
            continue

        k = u.params["rotation"]
        seed = u.params["seed"]

        u.start()
        prefix = f"[{u.id}]"

        tr = pd.read_csv(
            Path(pairs_dir) / f"pairs_train_r{k}.csv",
            dtype=str,
            keep_default_na=False
        )

        va = pd.read_csv(
            Path(pairs_dir) / f"pairs_val_r{k}.csv",
            dtype=str,
            keep_default_na=False
        )

        test = pd.read_csv(
            Path(splits_dir) / f"test_r{k}.csv",
            dtype=str,
            keep_default_na=False
        )

        best = u.dir / "best"

        if not (
            read_json(u.dir / "_TRAINING_DONE.json", {}).get("hp_hash")
            == stable_hash(mcfg["train"])
            and (best / "_COMPLETE.json").exists()
        ):
            tok, model = load_tokenizer_and_model(mcfg)
            codec = Codec(tok, mcfg)

            shared = ctx.path("shared")
            shared.mkdir(parents=True, exist_ok=True)

            tk_fp = stable_hash(
                {
                    "hf": mcfg["hf_id"],
                    "fmt": mcfg.get("dialect_token_fmt"),
                    "len": [
                        mcfg["max_source_len"],
                        mcfg["max_target_len"]
                    ],
                    "train": stable_hash(tr.values.tolist()),
                    "val": stable_hash(va.values.tolist())
                }
            )

            import torch as _t

            data = cached_artifact(
                shared / f"tok_{model_key}_r{k}.pt",
                tk_fp,
                lambda: {
                    "train": tokenize_pairs(codec, tr),
                    "val": tokenize_pairs(codec, va)
                },
                lambda o, p: _t.save(o, p),
                lambda p: _t.load(p, weights_only=False)
            )

            LOG.info(
                "%s pasangan train=%d val=%d (terpotong src=%d tgt=%d)",
                prefix,
                len(tr),
                len(va),
                data["train"]["trunc_src"],
                data["train"]["trunc_tgt"]
            )

            train_unit(
                u,
                mcfg,
                ckcfg,
                seed,
                data["train"],
                data["val"],
                tok,
                model,
                device,
                ctx.check_time,
                prefix
            )

            del model

            if device.type == "cuda":
                torch.cuda.empty_cache()

        # ---- prediksi dari bobot terbaik
        tok, model = load_tokenizer_and_model(
            mcfg,
            from_dir=best
        )

        if device.type == "cuda" and mcfg["infer"].get("fp16", False):
            model.half()

        model.to(device).eval()
        codec = Codec(tok, mcfg)
        gcfg = mcfg["infer"]

        def translate(part):
            out = []
            bsz = int(gcfg["batch_size"])
            i = 0

            while i < len(part):
                j = i

                while (
                    j < len(part)
                    and j - i < bsz
                    and (
                        part[j]["src_lang"],
                        part[j]["tgt_lang"]
                    ) == (
                        part[i]["src_lang"],
                        part[i]["tgt_lang"]
                    )
                ):
                    j += 1

                out += generate_batch(
                    model,
                    codec,
                    [p["src_text"] for p in part[i:j]],
                    part[i]["src_lang"],
                    part[i]["tgt_lang"],
                    device,
                    gcfg
                )

                i = j

            return out

        predict_direct_pivot(
            u.dir,
            test,
            translate,
            int(ckcfg["pred_chunk_size"]),
            ctx.check_time
        )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

        outs = [
            "predictions.csv",
            "pivot_stage1_predictions.csv",
            "training_history.csv",
            "_TRAINING_DONE.json"
        ]

        if ckcfg.get("keep_final_weights", "none") == "best":
            outs.append("best")
        elif best.exists():
            shutil.rmtree(best)

        u.done(
            outs,
            summary=read_json(
                u.dir / "_TRAINING_DONE.json",
                {}
            )
        )

        ctx.add_output(f"units/{u.id}/predictions.csv")
        ctx.add_output(f"units/{u.id}/pivot_stage1_predictions.csv")
        ctx.add_output(
            f"units/{u.id}/training_history.csv",
            in_digest=False
        )

        if (
            ctx.pipe.cfg.get("backup", {}).get("after_each_unit")
            and ctx.pipe.on_interrupt
        ):
            try:
                ctx.pipe.on_interrupt(
                    ctx.pipe,
                    ctx.name,
                    light=True
                )
            except Exception as e:
                LOG.warning(
                    "Backup setelah unit gagal (tidak fatal): %s",
                    e
                )

    return ctx.unit_status(units)
