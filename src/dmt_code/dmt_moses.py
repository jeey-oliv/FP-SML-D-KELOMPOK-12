# ═════════ MODUL dmt_moses.py — Moses SMT: instalasi tercache, LM, 42 sistem per rotasi, decoding direct/pivot ═════════
"""dmt_moses — Moses phrase-based SMT: direct (30 sistem s->t) dan pivot dua tahap
(6 sistem s->ind + 6 sistem ind->t) per rotasi, dilatih dari split yang sama.
Deterministik (mgiza 1 thread, tanpa tuning MERT secara default).

Checkpoint: setiap LM, sistem, dan decoding punya penanda _DONE.json + manifest; yang valid
dilewati saat resume. Binary Moses yang sudah terpasang disimpan sebagai tar di penyimpanan
persisten sehingga tidak perlu dikompilasi ulang pada sesi berikutnya.
"""
from __future__ import annotations

import os
import re
import stat
import shutil
import tarfile
import subprocess
import urllib.request
from pathlib import Path

import pandas as pd

from dmt_core import (LOG, atomic_write_json, atomic_write_csv, read_json, build_manifest, verify_manifest,
                      now_iso, StepBlocked, stable_hash)
from dmt_data import DIALECTS, test_directions, tgt_col


# ----------------------------------------------------------------------------- tools
class MosesTools:
    def __init__(self, root):
        root = Path(root)
        self.root = root
        self.moses = self._find(root, "moses", want_dir="bin")
        self.lmplz = self._find(root, "lmplz")
        self.build_binary = self._find(root, "build_binary")
        self.train_model = self._find(root, "train-model.perl")
        self.mgiza = self._find(root, "mgiza")
        self.scripts = self.train_model.parent.parent if self.train_model else None
        self.tokenizer = self.scripts / "tokenizer" / "tokenizer.perl" if self.scripts else None
        self.detokenizer = self.scripts / "tokenizer" / "detokenizer.perl" if self.scripts else None
        self.clean = self.scripts / "training" / "clean-corpus-n.perl" if self.scripts else None
        self.mgiza_dir = self.mgiza.parent if self.mgiza else None

    @staticmethod
    def _find(root, name, want_dir=None):
        for p in sorted(root.rglob(name)):
            if p.is_file() and (want_dir is None or p.parent.name == want_dir):
                return p
        return None

    def missing(self):
        req = {"moses": self.moses, "lmplz": self.lmplz, "build_binary": self.build_binary,
               "train-model.perl": self.train_model, "mgiza": self.mgiza, "tokenizer.perl": self.tokenizer,
               "detokenizer.perl": self.detokenizer, "clean-corpus-n.perl": self.clean}
        miss = [k for k, v in req.items() if v is None or not Path(v).exists()]
        if self.mgiza_dir is not None:
            for need in ("mkcls",):
                if not list(self.mgiza_dir.glob(need)) and not list(self.root.rglob(need)):
                    miss.append(need)
            if not (list(self.mgiza_dir.glob("snt2cooc*"))):
                miss.append("snt2cooc")
        return miss


def _make_exec(root):
    for p in Path(root).rglob("*"):
        if p.is_file() and (p.parent.name in ("bin", "mgiza", "training-tools") or p.suffix in (".perl", ".pl", ".py", ".sh")):
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _sh(cmd, log_path, cwd=None, stdin_path=None, stdout_path=None, env=None):
    """Jalankan perintah shell; log digabung ke log_path. Gagal -> RuntimeError dengan ekor log."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n$ {cmd}\n")
        lf.flush()
        fin = open(stdin_path, "rb") if stdin_path else None
        fout = open(stdout_path, "wb") if stdout_path else lf
        try:
            r = subprocess.run(cmd, shell=True, cwd=cwd, stdin=fin, stdout=fout, stderr=lf, env=env)
        finally:
            if fin:
                fin.close()
            if stdout_path:
                fout.close()
    if r.returncode != 0:
        tail = log_path.read_text(errors="ignore")[-3000:]
        raise RuntimeError(f"Perintah gagal ({r.returncode}): {cmd}\n--- ekor log ---\n{tail}")


def ensure_moses(cfg, persistent_cache: Path, local_dir: Path, log_path: Path):
    mc = cfg["moses"]
    if mc.get("tools_dir"):
        T = MosesTools(mc["tools_dir"])
        if T.missing():
            raise RuntimeError(f"moses.tools_dir tidak lengkap: {T.missing()}")
        return T
    local_dir = Path(local_dir)
    T = MosesTools(local_dir) if local_dir.exists() else None
    if T and not T.missing():
        return T
    cache = Path(persistent_cache) / "moses_tools.tar.gz"
    if cache.exists():
        LOG.info("Moses: memulihkan binary dari cache %s", cache)
        local_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(cache, "r:gz") as tar:
            tar.extractall(local_dir)
        _make_exec(local_dir)
        T = MosesTools(local_dir)
        if not T.missing():
            return T
        LOG.warning("Cache Moses tidak lengkap (%s); memasang ulang", T.missing())
    errors = []
    for method in mc["install_methods"]:
        try:
            if method == "prebuilt":
                _install_prebuilt(mc["prebuilt_urls"], local_dir, log_path)
            elif method == "compile":
                _install_compile(local_dir, log_path, mc.get("compile_jobs", 4))
            T = MosesTools(local_dir)
            if T.missing():
                raise RuntimeError(f"komponen hilang setelah instalasi: {T.missing()}")
            Path(persistent_cache).mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + ".tmp")
            with tarfile.open(tmp, "w:gz") as tar:
                tar.add(local_dir, arcname=".")
            os.replace(tmp, cache)
            LOG.info("Moses terpasang (%s) dan disimpan ke cache persisten", method)
            return T
        except Exception as e:
            errors.append(f"{method}: {str(e)[:500]}")
            LOG.warning("Instalasi Moses metode %s gagal: %s", method, str(e)[:300])
    raise RuntimeError("Semua metode instalasi Moses gagal:\n" + "\n".join(errors))


def _install_prebuilt(urls, local_dir, log_path):
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    for url in urls:
        dst = local_dir.parent / "moses_prebuilt.tgz"
        LOG.info("Moses: mengunduh %s", url)
        urllib.request.urlretrieve(url, dst)
        with tarfile.open(dst, "r:*") as tar:
            tar.extractall(local_dir)
        dst.unlink()
        _make_exec(local_dir)
        if not MosesTools(local_dir).missing():
            return
    raise RuntimeError("prebuilt tidak lengkap")


def _install_compile(local_dir, log_path, jobs):
    local_dir = Path(local_dir)
    build = local_dir.parent / "moses_build"
    build.mkdir(parents=True, exist_ok=True)
    LOG.info("Moses: kompilasi dari sumber (±20–40 menit, hanya sekali; hasil disimpan ke cache)")
    _sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential git pkg-config "
        "automake libtool wget zlib1g-dev python3-dev libbz2-dev liblzma-dev libboost-all-dev cmake", log_path)
    if not (build / "mosesdecoder").exists():
        _sh("git clone --depth 1 https://github.com/moses-smt/mosesdecoder.git", log_path, cwd=build)
    _sh(f"./bjam -j{jobs} -q --max-kenlm-order=6 link=static", log_path, cwd=build / "mosesdecoder")
    if not (build / "mgiza").exists():
        _sh("git clone --depth 1 https://github.com/moses-smt/mgiza.git", log_path, cwd=build)
    _sh(f"cmake . && make -j{jobs} && make install", log_path, cwd=build / "mgiza" / "mgizapp")
    shutil.copytree(build / "mosesdecoder" / "bin", local_dir / "bin", dirs_exist_ok=True)
    shutil.copytree(build / "mosesdecoder" / "scripts", local_dir / "scripts", dirs_exist_ok=True)
    tt = local_dir / "training-tools"
    tt.mkdir(parents=True, exist_ok=True)
    for p in (build / "mgiza" / "mgizapp" / "bin").glob("*"):
        shutil.copy2(p, tt / p.name)
    shutil.copy2(build / "mgiza" / "mgizapp" / "scripts" / "merge_alignment.py", tt / "merge_alignment.py")
    _make_exec(local_dir)


# ----------------------------------------------------------------------------- sub-task markers
def _task_done(work, keys=None):
    meta = read_json(Path(work) / "_DONE.json")
    if not meta:
        return False
    ok, probs = verify_manifest(work, meta["manifest"], deep=True)
    if not ok:
        LOG.warning("Moses sub-tugas %s rusak (%s) -> diulang", Path(work).name, probs[:2])
    return ok and (keys is None or meta.get("key") == keys)


def _task_mark(work, files, key=None, extra=None):
    man = build_manifest(work, files, 512)
    atomic_write_json(Path(work) / "_DONE.json", dict({"manifest": man, "key": key, "work_dir": str(work), "done_at": now_iso()}, **(extra or {})))


def _write_lines(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln.replace("\n", " ") + "\n")


def _read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f]


def _tokenize(T, inp, out, log):
    _sh(f"perl {T.tokenizer} -l en -q -threads 1", log, stdin_path=inp, stdout_path=out)


def _detokenize(T, inp, out, log):
    _sh(f"perl {T.detokenizer} -l en -q", log, stdin_path=inp, stdout_path=out)


# ----------------------------------------------------------------------------- building blocks
def build_lm(T, work, texts, order, log, key):
    work = Path(work)
    if _task_done(work, key):
        return work / "lm.blm"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    _write_lines(work / "lm.txt", texts)
    _tokenize(T, work / "lm.txt", work / "lm.tok", log)
    _sh(f"{T.lmplz} -o {order} --discount_fallback -S 20% -T {work}", log, stdin_path=work / "lm.tok", stdout_path=work / "lm.arpa")
    _sh(f"{T.build_binary} {work / 'lm.arpa'} {work / 'lm.blm'}", log)
    (work / "lm.arpa").unlink()
    _task_mark(work, ["lm.blm"], key)
    return work / "lm.blm"


def train_system(T, work, src_lines, tgt_lines, sl, tl, lm_path, mc, log, key):
    work = Path(work)
    if _task_done(work, key):
        return work
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    _write_lines(work / f"corpus.{sl}", src_lines)
    _write_lines(work / f"corpus.{tl}", tgt_lines)
    _tokenize(T, work / f"corpus.{sl}", work / f"corpus.tok.{sl}", log)
    _tokenize(T, work / f"corpus.{tl}", work / f"corpus.tok.{tl}", log)
    _sh(f"perl {T.clean} {work / 'corpus.tok'} {sl} {tl} {work / 'corpus.clean'} 1 {mc['max_sentence_tokens']}", log)
    _sh(f"perl {T.train_model} -root-dir {work / 'train'} -corpus {work / 'corpus.clean'} -f {sl} -e {tl} "
        f"-alignment grow-diag-final-and -reordering msd-bidirectional-fe -lm 0:{mc['lm_order']}:{Path(lm_path).resolve()}:8 "
        f"-external-bin-dir {T.mgiza_dir} -mgiza -mgiza-cpus {mc['mgiza_cpus']} -cores {mc['cores']} -sort-buffer-size 1G", log)
    ini = work / "train" / "model" / "moses.ini"
    if not ini.exists():
        raise RuntimeError(f"moses.ini tidak terbentuk untuk {sl}->{tl}")
    if mc.get("cleanup_intermediate", True):
        for sub in ("corpus", f"giza.{sl}-{tl}", f"giza.{tl}-{sl}"):
            shutil.rmtree(work / "train" / sub, ignore_errors=True)
        for f in work.glob("corpus*"):
            f.unlink()
    files = [str(p.relative_to(work)) for p in (work / "train" / "model").rglob("*") if p.is_file()]
    _task_mark(work, files, key, {"lm_path": str(Path(lm_path).resolve())})
    return work


def _local_ini(sys_dir, unit_dir_now):
    """moses.ini berisi path absolut; sesuaikan bila folder proyek dipulihkan di lokasi lain."""
    meta = read_json(Path(sys_dir) / "_DONE.json")
    ini = (Path(sys_dir) / "train" / "model" / "moses.ini").read_text()
    old_work = meta["work_dir"]
    if old_work != str(sys_dir):
        old_unit = old_work[: old_work.rfind("/systems/")]
        ini = ini.replace(old_unit, str(unit_dir_now))
    out = Path(sys_dir) / "moses.local.ini"
    out.write_text(ini)
    return out


def decode(T, sys_dir, unit_dir, lines, work, mc, log, key):
    work = Path(work)
    if _task_done(work, key):
        return _read_lines(work / "out.txt")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    _write_lines(work / "in.txt", lines)
    _tokenize(T, work / "in.txt", work / "in.tok", log)
    ini = _local_ini(sys_dir, unit_dir)
    _sh(f"{T.moses} -f {ini} -threads {mc['cores']} -v 0", log, stdin_path=work / "in.tok", stdout_path=work / "out.tok")
    _detokenize(T, work / "out.tok", work / "out.txt", log)
    out = _read_lines(work / "out.txt")
    if len(out) != len(lines):
        raise RuntimeError(f"jumlah baris keluaran Moses {len(out)} != input {len(lines)} ({work.name})")
    _task_mark(work, ["out.txt"], key)
    return out


# ----------------------------------------------------------------------------- step body
def run_moses_step(ctx, splits_dir, persistent_tools, local_tools):
    cfg, mc = ctx.cfg, ctx.cfg["moses"]
    log = ctx.path("moses_tools.log")
    T = ensure_moses(cfg, persistent_tools, local_tools, log)
    units = [ctx.unit(f"moses_r{k}", {"model": "moses", "rotation": k}) for k in (1, 2, 3)]
    for u in units:
        if u.is_done():
            LOG.info("  ✔ %s sudah selesai (dilewati)", u.id)
            ctx.add_output(f"units/{u.id}/predictions.csv")
            ctx.add_output(f"units/{u.id}/pivot_stage1_predictions.csv")
            continue
        k = u.params["rotation"]
        u.start()
        ulog = u.dir / "moses.log"
        split = pd.read_csv(Path(splits_dir) / f"split_r{k}.csv", dtype=str, keep_default_na=False)
        master = pd.read_csv(Path(splits_dir) / "master_for_splits.csv", dtype=str, keep_default_na=False)
        tr = master[master["utt_id"].isin(split.loc[split["split"] == "train", "utt_id"])]
        test = pd.read_csv(Path(splits_dir) / f"test_r{k}.csv", dtype=str, keep_default_na=False)
        dkey = stable_hash(tr["utt_id"].tolist())
        # LM per bahasa target (sisi target seluruh data training) — sama untuk direct & pivot
        lms = {}
        for t in DIALECTS:
            texts = [r["teks_dialek"] if r["dialek"] == t else r[tgt_col(t)] for _, r in tr.iterrows()]
            lms[t] = build_lm(T, u.dir / "lm" / t, texts, mc["lm_order"], ulog, dkey)
            ctx.check_time()
        lms["ind"] = build_lm(T, u.dir / "lm" / "ind", tr["teks_indonesia"].tolist(), mc["lm_order"], ulog, dkey)
        systems = {}
        for s in DIALECTS:
            rs = tr[tr["dialek"] == s]
            for t in DIALECTS:
                if t == s:
                    continue
                systems[(s, t)] = train_system(T, u.dir / "systems" / f"{s}-{t}", rs["teks_dialek"].tolist(),
                                               rs[tgt_col(t)].tolist(), s, t, lms[t], mc, ulog, dkey)
                ctx.check_time()
            systems[(s, "ind")] = train_system(T, u.dir / "systems" / f"{s}-ind", rs["teks_dialek"].tolist(),
                                               rs["teks_indonesia"].tolist(), s, "ind", lms["ind"], mc, ulog, dkey)
            ctx.check_time()
        for t in DIALECTS:
            src = tr["teks_indonesia"].tolist()
            tgt = [r["teks_dialek"] if r["dialek"] == t else r[tgt_col(t)] for _, r in tr.iterrows()]
            systems[("ind", t)] = train_system(T, u.dir / "systems" / f"ind-{t}", src, tgt, "ind", t, lms[t], mc, ulog, dkey)
            ctx.check_time()
        # decoding
        direct, p1, p2 = {}, {}, {}
        for s in DIALECTS:
            ts = test[test["dialek"] == s]
            lines = ts["teks_dialek"].tolist()
            for t in DIALECTS:
                if t == s:
                    continue
                out = decode(T, systems[(s, t)], u.dir, lines, u.dir / "decode" / f"direct_{s}-{t}", mc, ulog, dkey)
                direct.update({f"{uid}|{s}>{t}": h for uid, h in zip(ts["utt_id"], out)})
                ctx.check_time()
            out1 = decode(T, systems[(s, "ind")], u.dir, lines, u.dir / "decode" / f"pivot1_{s}-ind", mc, ulog, dkey)
            p1.update({f"{uid}|{s}>ind": h for uid, h in zip(ts["utt_id"], out1)})
            for t in DIALECTS:
                if t == s:
                    continue
                out2 = decode(T, systems[("ind", t)], u.dir, out1, u.dir / "decode" / f"pivot2_{s}-ind-{t}", mc, ulog, dkey)
                p2.update({f"{uid}|{s}>{t}": h for uid, h in zip(ts["utt_id"], out2)})
                ctx.check_time()
        rows = []
        for r in test_directions(test).itertuples():
            base = {"key": r.key, "utt_id": r.utt_id, "group": r.group, "fold": r.fold, "src": r.src, "tgt": r.tgt,
                    "ref": r.ref, "src_text": r.src_text, "ind_ref": r.ind_ref}
            rows.append(dict(base, mode="direct", hyp=direct[r.key], pivot_ind_hyp=""))
            rows.append(dict(base, mode="pivot", hyp=p2[r.key], pivot_ind_hyp=p1[f"{r.utt_id}|{r.src}>ind"]))
        atomic_write_csv(pd.DataFrame(rows), u.dir / "predictions.csv")
        st1 = pd.DataFrame([{"utt_id": k2.split("|")[0], "src": k2.split("|")[1].split(">")[0], "hyp_ind": v} for k2, v in p1.items()])
        atomic_write_csv(st1.sort_values("utt_id"), u.dir / "pivot_stage1_predictions.csv")
        u.done(["predictions.csv", "pivot_stage1_predictions.csv"], {"n_systems": len(systems), "tuning": "none"})
        ctx.add_output(f"units/{u.id}/predictions.csv")
        ctx.add_output(f"units/{u.id}/pivot_stage1_predictions.csv")
    return ctx.unit_status(units)