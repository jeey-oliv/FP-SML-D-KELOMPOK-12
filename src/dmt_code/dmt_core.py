# ═════════ MODUL dmt_core.py — Inti checkpoint: penulisan atomik, checksum, status tahap/unit, checkpoint training 2-slot, JSONL, snapshot ═════════
"""dmt_core — sistem checkpoint, status, validasi integritas, dan resume.

Dipakai oleh seluruh tahap pipeline "Direct vs Indonesian-Pivot MT pada Enam Dialek Jawa".
Tidak bergantung pada torch/transformers sehingga bisa diuji tanpa GPU.

Prinsip:
  * Setiap tahap (step) punya folder sendiri berisi _STEP.json (sumber kebenaran status).
  * Status: NOT_STARTED, RUNNING, COMPLETED, FAILED, INTERRUPTED, BLOCKED.
  * Tahap dianggap selesai HANYA jika: status COMPLETED, fingerprint (parameter + input +
    hasil tahap prasyarat) sama, dan semua output lolos verifikasi ukuran + checksum.
  * Semua tulisan memakai file sementara -> fsync -> os.replace (atomik pada filesystem yang sama).
  * Tahap panjang dipecah menjadi unit (mis. model x fold x seed) yang punya _UNIT.json sendiri.
"""
from __future__ import annotations

import os
import io
import sys
import json
import time
import uuid
import glob
import shutil
import signal
import socket
import hashlib
import logging
import tarfile
import traceback
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

STATUSES = ("NOT_STARTED", "RUNNING", "COMPLETED", "FAILED", "INTERRUPTED", "BLOCKED")
LOG = logging.getLogger("dmt")


# ----------------------------------------------------------------------------- errors
class TimeBudgetExceeded(RuntimeError):
    """Batas waktu sesi hampir habis / ada permintaan berhenti. Progres sudah disimpan."""


class StepBlocked(RuntimeError):
    """Tahap tidak boleh dijalankan (gerbang validitas, data belum ada, tidak ada GPU, ...)."""


class DependencyNotMet(RuntimeError):
    pass


# ----------------------------------------------------------------------------- utils
def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _fsync_dir(d) -> None:
    try:
        fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass  # beberapa FS (FUSE/Drive) tidak mendukung fsync direktori


def _tmp_name(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}")


def atomic_write_bytes(path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_name(path)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if tmp.stat().st_size != len(data):
            raise IOError(f"Ukuran file sementara tidak cocok untuk {path}")
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def atomic_write_text(path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def json_dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, default=str)


def atomic_write_json(path, obj) -> None:
    atomic_write_text(path, json_dumps(obj))


def atomic_write_csv(df, path, **kw) -> None:
    """Tulis DataFrame ke CSV secara atomik dan deterministik (UTF-8, tanpa index)."""
    kw.setdefault("index", False)
    buf = io.StringIO()
    df.to_csv(buf, lineterminator="\n", **kw)
    atomic_write_text(path, buf.getvalue())


def atomic_copy(src, dst) -> None:
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_name(dst)
    try:
        shutil.copyfile(src, tmp)
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        if tmp.stat().st_size != src.stat().st_size:
            raise IOError(f"Salinan tidak lengkap: {src} -> {dst}")
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, IsADirectoryError):
        return default


def stable_hash(obj) -> str:
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def file_digest(path, full_max_mb: float = 256) -> dict:
    """Checksum file. File <= full_max_mb di-hash penuh (sha256); file lebih besar memakai
    'fast' hash (ukuran + 8 MB awal + 8 MB akhir) agar validasi bobot model tetap cepat."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256()
    if size <= full_max_mb * 2 ** 20:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(4 * 2 ** 20), b""):
                h.update(chunk)
        mode = "sha256"
    else:
        blk = 8 * 2 ** 20
        with open(path, "rb") as f:
            h.update(f.read(blk))
            f.seek(max(0, size - blk))
            h.update(f.read(blk))
        h.update(str(size).encode())
        mode = "fast"
    return {"size": size, "hash": h.hexdigest(), "mode": mode}


def _expand(base: Path, rel: str):
    p = base / rel
    if p.is_dir():
        out = []
        for q in sorted(p.rglob("*")):
            if q.is_file() and not q.name.startswith(".") and q.name != "_COMPLETE.json":
                out.append(str(q.relative_to(base)))
        return out
    return [rel]


def build_manifest(base, relpaths, full_max_mb: float = 256) -> dict:
    base = Path(base)
    man = {}
    for rel in relpaths:
        for r in _expand(base, str(rel)):
            man[r.replace(os.sep, "/")] = file_digest(base / r, full_max_mb)
    return man


def verify_manifest(base, manifest: dict, deep: bool = True, full_max_mb: float = 256):
    """Kembalikan (ok, daftar_masalah)."""
    base = Path(base)
    problems = []
    for rel, meta in (manifest or {}).items():
        p = base / rel
        if not p.is_file():
            problems.append(f"hilang: {rel}")
            continue
        size = p.stat().st_size
        if size != meta.get("size"):
            problems.append(f"ukuran berubah: {rel} ({size} != {meta.get('size')})")
            continue
        if deep:
            d = file_digest(p, full_max_mb)
            if d["hash"] != meta.get("hash"):
                problems.append(f"checksum berbeda: {rel}")
    return (len(problems) == 0, problems)


def manifest_digest(manifest: dict, keys=None) -> str:
    keys = sorted(manifest) if keys is None else sorted(k for k in keys if k in manifest)
    return stable_hash({k: manifest[k]["hash"] for k in keys})


def human_bytes(n) -> str:
    n = float(n)
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


# ----------------------------------------------------------------------------- logging
def setup_logging(log_dir, session_id: str, level=logging.INFO) -> logging.Logger:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dmt")
    logger.setLevel(level)
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    fmt = logging.Formatter(f"%(asctime)s [{session_id}] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(sh)
    fh = logging.FileHandler(log_dir / "execution_log.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    eh = logging.FileHandler(log_dir / "error_log.log", encoding="utf-8")
    eh.setLevel(logging.ERROR)
    eh.setFormatter(fmt)
    logger.addHandler(eh)
    logger.propagate = False
    return logger


class EventLog:
    """Log kejadian terstruktur (JSON Lines, append-only)."""

    def __init__(self, path, session_id):
        self.path = Path(path)
        self.session_id = session_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: str, **fields):
        rec = {"time": now_iso(), "session": self.session_id, "event": event}
        rec.update(fields)
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:  # log tidak boleh menghentikan pipeline
            LOG.warning("Gagal menulis event log: %s", e)


# ----------------------------------------------------------------------------- JSONL store
class JsonlStore:
    """Penyimpanan prediksi bertahap. Baris terakhir yang terpotong (karena runtime mati
    saat menulis) dibuang otomatis saat dimuat; baris yang lengkap tidak pernah ditimpa."""

    def __init__(self, path, key_field="key"):
        self.path = Path(path)
        self.key_field = key_field
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self):
        recs = []
        if not self.path.exists():
            return recs
        with open(self.path, "rb") as f:
            data = f.read()
        good_end = 0
        pos = 0
        bad_mid = 0
        while pos < len(data):
            nl = data.find(b"\n", pos)
            if nl == -1:  # baris terakhir tanpa newline -> terpotong
                break
            line = data[pos:nl]
            try:
                recs.append(json.loads(line.decode("utf-8")))
                good_end = nl + 1
            except Exception:
                bad_mid += 1
                good_end = nl + 1  # lewati baris rusak di tengah (seharusnya tidak terjadi)
            pos = nl + 1
        if good_end < len(data):
            LOG.warning("JSONL %s: membuang %d byte baris terakhir yang terpotong.", self.path.name, len(data) - good_end)
            with open(self.path, "rb+") as f:
                f.truncate(good_end)
                f.flush()
                os.fsync(f.fileno())
        if bad_mid:
            LOG.warning("JSONL %s: %d baris rusak dilewati.", self.path.name, bad_mid)
        # deduplikasi: rekaman pertama untuk tiap key yang dipakai
        seen, out = set(), []
        for r in recs:
            k = r.get(self.key_field)
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
        return out

    def keys(self):
        return {r.get(self.key_field) for r in self.load()}

    def append_many(self, records):
        if not records:
            return
        payload = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())


# ----------------------------------------------------------------------------- train state store
class TrainStateStore:
    """Checkpoint training dengan dua slot (latest, prev).

    save(): tulis ke tmp_* -> tulis _COMPLETE.json (manifest) terakhir -> geser latest->prev ->
    rename tmp->latest. Checkpoint tanpa _COMPLETE.json yang valid tidak pernah dipakai.
    load_latest_valid(): pilih checkpoint valid dengan global_step terbesar; checkpoint rusak
    diganti nama menjadi corrupt_* (tidak dihapus) lalu kandidat berikutnya dicoba.
    """

    def __init__(self, base_dir, keep_previous=True, full_max_mb=64):
        self.base = Path(base_dir)
        self.keep_previous = keep_previous
        self.full_max_mb = full_max_mb
        self.base.mkdir(parents=True, exist_ok=True)

    def save(self, marker: dict, writer) -> Path:
        tmp = self.base / f"tmp_{int(time.time()*1000)}_{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        writer(tmp)
        files = [str(p.relative_to(tmp)) for p in sorted(tmp.rglob("*")) if p.is_file()]
        man = build_manifest(tmp, files, self.full_max_mb)
        atomic_write_json(tmp / "_COMPLETE.json", {"marker": marker, "manifest": man, "saved_at": now_iso()})
        _fsync_dir(tmp)
        latest, prev = self.base / "latest", self.base / "prev"
        if latest.exists():
            if prev.exists():
                shutil.rmtree(prev)
            os.replace(latest, prev)
        os.replace(tmp, latest)
        _fsync_dir(self.base)
        if not self.keep_previous and prev.exists():
            shutil.rmtree(prev)
        for stray in self.base.glob("tmp_*"):  # sisa penulisan yang gagal
            if not (stray / "_COMPLETE.json").exists():
                shutil.rmtree(stray, ignore_errors=True)
        return latest

    def candidates(self):
        out = []
        for d in [self.base / "latest", self.base / "prev"] + sorted(self.base.glob("tmp_*")):
            meta = read_json(d / "_COMPLETE.json")
            if d.is_dir() and isinstance(meta, dict) and "marker" in meta:
                out.append((d, meta))
        out.sort(key=lambda x: (x[1]["marker"].get("global_step", -1), x[1].get("saved_at", "")), reverse=True)
        return out

    def load_latest_valid(self, deep=True):
        for d, meta in self.candidates():
            ok, probs = verify_manifest(d, meta["manifest"], deep=deep, full_max_mb=self.full_max_mb)
            if ok:
                return d, meta["marker"]
            bad = self.base / f"corrupt_{d.name}_{int(time.time())}"
            LOG.error("Checkpoint training rusak (%s): %s -> dipindah ke %s", d.name, probs[:3], bad.name)
            try:
                os.replace(d, bad)
            except Exception:
                pass
        return None, None

    def clear(self):
        for d in list(self.base.glob("*")):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)


# ----------------------------------------------------------------------------- cached artifact
def cached_artifact(path, fingerprint: str, builder, saver, loader):
    """Artefak antara yang mahal (mis. hasil tokenisasi). Dibangun ulang jika fingerprint beda
    atau file rusak."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)       # ctx.path("shared") hanya membuat folder induknya
    meta_p = path.with_name(path.name + ".meta.json")
    meta = read_json(meta_p)
    if meta and meta.get("fingerprint") == fingerprint and path.exists():
        ok, _ = verify_manifest(path.parent, {path.name: meta["digest"]}, deep=True)
        if ok:
            return loader(path)
        LOG.warning("Artefak cache %s rusak, dibangun ulang.", path.name)
    obj = builder()
    tmp = _tmp_name(path)
    saver(obj, tmp)
    os.replace(tmp, path)
    atomic_write_json(meta_p, {"fingerprint": fingerprint, "digest": file_digest(path), "created": now_iso()})
    return obj


# ----------------------------------------------------------------------------- step spec
class StepSpec:
    def __init__(self, name, func, deps=(), soft_deps=(), config_keys=(), version="1",
                 requires_gpu=False, input_files=None, description=""):
        self.name = name
        self.func = func
        self.deps = list(deps)
        self.soft_deps = list(soft_deps)
        self.config_keys = list(config_keys)
        self.version = str(version)
        self.requires_gpu = requires_gpu
        self.input_files = input_files  # callable -> list[Path]
        self.description = description


class Unit:
    """Sub-pekerjaan dalam satu tahap (mis. nllb fold 2 seed 123)."""

    def __init__(self, ctx, unit_id: str, params: dict):
        self.ctx = ctx
        self.id = unit_id
        self.params = params
        self.dir = ctx.dir / "units" / unit_id
        self.fp = stable_hash({"step_fp": ctx.fingerprint, "unit": unit_id, "params": params})
        self.rec_path = self.dir / "_UNIT.json"

    def record(self):
        rec = read_json(self.rec_path)
        return rec if isinstance(rec, dict) else read_json(self.dir / "_UNIT.json.bak")

    def is_done(self, deep=True):
        rec = self.record()
        if not rec or rec.get("status") != "COMPLETED":
            return False
        if rec.get("fingerprint") != self.fp:
            return False
        ok, probs = verify_manifest(self.dir, rec.get("outputs", {}), deep=deep,
                                    full_max_mb=self.ctx.pipe.full_max_mb)
        if not ok:
            LOG.warning("Unit %s/%s tidak valid: %s", self.ctx.name, self.id, probs[:3])
        return ok

    def _write(self, rec):
        atomic_write_json(self.rec_path, rec)
        atomic_write_json(self.dir / "_UNIT.json.bak", rec)

    def start(self):
        rec = self.record()
        if rec and rec.get("fingerprint") not in (None, self.fp) and self.dir.exists():
            # parameter berubah: hasil lama diarsipkan, tidak ditimpa
            arch = self.ctx.dir / "archive" / f"{self.id}__{str(rec.get('fingerprint'))[:10]}__{int(time.time())}"
            arch.parent.mkdir(parents=True, exist_ok=True)
            LOG.warning("Unit %s: fingerprint berubah -> hasil lama diarsipkan ke %s", self.id, arch)
            shutil.move(str(self.dir), str(arch))
            rec = None
        self.dir.mkdir(parents=True, exist_ok=True)
        new = {"unit": self.id, "step": self.ctx.name, "status": "RUNNING", "fingerprint": self.fp,
               "params": self.params, "session": self.ctx.pipe.session_id,
               "started_at": now_iso(), "attempts": (rec or {}).get("attempts", 0) + 1,
               "first_started_at": (rec or {}).get("first_started_at", now_iso())}
        self._write(new)
        self.ctx.pipe.event("unit_start", step=self.ctx.name, unit=self.id, attempt=new["attempts"])
        return new

    def done(self, outputs, summary=None):
        man = build_manifest(self.dir, outputs, self.ctx.pipe.full_max_mb)
        ok, probs = verify_manifest(self.dir, man, deep=True, full_max_mb=self.ctx.pipe.full_max_mb)
        if not ok:
            raise IOError(f"Verifikasi output unit {self.id} gagal: {probs}")
        rec = self.record() or {}
        rec.update({"status": "COMPLETED", "fingerprint": self.fp, "finished_at": now_iso(),
                    "outputs": man, "summary": summary or {}, "session": self.ctx.pipe.session_id})
        self._write(rec)
        self.ctx.pipe.event("unit_done", step=self.ctx.name, unit=self.id)
        LOG.info("  ✔ unit %s selesai", self.id)

    def mark(self, status, **extra):
        rec = self.record() or {"unit": self.id, "fingerprint": self.fp}
        rec.update({"status": status, "updated_at": now_iso()}, **extra)
        self._write(rec)


class StepContext:
    def __init__(self, pipe, name, fingerprint):
        self.pipe = pipe
        self.name = name
        self.fingerprint = fingerprint
        self.dir = pipe.step_dir(name)
        self.cfg = pipe.cfg
        self._outputs = OrderedDict()

    def path(self, *parts) -> Path:
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def add_output(self, rel, in_digest=True):
        rel = str(Path(rel).relative_to(self.dir)) if Path(rel).is_absolute() else str(rel)
        self._outputs[rel.replace(os.sep, "/")] = in_digest

    def dep_dir(self, step) -> Path:
        return self.pipe.step_dir(step)

    def check_time(self, margin_minutes=None):
        self.pipe.check_time(margin_minutes)

    def unit(self, unit_id, params) -> Unit:
        return Unit(self, unit_id, params)

    def unit_status(self, units):
        return {"done": sum(u.is_done(deep=False) for u in units), "total": len(units)}


# ----------------------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, cfg: dict, root, platform="local", session_id=None, deadline=None,
                 has_gpu=False, on_interrupt=None):
        self.cfg = cfg
        self.root = Path(root)
        self.platform = platform
        self.session_id = session_id or uuid.uuid4().hex[:10]
        self.deadline = deadline
        self.has_gpu = has_gpu
        self.on_interrupt = on_interrupt
        self.steps = OrderedDict()
        self.stop_requested = False
        self.full_max_mb = float(cfg.get("checkpoint", {}).get("full_hash_max_mb", 256))
        self.margin_s = 60 * float(cfg.get("runtime", {}).get("safety_margin_minutes", 20))
        for d in ["checkpoints", "logs", "outputs", "config", "input", "state"]:
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.event = EventLog(self.root / "logs" / "events.jsonl", self.session_id)
        self._fp_cache = {}
        self._install_signal_handler()

    # ---- infra
    def _install_signal_handler(self):
        def _handler(signum, frame):
            self.stop_requested = True
            LOG.warning("Sinyal %s diterima: pipeline akan menyimpan checkpoint dan berhenti.", signum)
        try:
            signal.signal(signal.SIGTERM, _handler)
        except Exception:
            pass  # bukan main thread

    def step_dir(self, name) -> Path:
        return self.root / "checkpoints" / name

    def register(self, name, func, **kw):
        self.steps[name] = StepSpec(name, func, **kw)

    def cfg_subset(self, keys):
        out = {}
        for k in keys:
            cur = self.cfg
            for part in k.split("."):
                cur = cur.get(part) if isinstance(cur, dict) else None
            out[k] = cur
        return out

    def seconds_left(self):
        return None if self.deadline is None else self.deadline - time.time()

    def check_time(self, margin_minutes=None):
        margin = self.margin_s if margin_minutes is None else 60 * margin_minutes
        if self.stop_requested:
            raise TimeBudgetExceeded("Permintaan berhenti (SIGTERM/manual).")
        if self.deadline is not None and time.time() > self.deadline - margin:
            raise TimeBudgetExceeded(
                f"Sisa waktu sesi < {margin/60:.0f} menit. Progres disimpan; jalankan ulang notebook untuk melanjutkan.")

    # ---- records
    def record_path(self, name):
        return self.step_dir(name) / "_STEP.json"

    def read_record(self, name):
        rec = read_json(self.record_path(name))
        if not isinstance(rec, dict) or "status" not in rec:
            rec = read_json(self.step_dir(name) / "_STEP.json.bak")
            if isinstance(rec, dict) and "status" in rec:
                LOG.warning("_STEP.json %s rusak/hilang; memakai cadangan .bak", name)
            else:
                rec = None
        return rec

    def write_record(self, name, rec):
        # dua salinan identik: jika satu rusak, yang lain dipakai
        p = self.record_path(name)
        atomic_write_json(p, rec)
        atomic_write_json(p.with_name("_STEP.json.bak"), rec)

    # ---- fingerprint
    def _input_digests(self, spec):
        if not spec.input_files:
            return {}
        out = {}
        for p in spec.input_files():
            p = Path(p)
            key = str(p.relative_to(self.root)) if str(p).startswith(str(self.root)) else str(p)
            out[key] = file_digest(p, 1e9)["hash"] if p.exists() else None
        return out

    def dep_digest(self, name):
        ok, _ = self.validate_completed(name, deep=False)
        if not ok:
            return None
        return self.read_record(name).get("outputs_digest")

    def compute_fingerprint(self, name):
        if name in self._fp_cache:
            return self._fp_cache[name]
        spec = self.steps[name]
        parts = {
            "step": name, "version": spec.version,
            "config": self.cfg_subset(spec.config_keys),
            "deps": {d: self.dep_digest(d) for d in spec.deps},
            "soft_deps": {d: self.dep_digest(d) for d in spec.soft_deps},
            "inputs": self._input_digests(spec),
        }
        res = (stable_hash(parts), parts)
        self._fp_cache[name] = res
        return res

    def validate_completed(self, name, deep=True):
        rec = self.read_record(name)
        if not rec:
            return False, "NOT_STARTED"
        if rec.get("status") != "COMPLETED":
            return False, rec.get("status")
        fp, parts = self.compute_fingerprint(name)
        if rec.get("fingerprint") != fp:
            old = rec.get("fingerprint_parts", {})
            changed = [k for k in ("version", "config", "deps", "soft_deps", "inputs") if old.get(k) != parts.get(k)]
            detail = []
            if "config" in changed:
                detail += [k for k in parts["config"] if old.get("config", {}).get(k) != parts["config"][k]]
            if "inputs" in changed:
                detail += [k for k in parts["inputs"] if old.get("inputs", {}).get(k) != parts["inputs"][k]]
            if "deps" in changed:
                detail += [f"hasil {d} berubah/belum valid" for d in parts["deps"] if old.get("deps", {}).get(d) != parts["deps"][d]]
            return False, "STALE: " + ", ".join(changed) + (f" ({'; '.join(map(str, detail))})" if detail else "")
        ok, probs = verify_manifest(self.step_dir(name), rec.get("outputs", {}), deep=deep, full_max_mb=self.full_max_mb)
        if not ok:
            return False, "OUTPUT RUSAK/HILANG: " + "; ".join(probs[:5])
        return True, "COMPLETED"

    def effective_status(self, name):
        rec = self.read_record(name)
        if not rec:
            return "NOT_STARTED", ""
        st = rec.get("status")
        if st == "RUNNING" and rec.get("session") != self.session_id:
            return "INTERRUPTED", "sesi sebelumnya berhenti saat tahap berjalan"
        if st == "COMPLETED":
            ok, why = self.validate_completed(name, deep=False)
            return ("COMPLETED", "") if ok else ("STALE", why)
        return st, rec.get("reason") or rec.get("error", "")

    # ---- running
    def _archive_toplevel(self, name, old_fp):
        d = self.step_dir(name)
        arch = d / "archive" / f"step__{str(old_fp)[:10]}__{int(time.time())}"
        moved = 0
        for p in d.iterdir():
            if p.name in ("units", "archive", "shared", "_STEP.json", "_STEP.json.bak") or p.name.startswith("."):
                continue
            arch.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(arch / p.name))
            moved += 1
        if moved:
            LOG.info("  hasil lama tahap %s diarsipkan ke %s", name, arch.relative_to(self.root))

    def run_step(self, name, force=False):
        self._fp_cache.clear()
        spec = self.steps[name]
        run_only = self.cfg.get("runtime", {}).get("run_only")
        if run_only and name not in run_only:
            LOG.info("⏭  %s dilewati (tidak ada di runtime.run_only)", name)
            return "SKIPPED_BY_CONFIG"
        missing = [d for d in spec.deps if not self.validate_completed(d, deep=False)[0]]
        prev = self.read_record(name)
        if missing:
            reason = "menunggu tahap prasyarat: " + ", ".join(missing)
            if not prev or prev.get("status") != "COMPLETED" or not self.validate_completed(name, deep=False)[0]:
                rec = dict(prev or {}, step=name, status="BLOCKED", reason=reason, updated_at=now_iso())
                self.write_record(name, rec)
            LOG.warning("⛔ %s BLOCKED: %s", name, reason)
            self.write_status_summary()
            return "BLOCKED"
        ok, why = self.validate_completed(name, deep=True)
        if ok and not force:
            LOG.info("✔  %s sudah COMPLETED dan valid -> dilewati", name)
            return "COMPLETED"
        if spec.requires_gpu and not self.has_gpu and not self.cfg.get("runtime", {}).get("allow_cpu_for_gpu_steps", False):
            reason = "membutuhkan GPU; sesi ini tanpa GPU (ubah runtime.allow_cpu_for_gpu_steps untuk memaksa CPU)"
            rec = dict(prev or {}, step=name, status="BLOCKED", reason=reason, updated_at=now_iso())
            if prev and prev.get("status") == "COMPLETED":
                rec["status"] = "BLOCKED"
            self.write_record(name, rec)
            LOG.warning("⛔ %s BLOCKED: %s", name, reason)
            self.write_status_summary()
            return "BLOCKED"
        fp, parts = self.compute_fingerprint(name)
        if prev and why.startswith("STALE"):
            LOG.warning("↻  %s perlu dijalankan ulang -> %s", name, why)
            self._archive_toplevel(name, prev.get("fingerprint"))
        elif prev and prev.get("status") in ("RUNNING", "INTERRUPTED", "FAILED"):
            LOG.info("↻  %s dilanjutkan (status sebelumnya %s)", name, prev.get("status"))
        elif prev and why.startswith("OUTPUT"):
            LOG.warning("↻  %s: %s -> dijalankan ulang (unit yang valid tetap dipakai)", name, why)
        rec = {"step": name, "status": "RUNNING", "fingerprint": fp, "fingerprint_parts": parts,
               "session": self.session_id, "platform": self.platform, "host": socket.gethostname(),
               "started_at": now_iso(), "attempts": (prev or {}).get("attempts", 0) + 1,
               "description": spec.description}
        self.write_record(name, rec)
        self.event("step_start", step=name, attempt=rec["attempts"])
        LOG.info("▶  %s mulai (percobaan ke-%d)", name, rec["attempts"])
        ctx = StepContext(self, name, fp)
        t0 = time.time()
        try:
            summary = spec.func(ctx) or {}
        except TimeBudgetExceeded as e:
            rec.update(status="INTERRUPTED", reason=str(e), interrupted_at=now_iso())
            self.write_record(name, rec)
            self.event("step_interrupted", step=name, reason=str(e))
            LOG.warning("⏸  %s INTERRUPTED: %s", name, e)
            self.write_status_summary()
            if self.on_interrupt:
                try:
                    self.on_interrupt(self, name)
                except Exception as be:
                    LOG.error("Backup saat interupsi gagal: %s", be)
            raise
        except KeyboardInterrupt:
            rec.update(status="INTERRUPTED", reason="dihentikan manual", interrupted_at=now_iso())
            self.write_record(name, rec)
            self.write_status_summary()
            raise
        except StepBlocked as e:
            rec.update(status="BLOCKED", reason=str(e), updated_at=now_iso())
            self.write_record(name, rec)
            self.event("step_blocked", step=name, reason=str(e))
            LOG.warning("⛔ %s BLOCKED: %s", name, e)
            self.write_status_summary()
            return "BLOCKED"
        except Exception as e:
            tb = traceback.format_exc()
            rec.update(status="FAILED", error=f"{type(e).__name__}: {e}", failed_at=now_iso())
            self.write_record(name, rec)
            self.event("step_failed", step=name, error=str(e))
            LOG.error("✖  %s FAILED: %s\n%s", name, e, tb)
            self.write_status_summary()
            raise
        man = build_manifest(ctx.dir, list(ctx._outputs), self.full_max_mb)
        digest_keys = [k for k in man if any(k == r or k.startswith(r.rstrip("/") + "/") for r, d in ctx._outputs.items() if d)]
        rec.update(status="COMPLETED", finished_at=now_iso(), duration_s=round(time.time() - t0, 1),
                   outputs=man, outputs_digest=manifest_digest(man, digest_keys), summary=summary)
        self.write_record(name, rec)
        self._fp_cache.clear()
        self.event("step_done", step=name, duration_s=rec["duration_s"])
        LOG.info("✅ %s COMPLETED (%.1f s, %d file output)", name, rec["duration_s"], len(man))
        self.write_status_summary()
        return "COMPLETED"

    def resume_pipeline(self, names=None):
        """Jalankan semua tahap secara berurutan; tahap valid dilewati, tahap BLOCKED dicatat,
        berhenti pada FAILED/INTERRUPTED."""
        results = OrderedDict()
        for name in (names or list(self.steps)):
            results[name] = self.run_step(name)
        return results

    def status_table(self):
        rows = []
        for name, spec in self.steps.items():
            st, detail = self.effective_status(name)
            rec = self.read_record(name) or {}
            units_dir = self.step_dir(name) / "units"
            n_units = n_done = 0
            if units_dir.exists():
                for u in units_dir.iterdir():
                    r = read_json(u / "_UNIT.json") or {}
                    n_units += 1
                    n_done += r.get("status") == "COMPLETED"
            rows.append({"step": name, "status": st, "detail": str(detail)[:160],
                         "units": f"{n_done}/{n_units}" if n_units else "",
                         "finished_at": rec.get("finished_at", ""), "duration_s": rec.get("duration_s", ""),
                         "attempts": rec.get("attempts", 0)})
        return rows

    def write_status_summary(self):
        try:
            atomic_write_json(self.root / "state" / "pipeline_status.json",
                              {"updated_at": now_iso(), "session": self.session_id, "steps": self.status_table()})
        except Exception as e:
            LOG.warning("Gagal menulis ringkasan status: %s", e)


# ----------------------------------------------------------------------------- snapshot/backup
SNAPSHOT_EXCLUDE = ["*/train_state/*", "*/archive/*", "*/__pycache__/*", "*.tmp-*", "*/hf_cache/*", "*/tools/*", "*/smoke_test/*"]


def make_snapshot(root, out_tar, exclude=None, include_only=None):
    """Arsip .tar (tanpa kompresi, cepat) berisi folder proyek dengan path relatif."""
    root = Path(root)
    exclude = SNAPSHOT_EXCLUDE if exclude is None else exclude
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_name(out_tar)
    n = 0
    with tarfile.open(tmp, "w") as tar:
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = "/" + str(p.relative_to(root)).replace(os.sep, "/")
            if include_only and not any(Path(rel).match(g) or glob_match(rel, g) for g in include_only):
                continue
            if any(glob_match(rel, g) for g in exclude):
                continue
            tar.add(p, arcname=rel.lstrip("/"))
            n += 1
    os.replace(tmp, out_tar)
    return n


def glob_match(rel, pattern):
    import fnmatch
    return fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, "*/" + pattern.lstrip("*/"))


def restore_snapshot(tar_path, root, overwrite=False):
    """Ekstrak snapshot ke root. Default: hanya file yang belum ada (tidak menimpa progres lokal)."""
    root = Path(root)
    n_new = n_skip = 0
    with tarfile.open(tar_path, "r") as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            name = m.name
            if name.startswith("/") or ".." in Path(name).parts:
                LOG.warning("Lewati anggota tar tidak aman: %s", name)
                continue
            dst = root / name
            if dst.exists() and not overwrite:
                n_skip += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(m)
            tmp = _tmp_name(dst)
            with open(tmp, "wb") as f:
                shutil.copyfileobj(src, f, 16 * 2 ** 20)
                f.flush()
                os.fsync(f.fileno())
            if tmp.stat().st_size != m.size:
                tmp.unlink()
                raise IOError(f"Ekstraksi tidak lengkap: {name}")
            os.replace(tmp, dst)
            n_new += 1
    return n_new, n_skip