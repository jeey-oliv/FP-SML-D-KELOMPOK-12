# ═════════ MODUL dmt_selftest.py — Uji otomatis sistem resume (SIGKILL, korupsi, perubahan input/parameter) ═════════
"""dmt_selftest — uji sistem checkpoint/resume dengan pipeline sintetis yang meniru struktur
pipeline penelitian (tahap data -> unit training+prediksi -> agregasi). Runtime dimatikan
paksa (SIGKILL) di tengah unit training, lalu dijalankan ulang.

Pemakaian:  python dmt_selftest.py --base /path/folder_uji      (menjalankan seluruh skenario)
"""
from __future__ import annotations

import os
import sys
import json
import time
import shutil
import signal
import argparse
import subprocess
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dmt_core as core  # noqa: E402

N_UNITS, N_STEPS, CK_EVERY = 4, 40, 10


def worklog(root, msg):
    with open(Path(root) / "worklog.txt", "a") as f:
        f.write(msg + "\n")
        f.flush()
        os.fsync(f.fileno())


def build_pipeline(root, cfg, deadline=None):
    pipe = core.Pipeline(cfg, root, platform="selftest", deadline=deadline)

    def step_a(ctx):
        worklog(root, "A")
        data = (Path(root) / "input" / "data.txt").read_text()
        nums = [int(x) * cfg["a"]["mult"] for x in data.split()]
        core.atomic_write_json(ctx.path("data.json"), nums)
        ctx.add_output("data.json")

    def step_b(ctx):
        nums = core.read_json(ctx.dep_dir("step_A") / "data.json")
        units = [ctx.unit(f"u{i}", {"i": i, "seed": 100 + i}) for i in range(N_UNITS)]
        for u in units:
            if u.is_done():
                ctx.add_output(f"units/{u.id}/pred.csv")
                continue
            u.start()
            store = core.TrainStateStore(u.dir / "train_state", keep_previous=True)
            ck, marker = store.load_latest_valid()
            if ck is not None:
                w = np.load(ck / "w.npy")
                rng = np.random.default_rng()
                rng.bit_generator.state = json.loads((ck / "rng.json").read_text())
                step = marker["global_step"]
                worklog(root, f"resume {u.id} {step}")
            else:
                w = np.zeros(8)
                rng = np.random.default_rng(u.params["seed"])
                step = 0
            while step < N_STEPS:
                w = w + rng.normal(size=8) * 0.1 + sum(nums) * 1e-3
                step += 1
                worklog(root, f"train {u.id} {step}")
                time.sleep(cfg["b"]["sleep"])
                ctx.check_time(0)
                if step % CK_EVERY == 0:
                    def writer(tmp, w=w, rng=rng, step=step):
                        np.save(tmp / "w.npy", w)
                        worklog(root, f"ckwrite {u.id} {step}")
                        time.sleep(cfg["b"]["sleep"] * 3)
                        (tmp / "rng.json").write_text(json.dumps(rng.bit_generator.state))
                    store.save({"global_step": step}, writer)
            js = core.JsonlStore(u.dir / "pred.jsonl")
            done = js.keys()
            items = [f"x{j}" for j in range(12)]
            todo = [k for k in items if k not in done]
            for c in range(0, len(todo), 4):
                part = todo[c:c + 4]
                worklog(root, f"pred {u.id} {part[0]}")
                time.sleep(cfg["b"]["sleep"])
                js.append_many([{"key": k, "hyp": float(np.round(w.sum() * (1 + int(k[1:])), 6))} for k in part])
                ctx.check_time(0)
            recs = sorted(js.load(), key=lambda r: int(r["key"][1:]))
            core.atomic_write_text(u.dir / "pred.csv", "key,hyp\n" + "".join(f"{r['key']},{r['hyp']}\n" for r in recs))
            u.done(["pred.csv"])
            ctx.add_output(f"units/{u.id}/pred.csv")

    def step_c(ctx):
        worklog(root, "C")
        tot = 0.0
        for p in sorted((ctx.dep_dir("step_B") / "units").glob("u*/pred.csv")):
            tot += sum(float(l.split(",")[1]) for l in p.read_text().splitlines()[1:])
        core.atomic_write_json(ctx.path("result.json"), {"total": round(tot * cfg["c"]["scale"], 6)})
        ctx.add_output("result.json")

    pipe.register("step_A", step_a, input_files=lambda: [Path(root) / "input" / "data.txt"], config_keys=["a"])
    pipe.register("step_B", step_b, deps=["step_A"], config_keys=["b.version"])
    pipe.register("step_C", step_c, deps=["step_B"], config_keys=["c"])
    return pipe


def default_cfg():
    return {"a": {"mult": 2}, "b": {"sleep": 0.03, "version": 1}, "c": {"scale": 1.0},
            "checkpoint": {"full_hash_max_mb": 256}, "runtime": {"safety_margin_minutes": 0}}


def child_main(root, cfg_json, deadline_s):
    cfg = json.loads(cfg_json)
    core.setup_logging(Path(root) / "logs", "child")
    dl = time.time() + deadline_s if deadline_s else None
    pipe = build_pipeline(root, cfg, dl)
    try:
        pipe.resume_pipeline()
    except core.TimeBudgetExceeded:
        sys.exit(3)


def run_child(root, cfg, kill_when=None, deadline_s=0, timeout=120):
    cmd = [sys.executable, __file__, "--child", "--root", str(root), "--cfg", json.dumps(cfg), "--deadline", str(deadline_s)]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while p.poll() is None:
        if kill_when and kill_when(read_log(root)):
            os.kill(p.pid, signal.SIGKILL)
            p.wait()
            return "KILLED"
        if time.time() - t0 > timeout:
            p.kill()
            raise TimeoutError
        time.sleep(0.005)
    return p.returncode


def read_log(root):
    p = Path(root) / "worklog.txt"
    return p.read_text().splitlines() if p.exists() else []


def fresh(base, name):
    root = Path(base) / name
    if root.exists():
        shutil.rmtree(root)
    (root / "input").mkdir(parents=True)
    (root / "input" / "data.txt").write_text("1 2 3 4 5")
    return root


def result(root):
    return core.read_json(Path(root) / "checkpoints" / "step_C" / "result.json")


def statuses(root, cfg):
    pipe = build_pipeline(root, cfg)
    return {r["step"]: r["status"] for r in pipe.status_table()}


def run_all(base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    cfg = default_cfg()
    report = []

    def check(name, cond, detail=""):
        report.append({"skenario": name, "lulus": bool(cond), "detail": detail})
        print(("  LULUS  " if cond else "  GAGAL  ") + name + (f"  [{detail}]" if detail else ""), flush=True)

    # 0. referensi tanpa gangguan
    ref = fresh(base, "ref")
    rc = run_child(ref, cfg)
    REF = result(ref)
    check("0. run referensi selesai", rc == 0 and REF is not None, str(REF))

    # 1. SIGKILL di tengah training unit u1 (setelah checkpoint step 20, sebelum 30)
    r1 = fresh(base, "kill_train")
    rc = run_child(r1, cfg, kill_when=lambda L: "train u1 25" in L)
    log_before = read_log(r1)
    st = statuses(r1, cfg)
    check("1a. runtime dimatikan paksa saat training", rc == "KILLED" and st["step_B"] == "INTERRUPTED", f"status B={st['step_B']}")
    rc = run_child(r1, cfg)
    L = read_log(r1)[len(log_before):]
    check("1b. tahap A yang selesai tidak diulang", "A" not in L)
    check("1c. unit u0 yang selesai tidak diulang", not any(x.startswith(("train u0", "pred u0")) for x in L))
    check("1d. unit u1 lanjut dari checkpoint terakhir (step 20), bukan dari awal",
          "resume u1 20" in L and "train u1 1" not in L and "train u1 21" in L, [x for x in L if x.startswith("resume")])
    check("1e. hasil akhir identik dengan run tanpa gangguan", result(r1) == REF, f"{result(r1)} vs {REF}")

    # 2. SIGKILL saat menulis prediksi (JSONL) + baris terakhir terpotong
    r2 = fresh(base, "kill_pred")
    run_child(r2, cfg, kill_when=lambda L: "pred u2 x4" in L)
    pj = r2 / "checkpoints" / "step_B" / "units" / "u2" / "pred.jsonl"
    with open(pj, "a") as f:
        f.write('{"key": "x99", "hy')  # simulasi penulisan terpotong
    n_before = len(read_log(r2))
    run_child(r2, cfg)
    L = read_log(r2)[n_before:]
    check("2a. prediksi yang sudah tersimpan tidak diulang", "pred u2 x0" not in L and not any(x.startswith("train u2") for x in L), L[:4])
    check("2b. baris JSONL terpotong dibuang, hasil identik", result(r2) == REF and "x99" not in pj.read_text())

    # 2c. SIGKILL tepat saat checkpoint sedang ditulis (file setengah jadi)
    r2c = fresh(base, "kill_during_ckpt_write")
    run_child(r2c, cfg, kill_when=lambda L: "ckwrite u1 30" in L)
    n_before = len(read_log(r2c))
    run_child(r2c, cfg)
    L = read_log(r2c)[n_before:]
    check("2c. mati saat checkpoint step 30 ditulis -> checkpoint setengah jadi diabaikan, lanjut dari step 20",
          "resume u1 20" in L and result(r2c) == REF, [x for x in L if x.startswith("resume")])

    # 3. checkpoint latest rusak -> fallback ke prev
    r3 = fresh(base, "corrupt_ckpt")
    run_child(r3, cfg, kill_when=lambda L: "train u1 35" in L)
    latest = r3 / "checkpoints" / "step_B" / "units" / "u1" / "train_state" / "latest" / "w.npy"
    with open(latest, "r+b") as f:
        f.truncate(10)
    n_before = len(read_log(r3))
    run_child(r3, cfg)
    L = read_log(r3)[n_before:]
    check("3. checkpoint latest rusak -> dipulihkan dari prev (step 20), hasil identik",
          "resume u1 20" in L and result(r3) == REF, [x for x in L if x.startswith("resume")])
    corrupt_kept = list((r3 / "checkpoints" / "step_B" / "units" / "u1" / "train_state").glob("corrupt_*"))
    check("3b. checkpoint rusak tidak dihapus, disimpan sebagai corrupt_*", len(corrupt_kept) >= 1, f"{len(corrupt_kept)} folder corrupt_*")

    # 4. checkpoint hilang -> unit diulang dari awal, unit lain tetap
    r4 = fresh(base, "missing_ckpt")
    run_child(r4, cfg, kill_when=lambda L: "train u2 25" in L)
    shutil.rmtree(r4 / "checkpoints" / "step_B" / "units" / "u2" / "train_state")
    n_before = len(read_log(r4))
    run_child(r4, cfg)
    L = read_log(r4)[n_before:]
    check("4. checkpoint hilang -> hanya unit itu diulang dari awal; hasil identik",
          "train u2 1" in L and not any(x.startswith("train u1") for x in L) and result(r4) == REF)

    # 5. output tahap COMPLETED rusak -> hanya tahap itu diulang
    out = r4 / "checkpoints" / "step_C" / "result.json"
    out.write_text('{"total": 0}')
    n_before = len(read_log(r4))
    run_child(r4, cfg)
    L = read_log(r4)[n_before:]
    check("5. output rusak (checksum) terdeteksi -> hanya step_C diulang", L == ["C"] and result(r4) == REF, L)

    # 6. _STEP.json rusak -> cadangan .bak dipakai
    (r4 / "checkpoints" / "step_A" / "_STEP.json").write_text("{rusak")
    n_before = len(read_log(r4))
    run_child(r4, cfg)
    L = read_log(r4)[n_before:]
    check("6. _STEP.json rusak -> memakai .bak, tidak ada pekerjaan diulang", L == [], L)

    # 6b. _UNIT.json rusak -> cadangan dipakai
    (r4 / "checkpoints" / "step_B" / "units" / "u0" / "_UNIT.json").write_text("")
    n_before = len(read_log(r4))
    run_child(r4, cfg)
    L = read_log(r4)[n_before:]
    check("6b. _UNIT.json rusak -> memakai .bak, unit tidak diulang", L == [], L)

    # 7. parameter tahap akhir berubah -> hanya step_C diulang
    cfg7 = json.loads(json.dumps(cfg))
    cfg7["c"]["scale"] = 2.0
    n_before = len(read_log(r4))
    run_child(r4, cfg7)
    L = read_log(r4)[n_before:]
    check("7. parameter step_C berubah -> hanya step_C diulang", L == ["C"] and abs(result(r4)["total"] - 2 * REF["total"]) < 1e-6, L)

    # 8. file input berubah -> A, B, C diulang; unit lama diarsipkan
    (r4 / "input" / "data.txt").write_text("1 2 3 4 6")
    n_before = len(read_log(r4))
    run_child(r4, cfg7)
    L = read_log(r4)[n_before:]
    arch = list((r4 / "checkpoints" / "step_B" / "archive").glob("u*"))
    check("8. input berubah -> tahap terdampak diulang, hasil lama diarsipkan (tidak ditimpa)",
          L[0] == "A" and "train u0 1" in L and L[-1] == "C" and len(arch) == N_UNITS, f"{len(arch)} unit diarsipkan")

    # 9. input diubah lalu dikembalikan -> perubahan kosmetik tidak memicu ulang tahap hilir
    (r4 / "input" / "data.txt").write_text("1 2 3 4 6")
    n_before = len(read_log(r4))
    run_child(r4, cfg7)
    check("9. run ulang tanpa perubahan -> tidak ada pekerjaan", read_log(r4)[n_before:] == [])

    # 10. batas waktu sesi -> INTERRUPTED tersimpan rapi, lanjut di sesi berikutnya
    r10 = fresh(base, "time_budget")
    rc = run_child(r10, cfg, deadline_s=1.2)
    st = statuses(r10, cfg)
    n_before = len(read_log(r10))
    run_child(r10, cfg)
    L = read_log(r10)[n_before:]
    check("10. batas waktu -> status INTERRUPTED + checkpoint; sesi berikut melanjutkan, hasil identik",
          rc == 3 and st["step_B"] == "INTERRUPTED" and "A" not in L and result(r10) == REF, f"rc={rc}, B={st['step_B']}")

    # 11. snapshot backup -> restore ke folder baru (simulasi sesi Kaggle baru) -> lanjut tanpa ulang
    r11 = fresh(base, "backup_src")
    run_child(r11, cfg, kill_when=lambda L: "train u2 15" in L)
    snap = base / "snap" / "dmt_snapshot_light.tar"
    core.make_snapshot(r11, snap, exclude=["*/archive/*"])
    r11b = Path(base) / "restored"
    if r11b.exists():
        shutil.rmtree(r11b)
    new, _ = core.restore_snapshot(snap, r11b)
    n0 = len(read_log(r11b))
    run_child(r11b, cfg)
    L = read_log(r11b)[n0:]
    check("11. snapshot -> restore di lokasi baru -> lanjut dari checkpoint (u0,u1 tidak diulang)",
          "resume u2 10" in L and not any(x.startswith(("train u0", "train u1")) for x in L) and result(r11b) == REF,
          f"{new} file dipulihkan")
    ok = all(r["lulus"] for r in report)
    core.atomic_write_json(base / "selftest_report.json", {"ok": ok, "time": core.now_iso(), "results": report})
    print(("SEMUA SKENARIO LULUS" if ok else "ADA SKENARIO GAGAL") + f" ({sum(r['lulus'] for r in report)}/{len(report)})")
    return ok, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--root")
    ap.add_argument("--cfg")
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--base")
    a = ap.parse_args()
    if a.child:
        child_main(a.root, a.cfg, a.deadline)
    else:
        ok, _ = run_all(a.base or "/tmp/dmt_selftest")
        sys.exit(0 if ok else 1)