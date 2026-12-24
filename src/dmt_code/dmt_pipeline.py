# ═════════ MODUL dmt_pipeline.py — Definisi & registrasi tahap, backup/restore Kaggle–Colab, laporan akhir ═════════
"""dmt_pipeline — definisi tahap penelitian (urutan blueprint bagian 10), registrasi ke Pipeline,
serta backup/restore lintas platform (Kaggle Dataset, Google Drive, arsip lokal)."""
from __future__ import annotations

import os
import json
import time
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import dmt_core as core
from dmt_core import LOG, Pipeline, StepBlocked, atomic_write_csv, atomic_write_json, atomic_copy, read_json
import dmt_data as D

# ----------------------------------------------------------------------------- environment
def detect_platform(forced="auto"):
    if forced and forced != "auto":
        return forced
    if os.path.isdir("/kaggle/working") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    try:
        import google.colab  # noqa
        return "colab"
    except Exception:
        return "local"


def project_root(cfg, platform):
    p = cfg["paths"]
    if platform == "colab":
        from google.colab import drive
        if not os.path.isdir("/content/drive/MyDrive"):
            drive.mount("/content/drive")
        return Path(p["colab_drive_root"])
    if platform == "kaggle":
        return Path(p["kaggle_working_root"])
    return Path(p["local_root"]).resolve()


def input_search_dirs(cfg, platform, root):
    dirs = list(cfg["paths"].get("extra_input_dirs") or [])
    if platform == "kaggle":
        dirs.append("/kaggle/input")
    if platform == "colab":
        dirs += ["/content", cfg["paths"]["colab_drive_root"] + "/input_upload"]
    dirs.append(str(root / "input"))
    return dirs


def hardware_report(root):
    info = {"python": os.sys.version.split()[0]}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        info["gpus"] = [{"name": torch.cuda.get_device_name(i),
                         "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 2 ** 30, 1),
                         "capability": ".".join(map(str, torch.cuda.get_device_capability(i)))}
                        for i in range(torch.cuda.device_count())]
    except Exception:
        info["cuda"] = False
        info["gpus"] = []
    try:
        mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.split(":")[0] in ("MemTotal", "MemAvailable")}
        info["ram_total_gb"] = round(mem["MemTotal"] / 2 ** 20, 1)
        info["ram_avail_gb"] = round(mem["MemAvailable"] / 2 ** 20, 1)
    except Exception:
        pass
    for label, path in [("disk_project", root), ("disk_tmp", "/tmp")]:
        try:
            du = shutil.disk_usage(path)
            info[label + "_free_gb"] = round(du.free / 2 ** 30, 1)
        except Exception:
            pass
    info["cpu_count"] = os.cpu_count()
    return info


# ----------------------------------------------------------------------------- backup / restore
SNAP_LIGHT = "dmt_snapshot_light.tar"
SNAP_TRAIN = "dmt_snapshot_trainstate.tar"


def _kaggle_creds():
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"]
    try:
        from kaggle_secrets import UserSecretsClient
        s = UserSecretsClient()
        u, k = s.get_secret("KAGGLE_USERNAME"), s.get_secret("KAGGLE_KEY")
        os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = u, k
        return u, k
    except Exception:
        return None, None


def backup_now(pipe, step_name=None, light=False, include_train_state=None):
    """Kaggle: unggah snapshot ke Kaggle Dataset privat (versi baru).
    Colab: tidak perlu (proyek sudah di Drive). Lokal/lainnya: buat arsip di folder backups/."""
    cfg = pipe.cfg["backup"]
    root = pipe.root
    stage = Path(cfg.get("staging_dir") or "/tmp/dmt_backup_stage")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    n = core.make_snapshot(root, stage / SNAP_LIGHT)
    files = [SNAP_LIGHT]
    if include_train_state is None:
        include_train_state = (not light) and cfg.get("include_train_state_on_interrupt", True)
    if include_train_state:
        ts = [str(p.relative_to(root)) for p in root.glob("checkpoints/*/units/*/train_state/latest") if p.is_dir()]
        if ts:
            core.make_snapshot(root, stage / SNAP_TRAIN, exclude=["*/archive/*"],
                               include_only=[f"/{t}/*" for t in ts])
            files.append(SNAP_TRAIN)
    meta = {"created_at": core.now_iso(), "session": pipe.session_id, "platform": pipe.platform, "files": files,
            "n_files_light": n, "trigger": step_name, "status": pipe.status_table()}
    atomic_write_json(stage / "BACKUP_MANIFEST.json", meta)
    if pipe.platform == "kaggle":
        user, key = _kaggle_creds()
        if not user:
            LOG.error("Backup Kaggle GAGAL: Secrets KAGGLE_USERNAME/KAGGLE_KEY belum diatur (Add-ons > Secrets). "
                      "Sebagai cadangan, simpan versi notebook (Save Version) agar /kaggle/working ikut tersimpan.")
            return False
        slug = cfg["kaggle_dataset_slug"]
        atomic_write_json(stage / "dataset-metadata.json", {"title": cfg.get("kaggle_dataset_title", slug), "id": f"{user}/{slug}",
                                                            "licenses": [{"name": "other"}]})
        exists = subprocess.run(["kaggle", "datasets", "status", f"{user}/{slug}"], capture_output=True, text=True).returncode == 0
        cmd = (["kaggle", "datasets", "version", "-p", str(stage), "-m", f"auto {meta['created_at']} {step_name or ''}", "--dir-mode", "skip"]
               if exists else ["kaggle", "datasets", "create", "-p", str(stage), "--dir-mode", "skip"])
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            LOG.error("Backup Kaggle gagal: %s %s", r.stdout[-500:], r.stderr[-500:])
            return False
        LOG.info("Backup Kaggle Dataset %s/%s OK (%s, %.0f s). Lampirkan dataset ini sebagai input pada sesi berikutnya.",
                 user, slug, ", ".join(files), time.time() - t0)
        pipe.event("backup", target="kaggle_dataset", files=files)
        return True
    if pipe.platform == "colab":
        LOG.info("Colab: proyek sudah tersimpan langsung di Google Drive (%s); snapshot tambahan tidak diperlukan.", root)
        return True
    dst = root.parent / "backups" / f"{root.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    dst.mkdir(parents=True, exist_ok=True)
    for f in files + ["BACKUP_MANIFEST.json"]:
        shutil.copy2(stage / f, dst / f)
    LOG.info("Backup lokal disalin ke %s", dst)
    return True


def interrupt_hook(pipe, step_name, light=False):
    if pipe.platform == "kaggle" and pipe.cfg["backup"].get("kaggle_auto_backup", True):
        backup_now(pipe, step_name, light=light)


def restore_if_needed(root, platform, cfg, force=False):
    """Pulihkan checkpoint dari snapshot yang dilampirkan (Kaggle: /kaggle/input/...; lainnya:
    folder di paths.extra_input_dirs). Default hanya mengisi file yang belum ada."""
    search = ["/kaggle/input"] if platform == "kaggle" else []
    search += list(cfg["paths"].get("extra_input_dirs") or [])
    cands = []
    for s in search:
        if not os.path.isdir(s):
            continue
        for man in Path(s).rglob("BACKUP_MANIFEST.json"):
            meta = read_json(man, {})
            cands.append((meta.get("created_at", ""), man.parent, meta))
    if not cands:
        LOG.info("RESTORE: tidak ada snapshot terlampir (normal untuk sesi pertama).")
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    created, d, meta = cands[0]
    local_status = read_json(Path(root) / "state" / "pipeline_status.json", {})
    if local_status and not force:
        LOG.info("RESTORE: proyek lokal sudah berisi progres (%s); hanya file yang belum ada yang diisi.", local_status.get("updated_at"))
    total_new = 0
    for f in meta.get("files", [SNAP_LIGHT]):
        p = d / f
        if p.exists():
            new, skip = core.restore_snapshot(p, root, overwrite=force)
            total_new += new
            LOG.info("RESTORE %s (dibuat %s): %d file dipulihkan, %d sudah ada", f, created, new, skip)
        elif (d / f.replace(".tar", "")).is_dir():  # Kaggle kadang mengekstrak arsip otomatis
            src = d / f.replace(".tar", "")
            for q in src.rglob("*"):
                if q.is_file():
                    dst = Path(root) / q.relative_to(src)
                    if force or not dst.exists():
                        atomic_copy(q, dst)
                        total_new += 1
    return {"snapshot": str(d), "created_at": created, "restored_files": total_new}


# ----------------------------------------------------------------------------- step functions
def step_01_input_audit(ctx):
    root = ctx.pipe.root
    hard, warn, summ, frames = D.run_audit(root / "input", ctx.dir, ctx.cfg)
    for w in warn:
        LOG.warning("AUDIT ⚠ %s", w)
    report = {"hard_errors": hard, "warnings": warn, "summary": summ}
    atomic_write_json(ctx.path("audit_report.json"), report)
    if hard:
        for h in hard:
            LOG.error("AUDIT ✖ %s", h)
        raise ValueError("AUDIT INPUT GAGAL — pipeline dihentikan karena masalah yang memengaruhi validitas: " + "; ".join(hard))
    atomic_copy(root / "input" / "dataset_master.csv", ctx.path("master_validated.csv"))
    atomic_copy(root / "input" / "fold_assignment_3fold.csv", ctx.path("fold_validated.csv"))
    for f in ["audit_report.json", "audit_groups.csv", "audit_dialect_by_fold.csv"]:
        ctx.add_output(f, in_digest=False)
    ctx.add_output("audit_speaker_sheets.csv")
    ctx.add_output("audit_speaker_sheets_P1_vs_P2.csv")
    ctx.add_output("master_validated.csv")
    ctx.add_output("fold_validated.csv")
    return {"n_warnings": len(warn), "sheets_flagged": summ.get("sheets_flagged_not_human")}


def step_02_preprocess(ctx):
    m = D.read_csv_str(ctx.dep_dir("step_01_input_audit") / "master_validated.csv")
    clean, changes = D.preprocess(m)
    if len(clean) != len(m):
        raise AssertionError("jumlah baris berubah saat preprocessing")
    atomic_write_csv(clean, ctx.path("master_clean.csv"))
    atomic_write_csv(changes, ctx.path("preprocessing_changes.csv"))
    ctx.add_output("master_clean.csv")
    ctx.add_output("preprocessing_changes.csv")
    return {"rows": len(clean), "cells_changed": len(changes)}


def step_03_splits(ctx):
    m = D.read_csv_str(ctx.dep_dir("step_02_preprocess") / "master_clean.csv")
    smoke = ctx.cfg.get("smoke", {}).get("enabled")
    if smoke:
        m = D.subsample_for_smoke(m, int(ctx.cfg["smoke"]["rows_per_dialect_fold"]))
        LOG.warning("SMOKE TEST: data disubsampel menjadi %d baris — hasil BUKAN hasil penelitian.", len(m))
    tables, summary, notes = D.make_splits(m, ctx.cfg)
    for n in notes:
        LOG.info("  split: %s", n)
    atomic_write_csv(m, ctx.path("master_for_splits.csv"))
    ctx.add_output("master_for_splits.csv")
    for k, df in tables.items():
        atomic_write_csv(df, ctx.path(f"split_r{k}.csv"))
        rows = m.merge(df[["utt_id", "split"]], on="utt_id")
        atomic_write_csv(D.build_test_table(rows[rows["split"] == "test"]), ctx.path(f"test_r{k}.csv"))
        for sp in ("train", "val"):
            atomic_write_csv(D.build_pairs(rows[rows["split"] == sp]), ctx.path(f"pairs_{sp}_r{k}.csv"))
            ctx.add_output(f"pairs_{sp}_r{k}.csv")
        ctx.add_output(f"split_r{k}.csv")
        ctx.add_output(f"test_r{k}.csv")
        # daftar utt_id per split (permintaan blueprint bagian 7)
        for sp in ("train", "val", "test"):
            atomic_write_csv(df.loc[df["split"] == sp, ["utt_id"]], ctx.path("utt_ids", f"r{k}_{sp}.csv"))
    ctx.add_output("utt_ids")
    atomic_write_csv(summary, ctx.path("split_summary.csv"))
    atomic_write_json(ctx.path("split_notes.json"), notes)
    ctx.add_output("split_summary.csv")
    ctx.add_output("split_notes.json", in_digest=False)
    return {"notes": notes}


def _neural(model_key):
    def f(ctx):
        import dmt_neural
        d = ctx.dep_dir("step_03_splits")
        return dmt_neural.run_neural_step(ctx, model_key, d, d, smoke=ctx.cfg.get("smoke", {}).get("enabled", False))
    return f


def step_07_moses(ctx):
    import dmt_moses
    root = ctx.pipe.root
    persistent_tools = root / "tools"
    local_tools = Path(ctx.cfg["moses"].get("local_tools_dir") or "/tmp/dmt_moses_tools")
    return dmt_moses.run_moses_step(ctx, ctx.dep_dir("step_03_splits"), persistent_tools, local_tools)


def step_08_qwen(ctx):
    import dmt_qwen
    return dmt_qwen.run_qwen_step(ctx, ctx.dep_dir("step_03_splits"), smoke=ctx.cfg.get("smoke", {}).get("enabled", False))


def step_09_auto_eval(ctx):
    import dmt_eval as E
    split_dir = ctx.dep_dir("step_03_splits")
    pred = E.load_predictions(ctx.pipe.root / "checkpoints", ctx.cfg)
    probs = E.check_completeness(pred, ctx.cfg)
    if probs:
        raise RuntimeError("Prediksi belum lengkap/konsisten: " + "; ".join(probs[:10]))
    pred = E.attach_overlap_flags(pred, split_dir)          # penanda overlap train-test (tidak mengubah skor utama)
    tables, sig = E.score_tables(pred, ctx.cfg)
    tables.update(E.dialect_tables(tables))                 # per dialek sumber/target dan per arah
    tables.update(E.sensitivity_tables(pred))               # semua item vs tanpa overlap
    master = pd.read_csv(split_dir / "master_for_splits.csv", dtype=str, keep_default_na=False)
    tables["fold_sizes"] = E.fold_size_tables(master)       # blueprint bag. 2 & 7: laporkan ukuran fold
    for name, df in tables.items():
        atomic_write_csv(df.round(6), ctx.path(f"{name}.csv"))
        ctx.add_output(f"{name}.csv")
    atomic_copy(split_dir / "split_summary.csv", ctx.path("split_summary.csv"))
    ctx.add_output("split_summary.csv")
    atomic_write_csv(pred, ctx.path("all_predictions.csv"))
    ctx.add_output("all_predictions.csv")
    atomic_write_json(ctx.path("metric_signatures.json"), sig)
    ctx.add_output("metric_signatures.json")
    return {"sacrebleu": sig["sacrebleu"], "n_predictions": len(pred)}


def step_10_stats(ctx):
    import dmt_eval as E
    pred = pd.read_csv(ctx.dep_dir("step_09_auto_eval") / "all_predictions.csv", dtype=str, keep_default_na=False)
    pred = pred[pred["method"] != "copy"]
    out = {}
    # (1) analisis utama: seluruh item test
    for metric in ctx.cfg["eval"]["stats_metrics"]:
        summ, per_dir = E.paired_group_tests(pred, ctx.cfg, metric)
        atomic_write_csv(summ.round(6), ctx.path(f"paired_tests_macro_{metric}.csv"))
        atomic_write_csv(per_dir.round(6), ctx.path(f"paired_tests_by_direction_{metric}.csv"))
        ctx.add_output(f"paired_tests_macro_{metric}.csv")
        ctx.add_output(f"paired_tests_by_direction_{metric}.csv")
        out[metric] = len(summ)
    # (2) sensitivitas overlap train-test (chrF saja): item yang sumber/Indonesia-nya muncul di train disisihkan
    for variant in ctx.cfg["eval"].get("sensitivity_variants", ["clean", "clean_strict"]):
        summ, per_dir = E.paired_group_tests(pred, ctx.cfg, "chrf", variant=variant)
        if len(summ):
            atomic_write_csv(summ.round(6), ctx.path(f"paired_tests_macro_chrf_{variant}.csv"))
            atomic_write_csv(per_dir.round(6), ctx.path(f"paired_tests_by_direction_chrf_{variant}.csv"))
            ctx.add_output(f"paired_tests_macro_chrf_{variant}.csv")
            ctx.add_output(f"paired_tests_by_direction_chrf_{variant}.csv")
            out[f"chrf_{variant}"] = len(summ)
    return out


def _nllb_pred_csvs(ctx):
    d = ctx.dep_dir("step_04_nllb") / "units"
    seed = ctx.cfg["human"]["human_eval_seed"]
    return sorted(d.glob(f"nllb_r*_s{seed}/predictions.csv"))


def step_11_human_export(ctx):
    import dmt_human as H
    out = ctx.path("lembar_untuk_penutur")
    out.mkdir(exist_ok=True)
    files, key = H.export_human_eval(_nllb_pred_csvs(ctx), out, ctx.cfg)
    ctx.add_output("lembar_untuk_penutur")
    return {"files": len(files), "items": len(key)}


def step_12_sheet_agreement_swadesh(ctx):
    import dmt_human as H
    dl, sheets = H.load_confirmed_sheets(ctx.pipe.root / "input", ctx.cfg)
    agr = H.sheet_agreement(sheets, dl)
    prox = H.swadesh_proximity(sheets, dl)
    atomic_write_csv(agr, ctx.path("agreement_P1_P2.csv"))
    atomic_write_csv(prox, ctx.path("swadesh_proximity.csv"))
    ctx.add_output("agreement_P1_P2.csv")
    ctx.add_output("swadesh_proximity.csv")
    return {"dialects": dl}


def step_13_h2_lexical(ctx):
    """H2 (eksploratif). Memakai himpunan dialek TERBESAR yang Swadesh-nya sudah terverifikasi dan lengkap
    antar-pasangan (blueprint bag. 5 & 11: jangan klaim untuk dialek yang belum tervalidasi)."""
    import dmt_eval as E
    prox = pd.read_csv(ctx.dep_dir("step_12_sheet_agreement_swadesh") / "swadesh_proximity.csv")
    dl = sorted(set(prox["d1"]) | set(prox["d2"]), key=D.DIALECTS.index)
    min_d = int(ctx.cfg["eval"].get("h2_min_dialects", 4))
    if len(dl) < min_d:
        raise StepBlocked(f"H2 memerlukan Swadesh terverifikasi untuk minimal {min_d} dialek; baru {dl}")
    pooled = pd.read_csv(ctx.dep_dir("step_09_auto_eval") / "by_direction_pooled.csv", dtype={"seed": str})
    rows = []
    for meth, g in pooled[pooled["mode"].isin(["direct", "pivot"])].groupby("method"):
        w = g.groupby(["src", "tgt", "mode"])["chrf"].mean().unstack("mode")
        delta = {(s, t): float(w.loc[(s, t), "direct"] - w.loc[(s, t), "pivot"]) for s, t in w.index}
        for col in ("prop_bentuk_sama", "mean_lev_sim"):
            pm = {}
            for r in prox.itertuples():
                v = getattr(r, col)
                if not pd.isna(v):
                    pm[(r.d1, r.d2)] = pm[(r.d2, r.d1)] = float(v)
            for res in E.mantel_subset_test(delta, pm, dl, "spearman", min_d):
                rows.append(dict(method=meth, proximity=col, **res))
    if not rows:
        raise StepBlocked(f"tidak ada himpunan >= {min_d} dialek dengan data Swadesh lengkap antar-pasangan (dialek terverifikasi: {dl})")
    res = pd.DataFrame(rows)
    atomic_write_csv(res, ctx.path("h2_mantel.csv"))
    atomic_write_json(ctx.path("h2_scope.json"), {
        "dialek_terverifikasi": dl, "min_dialects": min_d,
        "status": "eksploratif; hanya berlaku untuk dialek pada kolom 'dialects'",
        "catatan_resolusi": "p-value eksak dari n! permutasi; p_resolution = nilai p terkecil yang mungkin"})
    ctx.add_output("h2_mantel.csv")
    ctx.add_output("h2_scope.json", in_digest=False)
    return {"n": len(rows), "dialects": dl}


def step_14_human_eval_analysis(ctx):
    import dmt_human as H
    rdir = ctx.pipe.root / "input" / "human_returns"
    key = ctx.dep_dir("step_11_human_export") / "lembar_untuk_penutur" / "KUNCI_humeval_JANGAN_DIBAGIKAN.csv"
    means, agree, tests = H.analyze_human_eval(rdir, key, ctx.cfg, int(ctx.cfg["eval"]["stats_seed"]), int(ctx.cfg["eval"]["permutation_n"]))
    for n, df in [("human_eval_means", means), ("human_eval_agreement", agree), ("human_eval_tests", tests)]:
        atomic_write_csv(df, ctx.path(f"{n}.csv"))
        ctx.add_output(f"{n}.csv")
    return {"rows": len(means)}


def step_15_localword_phaseB_export(ctx):
    import dmt_human as H
    rdir = ctx.pipe.root / "input" / "human_returns"
    key = ctx.dep_dir("step_11_human_export") / "lembar_untuk_penutur" / "KUNCI_humeval_JANGAN_DIBAGIKAN.csv"
    out = ctx.path("lembar_tahapB")
    out.mkdir(exist_ok=True)
    files = H.export_localword_phaseB(rdir, key, _nllb_pred_csvs(ctx), out, ctx.cfg)
    ctx.add_output("lembar_tahapB")
    return {"files": len(files)}


def step_16_localword_analysis(ctx):
    import dmt_human as H
    rdir = ctx.pipe.root / "input" / "human_returns"
    key = ctx.dep_dir("step_15_localword_phaseB_export") / "lembar_tahapB" / "KUNCI_lokalB_JANGAN_DIBAGIKAN.csv"
    summ, detail = H.analyze_localword(rdir, key, ctx.cfg)
    atomic_write_csv(summ, ctx.path("localword_summary.csv"))
    atomic_write_csv(detail, ctx.path("localword_detail.csv"))
    ctx.add_output("localword_summary.csv")
    ctx.add_output("localword_detail.csv")
    return {"rows": len(summ)}


# ----------------------------------------------------------------------------- figures + report
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV = ["#1757ac", "#338ced", "#84b9f3", "#efefef", "#f4a3a3", "#ec4647", "#b42324"]


def make_figures(eval_dir, stats_dir, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919"})
    seq = LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    div = LinearSegmentedColormap.from_list("div", DIV)
    pooled = pd.read_csv(Path(eval_dir) / "by_direction_pooled.csv", dtype={"seed": str})
    files = []
    dl = D.DIALECTS
    for meth, g in pooled[pooled["mode"].isin(["direct", "pivot"])].groupby("method"):
        w = g.groupby(["src", "tgt", "mode"])["chrf"].mean().unstack("mode")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        mats = {}
        for mode in ("direct", "pivot"):
            M = np.full((6, 6), np.nan)
            for (s, t), v in w[mode].items():
                M[dl.index(s), dl.index(t)] = v
            mats[mode] = M
        vmin = np.nanmin([mats["direct"], mats["pivot"]])
        vmax = np.nanmax([mats["direct"], mats["pivot"]])
        delta = mats["direct"] - mats["pivot"]
        lim = max(np.nanmax(np.abs(delta)), 0.1)
        for ax, (title, M, cmap, norm) in zip(axes, [("chrF direct", mats["direct"], seq, None),
                                                    ("chrF pivot", mats["pivot"], seq, None),
                                                    ("Δ chrF (direct − pivot)", delta, div, TwoSlopeNorm(0, -lim, lim))]):
            im = ax.imshow(M, cmap=cmap, norm=norm, vmin=None if norm else vmin, vmax=None if norm else vmax)
            ax.set_xticks(range(6), dl)
            ax.set_yticks(range(6), dl)
            ax.set_xlabel("dialek target")
            ax.set_ylabel("dialek sumber")
            ax.set_title(title, fontsize=10, color="#191919")
            for i in range(6):
                for j in range(6):
                    if not np.isnan(M[i, j]):
                        rgba = im.cmap(im.norm(M[i, j]))
                        lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                                color="#191919" if lum > 0.5 else "#ffffff")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(f"{meth}: chrF per arah, gabungan 3 fold, rata-rata seed (referensi Indonesian-assisted)", fontsize=10)
        fig.tight_layout()
        p = Path(out_dir) / f"heatmap_{meth}.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        files.append(p.name)
    ms = pd.read_csv(Path(eval_dir) / "macro_seed_summary.csv")
    tests = Path(stats_dir) / "paired_tests_macro_chrf.csv"
    meths = [m for m in ["nllb", "mbart", "mt5", "moses", "qwen"] if m in set(ms["method"])]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(meths))
    for off, mode, col in [(-0.2, "direct", "#257de0"), (0.2, "pivot", "#f47230")]:
        vals = [ms[(ms.method == m) & (ms["mode"] == mode)]["chrf_mean"].iloc[0] for m in meths]
        sds = [ms[(ms.method == m) & (ms["mode"] == mode)]["chrf_sd"].fillna(0).iloc[0] for m in meths]
        ax.bar(x + off, vals, 0.38, yerr=sds, color=col, label=mode, capsize=3, edgecolor="white", linewidth=2)
    cp = ms[ms.method == "copy"]["chrf_mean"]
    if len(cp):
        ax.axhline(cp.iloc[0], color="#666666", ls="--", lw=1)
        ax.text(-0.45, cp.iloc[0], "copy baseline", va="bottom", ha="left", fontsize=8, color="#666666")
    ax.set_xticks(x, meths)
    ax.set_ylabel("macro chrF (30 arah)")
    ax.set_title("Macro chrF direct vs pivot per metode (batang galat = SD antar-seed)", fontsize=10)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p = Path(out_dir) / "macro_chrf_by_method.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    files.append(p.name)
    return files


def _md(df):
    try:
        return df.to_markdown(index=False)
    except Exception:        # tabulate tidak terpasang
        return df.to_string(index=False)


def _is_true(s):
    return s.astype(str).str.lower().eq("true")


def make_forest(stats_dir, out_dir):
    """Forest plot Δ chrF (direct − pivot) dengan CI bootstrap 95%: seluruh item vs subset tanpa overlap train-test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    variants = [("seluruh item", "paired_tests_macro_chrf.csv", "#257de0"),
                ("tanpa overlap (clean)", "paired_tests_macro_chrf_clean.csv", "#f47230"),
                ("clean + referensi tdk di train", "paired_tests_macro_chrf_clean_strict.csv", "#2a9d8f")]
    frames = []
    for label, fn, col in variants:
        p = Path(stats_dir) / fn
        if p.exists():
            df = pd.read_csv(p)
            frames.append((label, col, df[_is_true(df["is_primary_row"])]))
    if not frames:
        return []
    meths = [m for m in ["nllb", "mbart", "mt5", "moses", "qwen"] if m in set(frames[0][2]["method"])]
    fig, ax = plt.subplots(figsize=(7.5, 1.4 + 0.9 * len(meths)))
    seen = set()
    for k, (label, col, df) in enumerate(frames):
        for i, m in enumerate(meths):
            r = df[df["method"] == m]
            if r.empty:
                continue
            r = r.iloc[0]
            d = r["delta_direct_minus_pivot"]
            y = i + (k - (len(frames) - 1) / 2) * 0.22
            ax.errorbar(d, y, xerr=[[d - r["ci95_low"]], [r["ci95_high"] - d]], fmt="o", color=col, capsize=3,
                        label=None if label in seen else label)
            seen.add(label)
    ax.axvline(0, color="#666666", lw=1)
    ax.set_yticks(range(len(meths)), meths)
    ax.invert_yaxis()
    ax.set_xlabel("Δ chrF (direct − pivot), CI bootstrap grup 95%")
    ax.set_title("H1: selisih direct − pivot per metode (macro 30 arah)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p = Path(out_dir) / "forest_delta_chrf.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return [p.name]


def step_17_final_report(ctx):
    root = ctx.pipe.root
    ev, st = ctx.dep_dir("step_09_auto_eval"), ctx.dep_dir("step_10_stats")
    out = ctx.path("final")
    out.mkdir(exist_ok=True)
    for f in ["macro_seed_summary.csv", "macro_pooled.csv", "macro_by_fold.csv", "by_direction_pooled.csv",
              "by_direction_fold.csv", "pivot_stage1.csv", "metric_signatures.json", "delta_by_direction.csv",
              "by_source_dialect.csv", "by_target_dialect.csv", "sensitivity_macro.csv", "sensitivity_delta_summary.csv",
              "sensitivity_by_direction_pooled.csv", "overlap_summary.csv", "overlap_reference_summary.csv",
              "fold_sizes.csv", "split_summary.csv"]:
        atomic_copy(ev / f, out / f)
    for f in sorted(st.glob("paired_tests_*.csv")):
        atomic_copy(f, out / f.name)
    h2_ok = False
    for step in ["step_12_sheet_agreement_swadesh", "step_13_h2_lexical", "step_14_human_eval_analysis", "step_16_localword_analysis"]:
        ok, _ = ctx.pipe.validate_completed(step, deep=False)
        if ok:
            h2_ok = h2_ok or step == "step_13_h2_lexical"
            for f in sorted(ctx.dep_dir(step).glob("*.csv")) + sorted(ctx.dep_dir(step).glob("h2_scope.json")):
                atomic_copy(f, out / f.name)
    figs = make_figures(ev, st, out) + make_forest(st, out)
    ms = pd.read_csv(ev / "macro_seed_summary.csv")
    tests = pd.read_csv(st / "paired_tests_macro_chrf.csv")
    prim = tests[_is_true(tests["is_primary_row"])]
    h1 = prim[["method", "delta_direct_minus_pivot", "ci95_low", "ci95_high", "ci_excludes_zero",
               "n_dirs_direct_better", "n_dirs_pivot_better"]].round(3)
    perm = prim[["method", "perm_p_two_sided", "perm_p_holm"]].round(4)
    sens = pd.read_csv(ev / "sensitivity_delta_summary.csv")
    sens = sens[["variant", "method", "chrf_direct", "chrf_pivot", "chrf_delta", "n_item_directions", "share_of_all_items"]].round(3)
    sens_tests = []
    for v in ("clean", "clean_strict"):
        p = st / f"paired_tests_macro_chrf_{v}.csv"
        if p.exists():
            t = pd.read_csv(p)
            t = t[_is_true(t["is_primary_row"])][["variant", "method", "delta_direct_minus_pivot", "ci95_low", "ci95_high", "ci_excludes_zero"]]
            sens_tests.append(t.round(3))
    folds = pd.read_csv(ev / "fold_sizes.csv")
    ov = pd.read_csv(ev / "overlap_summary.csv")
    ov_tot = ov.groupby("rotation")[["n_test_items", "n_excluded_in_clean"]].sum().reset_index()
    ov_tot["pct_excluded_in_clean"] = (100 * ov_tot["n_excluded_in_clean"] / ov_tot["n_test_items"]).round(2)
    status = pd.DataFrame(ctx.pipe.status_table())
    lines = ["# Ringkasan hasil — Direct vs Indonesian-Pivot MT (enam dialek Jawa)", "",
             "Skor otomatis dihitung terhadap referensi *Indonesian-assisted* (bukan referensi direct independen).",
             "chrF = metrik utama; BLEU = pelengkap. Copy baseline = keluaran sama dengan teks sumber.", "",
             "## Ukuran fold (baris, grup, video, speaker)", "", _md(folds[folds['dialek'] == 'ALL']), "",
             "## Macro chrF/BLEU (30 arah, gabungan 3 fold; rata-rata ± SD antar-seed)", "", _md(ms.round(2)), "",
             "## H1 (utama): selisih direct − pivot, macro chrF 30 arah", "",
             "Inferensi utama = CI 95% paired bootstrap tingkat grup (bertingkat per dialek sumber). Kondisional pada model yang sudah",
             "dilatih; tidak mencakup variasi pelatihan. Satuan analisis = grup, bukan kalimat.", "", _md(h1), "",
             "## Uji permutasi tingkat grup (EKSPLORATIF, pendukung)", "",
             "p dua sisi; Holm dikoreksi antar metode. Dilaporkan sebagai pelengkap CI, bukan pengganti.", "", _md(perm), "",
             "## Sensitivitas tumpang-tindih train–test", "",
             "clean = item yang teks dialek sumber atau versi Indonesia-nya identik dengan train disisihkan; clean_strict = clean +",
             "referensi target yang identik dengan teks dialek target di train juga disisihkan. Skor utama TIDAK memakai subset ini.", "",
             _md(sens), "", _md(pd.concat(sens_tests, ignore_index=True)) if sens_tests else "", "",
             "Item yang disisihkan pada varian clean, per rotasi:", "", _md(ov_tot), ""]
    if h2_ok:
        h2 = pd.read_csv(ctx.dep_dir("step_13_h2_lexical") / "h2_mantel.csv")
        lines += ["## H2 (eksploratif): Δ direct − pivot vs kedekatan leksikal (Swadesh terverifikasi)", "",
                  "Hanya untuk dialek pada kolom `dialects`; p-value eksak dari n! permutasi (resolusi terbatas pada n dialek kecil).", "",
                  _md(h2.round(4)), ""]
    lines += ["## Status tahap", "", status[["step", "status", "detail"]].to_string(index=False), "",
              "## Batas klaim (sesuai blueprint)", "",
              "- Referensi antardialek bersifat Indonesian-assisted; skor otomatis menguntungkan keluaran yang mengikuti pilihan kata penerjemah.",
              "- Skor lintas keluarga model bersifat deskriptif, bukan bukti kausal keunggulan arsitektur.",
              "- Human evaluation, Swadesh, dan kata lokal hanya boleh dilaporkan untuk dialek yang lembarnya terverifikasi diisi penutur",
              "  dan sudah disetujui; tahap yang BLOCKED belum boleh dilaporkan sebagai hasil.",
              "- Dengan 48 grup (± 8 per dialek), CI lebar wajar; arah dan besar selisih ditentukan dari hasil, bukan diasumsikan."]
    core.atomic_write_text(out / "RINGKASAN_HASIL.md", "\n".join(lines))
    ctx.add_output("final")
    return {"figures": figs}


# ----------------------------------------------------------------------------- registry
def register_all(pipe: Pipeline):
    inp = lambda: D.staged_input_files(pipe.root / "input")
    P = pipe.register
    P("step_01_input_audit", step_01_input_audit, input_files=inp, version="1",
      config_keys=["data.expected_rows", "data.blueprint_sha256_ack"], description="Audit struktur, relasi, kebocoran, lembar penutur")
    P("step_02_preprocess", step_02_preprocess, deps=["step_01_input_audit"], version="1",
      description="Normalisasi spasi & Unicode NFC (tanpa menghapus baris)")
    P("step_03_splits", step_03_splits, deps=["step_02_preprocess"], version="1", config_keys=["split", "smoke.enabled"],
      description="Split per rotasi (test=fold k, validasi group-disjoint) + pasangan Setting S")
    for name, key in [("step_04_nllb", "nllb"), ("step_05_mbart", "mbart"), ("step_06_mt5", "mt5")]:
        P(name, _neural(key), deps=["step_03_splits"], requires_gpu=True, version="1",
          config_keys=[f"models.{key}", "seeds", "smoke.enabled"], description=f"Fine-tuning multiarah {key} + inferensi direct/pivot")
    P("step_07_moses", step_07_moses, deps=["step_03_splits"], version="1", config_keys=["moses"],
      description="Moses SMT direct + pivot dua tahap (CPU)")
    P("step_08_qwen", step_08_qwen, deps=["step_03_splits"], requires_gpu=True, version="1",
      config_keys=["qwen", "seeds", "smoke.enabled"], description="Qwen3-8B few-shot tanpa fine-tuning")
    P("step_09_auto_eval", step_09_auto_eval, deps=["step_03_splits", "step_04_nllb", "step_05_mbart", "step_06_mt5", "step_07_moses", "step_08_qwen"],
      version="2", config_keys=["seeds", "split"], description="chrF/BLEU per arah, fold, seed, dialek; copy baseline; sensitivitas overlap train-test; ukuran fold")
    P("step_10_stats", step_10_stats, deps=["step_09_auto_eval"], version="2",
      config_keys=["eval"], description="H1: paired bootstrap grup (utama) + permutasi grup/Holm (eksploratif) + sensitivitas overlap")
    P("step_11_human_export", step_11_human_export, deps=["step_04_nllb"], version="1",
      config_keys=["human.human_eval_seed", "human.sample_seed", "human.n_items_per_source_per_target"],
      description="Ekspor lembar human eval NLLB (blind) + kata lokal tahap A")
    P("step_12_sheet_agreement_swadesh", step_12_sheet_agreement_swadesh, deps=["step_01_input_audit"], version="1",
      config_keys=["human.sheets_provenance_confirmed"], description="[GERBANG] kesepakatan P1–P2 & kedekatan Swadesh")
    P("step_13_h2_lexical", step_13_h2_lexical, deps=["step_09_auto_eval", "step_12_sheet_agreement_swadesh"], version="2",
      config_keys=["eval.h2_min_dialects"], description="[GERBANG] H2 eksploratif: Δ direct−pivot vs kedekatan leksikal pada subset dialek terverifikasi (Mantel eksak)")
    P("step_14_human_eval_analysis", step_14_human_eval_analysis, deps=["step_11_human_export"], version="1",
      config_keys=["human.returns_confirmed", "eval.stats_seed", "eval.permutation_n"],
      input_files=lambda: sorted((pipe.root / "input" / "human_returns").glob("humeval_*.xlsx")),
      description="[GERBANG] analisis human evaluation yang dikembalikan")
    P("step_15_localword_phaseB_export", step_15_localword_phaseB_export, deps=["step_11_human_export"], version="1",
      config_keys=["human.returns_confirmed"], input_files=lambda: sorted((pipe.root / "input" / "human_returns").glob("lokalA_*.xlsx")),
      description="[GERBANG] ekspor lembar kata lokal tahap B")
    P("step_16_localword_analysis", step_16_localword_analysis, deps=["step_15_localword_phaseB_export"], version="1",
      config_keys=["human.returns_confirmed"], input_files=lambda: sorted((pipe.root / "input" / "human_returns").glob("lokalB_*.xlsx")),
      description="[GERBANG] H3: analisis kata lokal")
    P("step_17_final_report", step_17_final_report, deps=["step_09_auto_eval", "step_10_stats"], version="2",
      soft_deps=["step_12_sheet_agreement_swadesh", "step_13_h2_lexical", "step_14_human_eval_analysis", "step_16_localword_analysis"],
      description="Rekap tabel, gambar, dan ringkasan akhir")
    return pipe