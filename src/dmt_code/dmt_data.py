# ═════════ MODUL dmt_data.py — Penemuan input, audit, preprocessing, split per rotasi, pasangan Setting S ═════════
"""dmt_data — penemuan & staging input, audit, preprocessing, pembagian data, pasangan Setting S."""
from __future__ import annotations

import re
import json
import itertools
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from dmt_core import (LOG, atomic_copy, atomic_write_csv, atomic_write_json, file_digest,
                      read_json, StepBlocked)

DIALECTS = ["ark", "mtr", "mra", "ngp", "osg", "tng"]
FULL = {"ark": "arekan", "mtr": "mataraman", "mra": "muria", "ngp": "ngapak", "osg": "osing", "tng": "tengger"}
NAMES = {"ark": "Arekan", "mtr": "Mataraman", "mra": "Muria", "ngp": "Ngapak", "osg": "Osing", "tng": "Tengger", "ind": "Indonesian"}
TEXT_COLS = ["teks_dialek", "teks_indonesia"] + [f"target_{FULL[d]}" for d in DIALECTS]
MASTER_COLS = ["utt_id", "dialek", "id_video", "id_speaker"] + TEXT_COLS + ["group", "fold"]
FOLD_COLS = ["utt_id", "dialek", "id_video", "id_speaker", "group", "fold"]

INPUT_PATTERNS = {
    "master": ["*dataset_master*.csv"],
    "fold": ["*fold_assignment*3fold*.csv", "*fold_assignment*.csv"],
    "blueprint": ["*Blueprint*Desain*.docx", "*blueprint*.docx"],
}
SHEET_RE = re.compile(r"lembar_([a-z]{3})_(P[12])", re.I)


def tgt_col(d):
    return f"target_{FULL[d]}"


# ----------------------------------------------------------------------------- input discovery
def discover_inputs(search_dirs, staged_dir=None):
    """Cari file input di beberapa folder (rekursif). Salinan kanonik di project/input hanya dipakai
    bila tidak ada sumber eksternal (sumber eksternal yang lebih baru selalu menang).
    Gagal jika ada yang hilang atau ada >1 sumber eksternal dengan isi berbeda."""
    staged_dir = Path(staged_dir).resolve() if staged_dir else None
    dirs = [Path(s) for s in search_dirs if s and Path(s).exists()]
    allfiles = set()
    for s in dirs:
        allfiles |= {p.resolve() for p in s.rglob("*") if p.is_file() and "checkpoints" not in p.parts}
    def is_staged(p):
        return staged_dir is not None and str(p).startswith(str(staged_dir) + "/")
    ext = sorted(p for p in allfiles if not is_staged(p))
    stg = sorted(p for p in allfiles if is_staged(p))
    found, problems = {}, []
    for key, pats in INPUT_PATTERNS.items():
        hit = None
        for pool in (ext, stg):
            for pat in pats:
                cands = [p for p in pool if p.match(pat)]
                if cands:
                    hit = cands
                    break
            if hit:
                break
        uniq = {}
        for c in hit or []:
            uniq.setdefault(file_digest(c)["hash"], c)
        if not uniq:
            problems.append(f"file '{key}' tidak ditemukan (pola {pats})")
        elif len(uniq) > 1:
            problems.append(f"file '{key}' ambigu, isi berbeda: {[str(c) for c in uniq.values()]}")
        else:
            found[key] = list(uniq.values())[0]
    sheets = {}
    for pool in (ext, stg):
        for p in pool:
            m = SHEET_RE.search(p.name)
            if m and p.suffix.lower() == ".xlsx":
                k = (m.group(1).lower(), m.group(2).upper())
                h = file_digest(p)["hash"]
                if k in sheets:
                    if sheets[k][2] is pool and sheets[k][1] != h:
                        problems.append(f"lembar {k} ambigu: {sheets[k][0]} vs {p}")
                    continue
                sheets[k] = (p, h, pool)
    found["sheets"] = {f"{d}_{r}": v[0] for (d, r), v in sorted(sheets.items())}
    return found, problems


def stage_inputs(found, input_dir):
    """Salin input ke project/input dengan nama kanonik (disalin hanya bila isi berbeda)."""
    input_dir = Path(input_dir)
    plan = {"master": input_dir / "dataset_master.csv",
            "fold": input_dir / "fold_assignment_3fold.csv",
            "blueprint": input_dir / "blueprint_desain_penelitian.docx"}
    staged = {}
    for k, dst in plan.items():
        src = Path(found[k])
        if src.resolve() != dst.resolve():
            if not dst.exists() or file_digest(dst)["hash"] != file_digest(src)["hash"]:
                atomic_copy(src, dst)
                LOG.info("input %-9s <- %s", k, src)
        staged[k] = dst
    staged["sheets"] = {}
    for key, src in found["sheets"].items():
        dst = input_dir / "speaker_evaluation" / f"lembar_{key}.xlsx"
        if Path(src).resolve() != dst.resolve():
            if not dst.exists() or file_digest(dst)["hash"] != file_digest(src)["hash"]:
                atomic_copy(src, dst)
        staged["sheets"][key] = dst
    manifest = {k: str(v) for k, v in staged.items() if k != "sheets"}
    manifest["sheets"] = {k: str(v) for k, v in staged["sheets"].items()}
    atomic_write_json(input_dir / "staged_inputs.json", manifest)
    return staged


def staged_input_files(input_dir):
    input_dir = Path(input_dir)
    files = [input_dir / "dataset_master.csv", input_dir / "fold_assignment_3fold.csv",
             input_dir / "blueprint_desain_penelitian.docx"]
    files += sorted((input_dir / "speaker_evaluation").glob("lembar_*.xlsx"))
    return files


def read_csv_str(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


# ----------------------------------------------------------------------------- sheets
SHEET_SPEC = {
    "1_Verifikasi": ["utt_id", "teks_dialek (tanpa audio)", "dialek_wajar", "kata_janggal", "koreksi", "catatan"],
    "2_Swadesh": ["no", "konsep_indonesia", "bentuk_{full}", "variasi_lain", "catatan"],
    "3_KataLokal": ["utt_id", "teks_dialek", "teks_indonesia", "status", "kata_lokal_1", "kata_lokal_2",
                    "kata_lokal_3", "makna_indonesia_1", "makna_indonesia_2", "makna_indonesia_3"],
    "4_CekTerjemahan": ["utt_id", "teks_indonesia", "terjemahan_{full}", "kewajaran_1_5",
                        "kesesuaian_dialek_1_5", "makna_sesuai", "perbaikan"],
}
DOMAINS = {("1_Verifikasi", "dialek_wajar"): {"Ya", "Sebagian", "Tidak"},
           ("3_KataLokal", "status"): {"Ada", "Tidak ada", "Tidak yakin"},
           ("4_CekTerjemahan", "kewajaran_1_5"): {"1", "2", "3", "4", "5"},
           ("4_CekTerjemahan", "kesesuaian_dialek_1_5"): {"1", "2", "3", "4", "5"},
           ("4_CekTerjemahan", "makna_sesuai"): {"Ya", "Sebagian", "Tidak"}}
HEADER_FIXES = {"makna_sesu": "makna_sesuai"}
# Pola teks yang tidak lazim ditulis penutur (indikasi isian otomatis/AI)
PROVENANCE_PATTERNS = {
    "keyakinan_label": r"KEYAKINAN\s*:|Keyakinan\s*:",
    "alasan_label": r"ALASAN\s*:",
    "hitungan_korpus": r"baris korpus|\d+x di (teks|kolom)|Dataset\s*:",
    "bukan_validasi_penutur": r"bukan validasi penutur",
    "rujukan_doi": r"doi\.org",
    "bukti_padanan": r"BUKTI PADANAN",
}


def read_sheet_workbook(path, dialect):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    out, issues = {}, []
    for sh, spec in SHEET_SPEC.items():
        spec = [c.replace("{full}", FULL[dialect]) for c in spec]
        if sh not in wb.sheetnames:
            issues.append(f"sheet {sh} tidak ada")
            continue
        rows = list(wb[sh].iter_rows(values_only=True))
        hdr = [str(h).strip() if h is not None else "" for h in rows[0]]
        fixed = []
        for h in hdr:
            if h in HEADER_FIXES:
                issues.append(f"{sh}: header '{h}' -> '{HEADER_FIXES[h]}'")
                h = HEADER_FIXES[h]
            fixed.append(h)
        if fixed[:len(spec)] != spec:
            issues.append(f"{sh}: header tidak sesuai template: {fixed}")
        df = pd.DataFrame([list(r) for r in rows[1:] if any(v is not None for v in r)], columns=fixed)
        df = df.map(lambda v: "" if v is None else str(v).strip()) if hasattr(df, "map") else df.applymap(lambda v: "" if v is None else str(v).strip())
        out[sh] = df
    wb.close()
    return out, issues


def audit_sheets(sheet_paths, master):
    rows, detail = [], {}
    mi = master.set_index("utt_id")
    for key, path in sorted(sheet_paths.items()):
        d, r = key.split("_")
        frames, issues = read_sheet_workbook(path, d)
        rec = {"sheet": key, "dialek": d, "penutur": r, "file": Path(path).name, "issues": len(issues)}
        text_blob = []
        for sh, df in frames.items():
            n = len(df)
            rec[f"{sh}_n"] = n
            for (s2, col), dom in DOMAINS.items():
                if s2 == sh and col in df:
                    vals = df[col]
                    rec[f"{sh}_{col}_kosong"] = int((vals == "").sum())
                    bad = sorted(set(vals[(vals != "")]) - dom)
                    rec[f"{sh}_{col}_diluar_pilihan"] = int(vals.isin(bad).sum())
                    if bad:
                        issues.append(f"{sh}.{col}: nilai di luar pilihan {bad[:3]}")
            if "utt_id" in df:
                inm = df["utt_id"].isin(mi.index)
                rec[f"{sh}_utt_tidak_di_master"] = int((~inm).sum())
                if sh in ("1_Verifikasi", "3_KataLokal"):
                    ok = df.loc[inm, "utt_id"].map(mi["dialek"]) == d
                    rec[f"{sh}_dialek_sumber_salah"] = int((~ok).sum())
                    tcol = "teks_dialek (tanpa audio)" if sh == "1_Verifikasi" else "teks_dialek"
                    if tcol in df:
                        norm = lambda s: re.sub(r"\s+", " ", s).strip()
                        same = df.loc[inm, tcol].map(norm) == df.loc[inm, "utt_id"].map(mi["teks_dialek"]).map(norm)
                        rec[f"{sh}_teks_beda_master"] = int((~same).sum())
                if sh == "4_CekTerjemahan":
                    tc = f"terjemahan_{FULL[d]}"
                    if tc in df:
                        same = df.loc[inm, tc] == df.loc[inm, "utt_id"].map(mi[tgt_col(d)]).astype(str)
                        rec[f"{sh}_terjemahan_beda_master"] = int((~same).sum())
            for c in df.columns:
                if c in ("catatan", "perbaikan", "koreksi", "status"):
                    text_blob += list(df[c])
        blob = "\n".join(text_blob)
        prov = {k: len(re.findall(p, blob)) for k, p in PROVENANCE_PATTERNS.items()}
        rec.update({f"prov_{k}": v for k, v in prov.items()})
        rec["indikasi_bukan_isian_manusia"] = bool(sum(prov.values()) >= 5)
        rows.append(rec)
        detail[key] = issues
    df = pd.DataFrame(rows)
    # konsistensi P1 vs P2 (item sama?)
    pair_rows = []
    for d in DIALECTS:
        a, b = sheet_paths.get(f"{d}_P1"), sheet_paths.get(f"{d}_P2")
        if not a or not b:
            continue
        fa, _ = read_sheet_workbook(a, d)
        fb, _ = read_sheet_workbook(b, d)
        for sh in SHEET_SPEC:
            if sh in fa and sh in fb:
                key = "konsep_indonesia" if sh == "2_Swadesh" else "utt_id"
                same = list(fa[sh].get(key, [])) == list(fb[sh].get(key, []))
                pair_rows.append({"dialek": d, "sheet": sh, "item_sama_P1_P2": same})
        if "2_Swadesh" in fa and "2_Swadesh" in fb:
            c = f"bentuk_{FULL[d]}"
            if c in fa["2_Swadesh"] and c in fb["2_Swadesh"]:
                ident = (fa["2_Swadesh"][c].str.lower() == fb["2_Swadesh"][c].str.lower()).mean()
                pair_rows.append({"dialek": d, "sheet": "2_Swadesh", "swadesh_identik_P1_P2": round(float(ident), 3)})
    return df, detail, pd.DataFrame(pair_rows)


# ----------------------------------------------------------------------------- audit
def run_audit(input_dir, out_dir, cfg):
    """Audit input. Mengembalikan (hard_errors, warnings, summary). Tidak mengubah data."""
    input_dir, out_dir = Path(input_dir), Path(out_dir)
    hard, warn, summ = [], [], {}
    m = read_csv_str(input_dir / "dataset_master.csv")
    f = read_csv_str(input_dir / "fold_assignment_3fold.csv")
    summ["master_shape"] = list(m.shape)
    summ["fold_shape"] = list(f.shape)
    for name, df, cols in [("master", m, MASTER_COLS), ("fold", f, FOLD_COLS)]:
        miss = [c for c in cols if c not in df.columns]
        extra = [c for c in df.columns if c not in cols]
        if miss:
            hard.append(f"{name}: kolom wajib hilang {miss}")
        if extra:
            warn.append(f"{name}: kolom tambahan diabaikan {extra}")
    if hard:
        return hard, warn, summ, {}
    for name, df in [("master", m), ("fold", f)]:
        empty = {c: int((df[c].str.strip() == "").sum()) for c in df.columns}
        empty = {k: v for k, v in empty.items() if v}
        if empty:
            hard.append(f"{name}: sel kosong {empty}")
        if df["utt_id"].duplicated().any():
            hard.append(f"{name}: utt_id ganda {int(df['utt_id'].duplicated().sum())}")
        if df.duplicated().any():
            warn.append(f"{name}: baris duplikat persis {int(df.duplicated().sum())}")
        bad_d = sorted(set(df["dialek"]) - set(DIALECTS))
        if bad_d:
            hard.append(f"{name}: kode dialek tidak dikenal {bad_d}")
        bad_f = sorted(set(df["fold"]) - {"1", "2", "3"})
        if bad_f:
            hard.append(f"{name}: label fold tidak valid {bad_f}")
    exp_n = cfg["data"].get("expected_rows")
    if exp_n and len(m) != int(exp_n):
        warn.append(f"jumlah baris master {len(m)} != expected_rows {exp_n} (tidak ada baris yang dihapus)")
    mm = m.merge(f, on="utt_id", how="outer", suffixes=("", "_fold"), indicator=True)
    only_m, only_f = int((mm["_merge"] == "left_only").sum()), int((mm["_merge"] == "right_only").sum())
    if only_m or only_f:
        hard.append(f"utt_id tidak cocok master vs fold: hanya-master={only_m}, hanya-fold={only_f}")
    both = mm[mm["_merge"] == "both"]
    for c in ["dialek", "id_video", "id_speaker", "group", "fold"]:
        n = int((both[c] != both[c + "_fold"]).sum())
        if n:
            hard.append(f"kolom {c} berbeda antara master dan fold pada {n} baris")
    for k in ["id_speaker", "id_video", "group"]:
        nf = m.groupby(k)["fold"].nunique()
        nd = m.groupby(k)["dialek"].nunique()
        if (nf > 1).any():
            hard.append(f"kebocoran: {int((nf > 1).sum())} {k} muncul di >1 fold")
        if (nd > 1).any():
            warn.append(f"{int((nd > 1).sum())} {k} memiliki >1 dialek")
    ct = pd.crosstab(m["dialek"], m["fold"])
    if (ct == 0).any().any():
        hard.append("ada fold yang tidak memuat salah satu dialek -> 30 arah tidak lengkap pada fold tersebut")
    summ.update({"n_groups": int(m["group"].nunique()), "n_videos": int(m["id_video"].nunique()),
                 "n_speakers": int(m["id_speaker"].nunique()),
                 "rows_per_dialect": m["dialek"].value_counts().sort_index().to_dict(),
                 "rows_per_fold": m["fold"].value_counts().sort_index().to_dict()})
    # peringatan kualitas teks (tidak menghentikan pipeline)
    ws = {}
    for c in TEXT_COLS:
        s = m[c]
        ws[c] = {"spasi_tepi": int((s != s.str.strip()).sum()), "newline_tab": int(s.str.contains(r"[\n\r\t]").sum()),
                 "spasi_ganda": int(s.str.contains("  ").sum()),
                 "non_nfc": int((s != s.map(lambda x: unicodedata.normalize("NFC", x))).sum())}
    summ["whitespace"] = ws
    if any(v["newline_tab"] for v in ws.values()):
        warn.append("ada teks dengan newline/tab -> dinormalisasi di step_02 (wajib untuk Moses berbasis baris)")
    own = m.apply(lambda r: r["teks_dialek"].strip() == r[tgt_col(r["dialek"])].strip(), axis=1)
    summ["target_dialek_sendiri_beda_teks_dialek"] = int((~own).sum())
    if (~own).any():
        warn.append(f"{int((~own).sum())} baris: target_<dialek sendiri> != teks_dialek; sesuai blueprint dipakai teks_dialek")
    dup_src = m.groupby("teks_dialek")["fold"].nunique()
    summ["teks_dialek_identik_lintas_fold"] = int((dup_src > 1).sum())
    if (dup_src > 1).any():
        warn.append(f"{int((dup_src > 1).sum())} teks_dialek identik muncul di >1 fold (potensi kebocoran ringan; tidak dihapus)")
    gsz = m.groupby("group").agg(n=("utt_id", "size"), dialek=("dialek", "first"), fold=("fold", "first"),
                                 n_video=("id_video", "nunique"), n_speaker=("id_speaker", "nunique")).reset_index()
    atomic_write_csv(gsz.sort_values(["dialek", "fold", "group"]), out_dir / "audit_groups.csv")
    atomic_write_csv(ct.reset_index(), out_dir / "audit_dialect_by_fold.csv")
    # lembar penutur
    sheet_paths = {p.stem.replace("lembar_", ""): p for p in sorted((input_dir / "speaker_evaluation").glob("lembar_*.xlsx"))}
    expected = {f"{d}_{r}" for d in DIALECTS for r in ("P1", "P2")}
    missing = sorted(expected - set(sheet_paths))
    if missing:
        warn.append(f"lembar penutur hilang: {missing}")
    sdf, sdetail, spair = audit_sheets(sheet_paths, m)
    atomic_write_csv(sdf, out_dir / "audit_speaker_sheets.csv")
    atomic_write_csv(spair, out_dir / "audit_speaker_sheets_P1_vs_P2.csv")
    flagged = sdf.loc[sdf["indikasi_bukan_isian_manusia"], "sheet"].tolist() if len(sdf) else []
    summ["sheets_flagged_not_human"] = flagged
    if flagged:
        warn.append(f"{len(flagged)} lembar penutur menunjukkan indikasi BUKAN isian manusia: {flagged}. "
                    f"Tahap analisis lembar diblokir sampai human.sheets_provenance_confirmed diisi.")
    bp = input_dir / "blueprint_desain_penelitian.docx"
    summ["blueprint_sha256"] = file_digest(bp)["hash"] if bp.exists() else None
    ack = cfg.get("data", {}).get("blueprint_sha256_ack")
    if ack and summ["blueprint_sha256"] != ack:
        warn.append("BLUEPRINT BERUBAH sejak terakhir di-ACK: periksa CONFIG; tahap hanya diulang untuk bagian CONFIG yang Anda ubah.")
    summ["sheet_issues"] = sdetail
    return hard, warn, summ, {"master": m, "fold": f}


# ----------------------------------------------------------------------------- preprocessing
_WS = re.compile(r"\s+")


def normalize_text(s: str) -> str:
    """Hanya normalisasi spasi + Unicode NFC. Tidak mengubah ejaan/kata/huruf besar."""
    s = unicodedata.normalize("NFC", s.replace(" ", " "))
    return _WS.sub(" ", s).strip()


def preprocess(master: pd.DataFrame):
    out = master.copy()
    changes = []
    for c in TEXT_COLS:
        new = out[c].map(normalize_text)
        diff = new != out[c]
        for uid, before, after in zip(out.loc[diff, "utt_id"], out.loc[diff, c], new[diff]):
            changes.append({"utt_id": uid, "kolom": c, "sebelum": before, "sesudah": after})
        out[c] = new
    empty = {c: int((out[c] == "").sum()) for c in TEXT_COLS}
    if any(empty.values()):
        raise ValueError(f"Teks kosong setelah normalisasi: {empty}")
    return out, pd.DataFrame(changes, columns=["utt_id", "kolom", "sebelum", "sesudah"])


# ----------------------------------------------------------------------------- splits
def choose_val_groups(group_sizes: dict, target_frac: float, max_frac: float, min_groups: int):
    """Pilih subset grup (group-disjoint) yang jumlah barisnya paling dekat ke target_frac,
    tidak melebihi max_frac, dan selalu menyisakan grup terbesar untuk training.
    Dialek dengan < min_groups grup di development pool tidak diambil validasinya."""
    items = sorted(group_sizes.items(), key=lambda x: (-x[1], x[0]))
    total = sum(group_sizes.values())
    if len(items) < min_groups:
        return [], f"hanya {len(items)} grup di development pool (< {min_groups})"
    cands = items[1:]  # grup terbesar tidak pernah dipakai untuk validasi
    target, cap = target_frac * total, max_frac * total
    best, best_key = [], None
    if len(cands) <= 16:
        for r in range(1, len(cands) + 1):
            for comb in itertools.combinations(cands, r):
                s = sum(n for _, n in comb)
                if s > cap:
                    continue
                key = (abs(s - target), r, tuple(sorted(g for g, _ in comb)))
                if best_key is None or key < best_key:
                    best, best_key = [g for g, _ in comb], key
    else:  # fallback greedy (tidak terjadi pada data ini)
        s = 0
        for g, n in sorted(cands, key=lambda x: (x[1], x[0])):
            if s + n <= cap and s < target:
                best.append(g)
                s += n
    if not best:
        return [], f"tidak ada subset grup <= {max_frac:.0%} baris"
    return sorted(best), ""


def make_splits(master: pd.DataFrame, cfg):
    sc = cfg["split"]
    split_tables, summary, notes = {}, [], []
    for k in (1, 2, 3):
        k = str(k)
        df = master[["utt_id", "dialek", "group", "fold"]].copy()
        df["split"] = np.where(df["fold"] == k, "test", "train")
        dev = df[df["split"] == "train"]
        for d in DIALECTS:
            sizes = dev[dev["dialek"] == d].groupby("group").size().to_dict()
            chosen, why = choose_val_groups(sizes, sc["val_target_frac"], sc["val_max_frac"], sc["val_min_groups"])
            if chosen:
                df.loc[df["group"].isin(chosen), "split"] = "val"
            else:
                notes.append(f"rotasi {k} dialek {d}: tanpa validasi ({why})")
        # cek group-disjoint
        gs = df.groupby("group")["split"].nunique()
        assert (gs == 1).all(), "grup terpecah antar split!"
        split_tables[k] = df
        for (d, sp), g in df.groupby(["dialek", "split"]):
            summary.append({"rotation": int(k), "dialek": d, "split": sp, "n_rows": len(g),
                            "n_groups": g["group"].nunique(), "groups": " ".join(sorted(g["group"].unique()))})
    return split_tables, pd.DataFrame(summary), notes


def subsample_for_smoke(master, n_per_dialect_fold, seed=0):
    """Subsampel kecil untuk uji cepat. Baris diambil MERATA antar grup (bukan 12 baris pertama),
    sehingga struktur grup tetap ada dan validasi per rotasi tidak kosong."""
    parts = []
    for (d, f), g in master.groupby(["dialek", "fold"]):
        groups = sorted(g["group"].unique())
        per = max(1, -(-int(n_per_dialect_fold) // len(groups)))
        parts.append(g.sort_values("utt_id").groupby("group", sort=True).head(per))
    return pd.concat(parts).sort_values("utt_id").reset_index(drop=True)


# ----------------------------------------------------------------------------- pairs (Setting S)
def build_pairs(rows: pd.DataFrame):
    """Pasangan Setting S untuk baris train/val, sesuai blueprint bagian 6:
       s->t (t!=s): teks_dialek -> target_t
       s->ind     : teks_dialek -> teks_indonesia
       ind->t     : teks_indonesia -> target_t, atau teks_dialek bila t == s."""
    out = []
    for r in rows.itertuples(index=False):
        rd = r._asdict()
        s = rd["dialek"]
        for t in DIALECTS:
            if t != s:
                out.append((rd["utt_id"], rd["group"], s, t, "s2t", rd["teks_dialek"], rd[tgt_col(t)]))
        out.append((rd["utt_id"], rd["group"], s, "ind", "s2id", rd["teks_dialek"], rd["teks_indonesia"]))
        for t in DIALECTS:
            tgt = rd["teks_dialek"] if t == s else rd[tgt_col(t)]
            out.append((rd["utt_id"], rd["group"], "ind", t, "id2t", rd["teks_indonesia"], tgt))
    df = pd.DataFrame(out, columns=["utt_id", "group", "src_lang", "tgt_lang", "pair_type", "src_text", "tgt_text"])
    df.insert(0, "pair_id", df["utt_id"] + "|" + df["src_lang"] + ">" + df["tgt_lang"])
    return df


def build_test_table(rows: pd.DataFrame):
    cols = ["utt_id", "dialek", "group", "fold", "teks_dialek", "teks_indonesia"] + [tgt_col(d) for d in DIALECTS]
    return rows[cols].copy()


def test_directions(test: pd.DataFrame):
    """Item uji direct: setiap baris sumber s menghasilkan 5 arah s->t (t != s)."""
    out = []
    for r in test.itertuples(index=False):
        rd = r._asdict()
        for t in DIALECTS:
            if t != rd["dialek"]:
                out.append({"key": f"{rd['utt_id']}|{rd['dialek']}>{t}", "utt_id": rd["utt_id"], "group": rd["group"],
                            "fold": rd["fold"], "src": rd["dialek"], "tgt": t, "src_text": rd["teks_dialek"],
                            "ref": rd[tgt_col(t)], "ind_ref": rd["teks_indonesia"]})
    return pd.DataFrame(out)