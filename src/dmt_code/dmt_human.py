# ═════════ MODUL dmt_human.py — Gerbang lembar penutur, kesepakatan, Swadesh, ekspor & analisis human eval / kata lokal ═════════
"""dmt_human — lembar penutur: gerbang provenance, kesepakatan antarpenilai, kedekatan leksikal
Swadesh (H2), ekspor lembar human evaluation NLLB (blind, acak) dan lembar kata lokal (H3),
serta analisis isian yang dikembalikan penutur.

Semua analisis yang memakai isian penutur hanya berjalan untuk dialek yang provenance-nya
dikonfirmasi peneliti di CONFIG (human.sheets_provenance_confirmed / human.returns_confirmed)."""
from __future__ import annotations

import re
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from dmt_core import LOG, atomic_write_csv, atomic_write_json, read_json, StepBlocked, stable_hash
from dmt_data import DIALECTS, FULL, NAMES, read_sheet_workbook

UNKNOWN = {"TIDAK TAHU", "TIDAK ADA PADANAN", ""}


# ----------------------------------------------------------------------------- agreement
def cohen_kappa(a, b, labels=None, weights=None):
    a, b = list(a), list(b)
    labels = sorted(set(a) | set(b)) if labels is None else list(labels)
    k = len(labels)
    if k < 2 or not a:
        return float("nan")
    ix = {l: i for i, l in enumerate(labels)}
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[ix[x], ix[y]] += 1
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    if weights is None:
        W = 1 - np.eye(k)
    else:
        g = np.arange(k)
        W = (g[:, None] - g[None, :]) ** 2 / (k - 1) ** 2 if weights == "quadratic" else np.abs(g[:, None] - g[None, :]) / (k - 1)
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def confirmed_dialects(cfg, key="sheets_provenance_confirmed"):
    conf = cfg["human"].get(key, {}) or {}
    return [d for d in DIALECTS if conf.get(d) is True]


def load_confirmed_sheets(input_dir, cfg):
    dl = confirmed_dialects(cfg)
    if not dl:
        raise StepBlocked("belum ada dialek dengan human.sheets_provenance_confirmed=True. Audit menunjukkan indikasi "
                          "lembar BUKAN isian manusia; konfirmasi per dialek setelah lembar benar-benar diisi penutur.")
    out = {}
    for d in dl:
        for r in ("P1", "P2"):
            p = Path(input_dir) / "speaker_evaluation" / f"lembar_{d}_{r}.xlsx"
            if p.exists():
                out[(d, r)] = read_sheet_workbook(p, d)[0]
    return dl, out


def sheet_agreement(sheets, dialects):
    rows = []
    for d in dialects:
        if (d, "P1") not in sheets or (d, "P2") not in sheets:
            rows.append({"dialek": d, "item": "semua", "catatan": "hanya satu penilai: kesepakatan tidak dihitung"})
            continue
        A, B = sheets[(d, "P1")], sheets[(d, "P2")]
        specs = [("1_Verifikasi", "dialek_wajar", ["Tidak", "Sebagian", "Ya"], "linear"),
                 ("3_KataLokal", "status", ["Ada", "Tidak ada", "Tidak yakin"], None),
                 ("4_CekTerjemahan", "kewajaran_1_5", list("12345"), "quadratic"),
                 ("4_CekTerjemahan", "kesesuaian_dialek_1_5", list("12345"), "quadratic"),
                 ("4_CekTerjemahan", "makna_sesuai", ["Tidak", "Sebagian", "Ya"], "linear")]
        for sh, col, labels, w in specs:
            a, b = A.get(sh), B.get(sh)
            if a is None or b is None or col not in a or col not in b:
                continue
            m = a[["utt_id", col]].merge(b[["utt_id", col]], on="utt_id", suffixes=("_1", "_2"))
            m = m[m[col + "_1"].isin(labels) & m[col + "_2"].isin(labels)]
            rows.append({"dialek": d, "item": f"{sh}.{col}", "n": len(m),
                         "persen_sama": float((m[col + "_1"] == m[col + "_2"]).mean()) if len(m) else np.nan,
                         "kappa": cohen_kappa(m[col + "_1"], m[col + "_2"], labels, w), "bobot": w or "nominal"})
        sa, sb = A.get("2_Swadesh"), B.get("2_Swadesh")
        if sa is not None and sb is not None:
            c = f"bentuk_{FULL[d]}"
            m = sa[["konsep_indonesia", c]].merge(sb[["konsep_indonesia", c]], on="konsep_indonesia", suffixes=("_1", "_2"))
            m = m[~m[c + "_1"].str.upper().isin(UNKNOWN) & ~m[c + "_2"].str.upper().isin(UNKNOWN)]
            rows.append({"dialek": d, "item": "2_Swadesh.bentuk", "n": len(m),
                         "persen_sama": float((m[c + "_1"].str.lower() == m[c + "_2"].str.lower()).mean()) if len(m) else np.nan,
                         "kappa": np.nan, "bobot": "-"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Swadesh proximity
def _forms(cell_main, cell_var):
    out = set()
    for cell in (cell_main, cell_var):
        for part in re.split(r"[;,/]", str(cell or "")):
            part = re.sub(r"\(.*?\)", "", part).strip().lower()
            part = re.sub(r"\s+", " ", part)
            if part and part.upper() not in UNKNOWN:
                out.add(part)
    return out


def _lev_sim(a, b):
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return 1 - prev[lb] / max(la, lb)


def swadesh_proximity(sheets, dialects):
    """Kedekatan leksikal per pasangan dialek: proporsi konsep dengan bentuk yang sama (setelah
    normalisasi huruf/spasi; bentuk utama + variasi dari P1 dan P2), dan rata-rata kemiripan
    Levenshtein ternormalisasi. Konsep TIDAK TAHU/TIDAK ADA PADANAN dikeluarkan."""
    forms = {}
    for d in dialects:
        f = {}
        for r in ("P1", "P2"):
            sh = sheets.get((d, r), {}).get("2_Swadesh")
            if sh is None:
                continue
            c = f"bentuk_{FULL[d]}"
            for _, row in sh.iterrows():
                f.setdefault(row["konsep_indonesia"], set()).update(_forms(row.get(c), row.get("variasi_lain")))
        forms[d] = {k: v for k, v in f.items() if v}
    rows = []
    for a, b in itertools.combinations(dialects, 2):
        common = sorted(set(forms[a]) & set(forms[b]))
        same = [bool(forms[a][k] & forms[b][k]) for k in common]
        lev = [max(_lev_sim(x, y) for x in forms[a][k] for y in forms[b][k]) for k in common]
        rows.append({"d1": a, "d2": b, "n_konsep": len(common), "prop_bentuk_sama": float(np.mean(same)) if common else np.nan,
                     "mean_lev_sim": float(np.mean(lev)) if common else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- export human eval
def _xlsx_write(path, sheets: dict, validations=None, widths=None, readme_lines=None):
    import openpyxl
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.styles import Font, Alignment
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    if readme_lines:
        ws = wb.create_sheet("Petunjuk")
        for i, ln in enumerate(readme_lines, 1):
            ws.cell(i, 1, ln).alignment = Alignment(wrap_text=True)
        ws.column_dimensions["A"].width = 120
    for name, df in sheets.items():
        ws = wb.create_sheet(name)
        ws.append(list(df.columns))
        for c in ws[1]:
            c.font = Font(bold=True)
        for row in df.itertuples(index=False):
            ws.append(list(row))
        for col, w in (widths or {}).get(name, {}).items():
            ws.column_dimensions[col].width = w
        for rng, opts in (validations or {}).get(name, {}).items():
            dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(rng)
        ws.freeze_panes = "A2"
    tmp = Path(path).with_suffix(".tmp.xlsx")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(tmp)
    tmp.replace(path)


def export_human_eval(pred_csvs, out_dir, cfg):
    """Sampel blind & acak dari keluaran NLLB (seed tertentu) untuk tiap dialek target."""
    hc = cfg["human"]
    pred = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in pred_csvs], ignore_index=True)
    rng = np.random.default_rng(int(hc["sample_seed"]))
    n_per_src = int(hc["n_items_per_source_per_target"])
    keys_rows, files = [], []
    sampled_src = []
    for t in DIALECTS:
        items = []
        for s in DIALECTS:
            if s == t:
                continue
            cand = sorted(pred.loc[(pred["src"] == s) & (pred["tgt"] == t) & (pred["mode"] == "direct"), "key"].unique())
            pick = rng.choice(len(cand), size=min(n_per_src, len(cand)), replace=False)
            items += [cand[i] for i in sorted(pick)]
        sub = pred[pred["key"].isin(items)].copy()
        sub = sub.sample(frac=1.0, random_state=int(rng.integers(1e9))).reset_index(drop=True)
        sub["item_id"] = [f"{t}-{i+1:03d}" for i in range(len(sub))]
        for r in sub.itertuples():
            keys_rows.append({"item_id": r.item_id, "key": r.key, "utt_id": r.utt_id, "group": r.group, "fold": r.fold,
                              "src": r.src, "tgt": r.tgt, "mode": r.mode, "hyp": r.hyp,
                              "identik_dengan_pasangannya": False})
            sampled_src.append((r.utt_id, r.src))
        sheet = pd.DataFrame({"item_id": sub["item_id"], "acuan_makna_indonesia": sub["ind_ref"], "terjemahan": sub["hyp"],
                              "adequacy_1_5": "", "fluency_1_5": "", "dialect_fidelity_1_5": "", "catatan": ""})
        readme = [f"LEMBAR HUMAN EVALUATION — dialek target {NAMES[t]} ({t})",
                  "Nilai setiap terjemahan secara mandiri. Jangan berdiskusi dengan penilai lain sebelum lembar dikumpulkan.",
                  "adequacy: seberapa lengkap makna 'acuan_makna_indonesia' tersampaikan (1 = tidak sama sekali, 5 = lengkap).",
                  f"fluency: seberapa wajar kalimat sebagai tuturan (1 = sangat tidak wajar, 5 = sangat wajar).",
                  f"dialect_fidelity: seberapa sesuai dengan dialek {NAMES[t]} (1 = bukan dialek ini, 5 = sangat sesuai).",
                  "Asal sistem sengaja tidak ditampilkan. Jangan memakai alat bantu AI untuk mengisi."]
        for r in ("P1", "P2"):
            p = Path(out_dir) / f"humeval_{t}_{r}.xlsx"
            _xlsx_write(p, {"Penilaian": sheet}, {"Penilaian": {f"D2:F{len(sheet)+1}": list("12345")}},
                        {"Penilaian": {"A": 10, "B": 60, "C": 60, "G": 30}}, readme)
            files.append(p.name)
    key = pd.DataFrame(keys_rows)
    pairs = key.pivot_table(index="key", columns="mode", values="hyp", aggfunc="first")
    same = set(pairs.index[pairs.get("direct") == pairs.get("pivot")]) if {"direct", "pivot"} <= set(pairs.columns) else set()
    key["identik_dengan_pasangannya"] = key["key"].isin(same)
    atomic_write_csv(key, Path(out_dir) / "KUNCI_humeval_JANGAN_DIBAGIKAN.csv")
    # lembar kata lokal tahap A (penutur dialek sumber menandai ungkapan lokal pada item sampel)
    master_cols = pred.drop_duplicates("utt_id").set_index("utt_id")
    src_items = pd.DataFrame(sorted(set(sampled_src)), columns=["utt_id", "src"])
    for s in DIALECTS:
        ids = src_items.loc[src_items["src"] == s, "utt_id"]
        sh = pd.DataFrame({"utt_id": ids.values, "teks_dialek": master_cols.loc[ids, "src_text"].values,
                           "teks_indonesia": master_cols.loc[ids, "ind_ref"].values, "status": "",
                           "kata_lokal_1": "", "kata_lokal_2": "", "kata_lokal_3": "",
                           "makna_indonesia_1": "", "makna_indonesia_2": "", "makna_indonesia_3": ""})
        readme = [f"LEMBAR KATA LOKAL TAHAP A — penutur {NAMES[s]} ({s})",
                  "Tandai ungkapan yang khas dialek Anda pada teks_dialek dan tuliskan makna Indonesianya.",
                  "status: Ada / Tidak ada / Tidak yakin. Jangan menandai kata yang umum di semua dialek Jawa.",
                  "Jangan memakai alat bantu AI. Isi secara mandiri."]
        for r in ("P1", "P2"):
            p = Path(out_dir) / f"lokalA_{s}_{r}.xlsx"
            _xlsx_write(p, {"KataLokal": sh}, {"KataLokal": {f"D2:D{len(sh)+1}": ["Ada", "Tidak ada", "Tidak yakin"]}},
                        {"KataLokal": {"B": 60, "C": 60}}, readme)
            files.append(p.name)
    return files, key


# ----------------------------------------------------------------------------- returns
def find_returns(returns_dir, prefix):
    out = {}
    for p in sorted(Path(returns_dir).glob(f"{prefix}_*_P[12]*.xlsx")):
        m = re.match(rf"{prefix}_([a-z]{{3}})_(P[12])", p.name)
        if m:
            out[(m.group(1), m.group(2))] = p
    return out


def read_return(path, sheet):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows = list(wb[sheet].iter_rows(values_only=True))
    wb.close()
    df = pd.DataFrame([list(r) for r in rows[1:]], columns=[str(c) for c in rows[0]])
    return df.map(lambda v: "" if v is None else str(v).strip()) if hasattr(df, "map") else df.applymap(lambda v: "" if v is None else str(v).strip())


def analyze_human_eval(returns_dir, key_csv, cfg, stats_seed=2026, n_perm=5000):
    conf = confirmed_dialects(cfg, "returns_confirmed")
    rets = {k: v for k, v in find_returns(returns_dir, "humeval").items() if k[0] in conf}
    if not rets:
        raise StepBlocked("belum ada lembar human evaluation yang dikembalikan & dikonfirmasi (human.returns_confirmed) "
                          f"di {returns_dir}")
    key = pd.read_csv(key_csv, dtype=str, keep_default_na=False)
    frames = []
    for (t, r), p in rets.items():
        df = read_return(p, "Penilaian")
        df["rater"], df["tgt_file"] = r, t
        frames.append(df)
    rt = pd.concat(frames).merge(key, on="item_id", how="left")
    dims = ["adequacy_1_5", "fluency_1_5", "dialect_fidelity_1_5"]
    for d in dims:
        rt[d] = pd.to_numeric(rt[d], errors="coerce")
    filled = rt.dropna(subset=dims, how="all")
    means = filled.groupby(["tgt", "mode"])[dims].mean().reset_index()
    agree = []
    for t, g in filled.groupby("tgt"):
        if g["rater"].nunique() < 2:
            agree.append({"tgt": t, "catatan": "hanya satu penilai"})
            continue
        w = g.pivot_table(index="item_id", columns="rater", values=dims, aggfunc="first").dropna()
        for d in dims:
            a, b = w[(d, "P1")].astype(int).astype(str), w[(d, "P2")].astype(int).astype(str)
            agree.append({"tgt": t, "dimensi": d, "n": len(w), "kappa_quadratic": cohen_kappa(a, b, list("12345"), "quadratic")})
    # uji permutasi tingkat grup: rata-rata skor (penilai digabung) direct - pivot
    rng = np.random.default_rng(stats_seed)
    item = filled.groupby(["key", "group", "mode"])[dims].mean().reset_index()
    tests = []
    for d in dims:
        w = item.pivot_table(index=["key", "group"], columns="mode", values=d).dropna().reset_index()
        if w.empty:
            continue
        gd = w.assign(diff=w["direct"] - w["pivot"]).groupby("group")["diff"].agg(["sum", "count"])
        obs = gd["sum"].sum() / gd["count"].sum()
        null = []
        for _ in range(n_perm):
            sgn = rng.choice([-1, 1], len(gd))
            null.append((sgn * gd["sum"].values).sum() / gd["count"].sum())
        tests.append({"dimensi": d, "mean_diff_direct_minus_pivot": obs, "n_items": int(gd["count"].sum()), "n_groups": len(gd),
                      "perm_p_two_sided": float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))})
    return means, pd.DataFrame(agree), pd.DataFrame(tests)


# ----------------------------------------------------------------------------- local words (H3)
LW_STATUS = ["Bentuk sama/berkerabat", "Padanan target berbeda yang tepat", "Tidak tersampaikan"]


def export_localword_phaseB(returns_dir, key_csv, pred_csvs, out_dir, cfg):
    conf = confirmed_dialects(cfg, "returns_confirmed")
    rets = {k: v for k, v in find_returns(returns_dir, "lokalA").items() if k[0] in conf}
    if not rets:
        raise StepBlocked("lembar kata lokal tahap A belum dikembalikan/dikonfirmasi (lokalA_<dialek>_P1/P2.xlsx)")
    marks = []
    for (s, r), p in rets.items():
        df = read_return(p, "KataLokal")
        for _, row in df[df["status"] == "Ada"].iterrows():
            for i in (1, 2, 3):
                w, mng = row.get(f"kata_lokal_{i}", ""), row.get(f"makna_indonesia_{i}", "")
                if w:
                    marks.append({"utt_id": row["utt_id"], "src": s, "rater": r, "kata_lokal": w, "makna_indonesia": mng})
    marks = pd.DataFrame(marks)
    if marks.empty:
        raise StepBlocked("tidak ada ungkapan lokal yang ditandai pada tahap A")
    marks = marks.groupby(["utt_id", "src", "kata_lokal"]).agg(makna_indonesia=("makna_indonesia", lambda x: " / ".join(sorted(set(v for v in x if v)))),
                                                             ditandai_oleh=("rater", lambda x: "+".join(sorted(set(x))))).reset_index()
    key = pd.read_csv(key_csv, dtype=str, keep_default_na=False)
    pred = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in pred_csvs], ignore_index=True)
    pred = pred[pred["key"].isin(key["key"])]
    rng = np.random.default_rng(int(cfg["human"]["sample_seed"]) + 7)
    rows_key, files = [], []
    for t in DIALECTS:
        sub = pred[(pred["tgt"] == t)].pivot_table(index=["key", "utt_id", "src", "group"], columns="mode", values="hyp", aggfunc="first").reset_index()
        sub = sub.merge(marks, on=["utt_id", "src"])
        if sub.empty:
            continue
        flip = rng.integers(0, 2, len(sub)).astype(bool)
        sub["output_A"] = np.where(flip, sub["pivot"], sub["direct"])
        sub["output_B"] = np.where(flip, sub["direct"], sub["pivot"])
        sub["item_id"] = [f"B{t}-{i+1:03d}" for i in range(len(sub))]
        for r0, f in zip(sub.itertuples(), flip):
            rows_key.append({"item_id": r0.item_id, "key": r0.key, "group": r0.group, "src": r0.src, "tgt": t, "kata_lokal": r0.kata_lokal,
                             "A_adalah": "pivot" if f else "direct"})
        sheet = pd.DataFrame({"item_id": sub["item_id"], "ungkapan_sumber": sub["kata_lokal"], "makna_indonesia": sub["makna_indonesia"],
                              "output_A": sub["output_A"], "output_B": sub["output_B"],
                              "bentuk_sumber_dipakai_di_dialek_anda": "", "status_output_A": "", "status_output_B": "", "catatan": ""})
        readme = [f"LEMBAR KATA LOKAL TAHAP B — penutur {NAMES[t]} ({t})",
                  "bentuk_sumber_dipakai_di_dialek_anda: apakah ungkapan sumber (persis/berkerabat) dikenal & dipakai di dialek Anda? Ya/Tidak/Tidak yakin.",
                  "status_output: 'Bentuk sama/berkerabat' bila output memakai bentuk sumber yang memang dipakai di dialek Anda; "
                  "'Padanan target berbeda yang tepat' bila makna tersampaikan dengan kata lain yang tepat di dialek Anda; "
                  "'Tidak tersampaikan' bila maknanya hilang/salah.",
                  "Asal output A/B sengaja diacak dan tidak ditampilkan. Jangan memakai alat bantu AI."]
        n = len(sheet) + 1
        for r in ("P1", "P2"):
            p = Path(out_dir) / f"lokalB_{t}_{r}.xlsx"
            _xlsx_write(p, {"Penilaian": sheet}, {"Penilaian": {f"F2:F{n}": ["Ya", "Tidak", "Tidak yakin"], f"G2:H{n}": LW_STATUS}},
                        {"Penilaian": {"B": 25, "C": 30, "D": 50, "E": 50}}, readme)
            files.append(p.name)
    atomic_write_csv(pd.DataFrame(rows_key), Path(out_dir) / "KUNCI_lokalB_JANGAN_DIBAGIKAN.csv")
    return files


def analyze_localword(returns_dir, keyB_csv, cfg, stats_seed=2026, n_perm=5000):
    conf = confirmed_dialects(cfg, "returns_confirmed")
    rets = {k: v for k, v in find_returns(returns_dir, "lokalB").items() if k[0] in conf}
    if not rets:
        raise StepBlocked("lembar kata lokal tahap B belum dikembalikan/dikonfirmasi (lokalB_<dialek>_P1/P2.xlsx)")
    key = pd.read_csv(keyB_csv, dtype=str, keep_default_na=False)
    rows = []
    for (t, r), p in rets.items():
        df = read_return(p, "Penilaian").merge(key, on="item_id")
        for _, x in df.iterrows():
            for slot in ("A", "B"):
                st = x[f"status_output_{slot}"]
                if st not in LW_STATUS:
                    continue
                sysname = x["A_adalah"] if slot == "A" else ("pivot" if x["A_adalah"] == "direct" else "direct")
                rows.append({"item_id": x["item_id"], "key": x["key"], "tgt": t, "rater": r, "mode": sysname, "status": st,
                             "bentuk_dipakai_di_target": x["bentuk_sumber_dipakai_di_dialek_anda"],
                             "group": x["group"]})
    df = pd.DataFrame(rows)
    if df.empty:
        raise StepBlocked("lembar tahap B belum berisi penilaian yang valid")
    df["tersampaikan"] = df["status"] != "Tidak tersampaikan"
    df["bentuk_sama"] = df["status"] == LW_STATUS[0]
    summ = df.groupby(["tgt", "mode"]).agg(n=("item_id", "size"), prop_makna_tersampaikan=("tersampaikan", "mean")).reset_index()
    same = df[df["bentuk_dipakai_di_target"] == "Ya"].groupby(["tgt", "mode"]).agg(
        n_bentuk_dipakai=("item_id", "size"), prop_retensi_bentuk_sama=("bentuk_sama", "mean")).reset_index()
    summ = summ.merge(same, on=["tgt", "mode"], how="left")
    return summ, df