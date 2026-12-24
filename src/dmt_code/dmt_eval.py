# ═════════ MODUL dmt_eval.py — chrF/BLEU, copy baseline, paired bootstrap & permutasi tingkat grup, uji Mantel ═════════
"""dmt_eval — evaluasi otomatis (chrF utama, BLEU pelengkap, copy baseline), analisis sensitivitas overlap
train-test, dan uji statistik paired berbasis grup (bootstrap bertingkat per dialek sumber = inferensi utama;
permutasi tingkat grup + Holm = pendukung eksploratif); H2 pada subset dialek terverifikasi."""
from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from dmt_core import LOG, atomic_write_csv, atomic_write_json, read_json
from dmt_data import DIALECTS, FULL, normalize_text

METHODS = ["nllb", "mbart", "mt5", "moses", "qwen"]
STEP_OF = {"nllb": "step_04_nllb", "mbart": "step_05_mbart", "mt5": "step_06_mt5", "moses": "step_07_moses", "qwen": "step_08_qwen"}
DIRECTIONS = [(s, t) for s in DIALECTS for t in DIALECTS if s != t]


def metrics():
    import sacrebleu
    from sacrebleu.metrics import CHRF, BLEU
    return {"chrf": CHRF(), "bleu": BLEU()}, sacrebleu.__version__


class StatScorer:
    """Statistik per kalimat yang dapat dijumlahkan -> skor korpus. Memakai API sacrebleu;
    divalidasi terhadap corpus_score, jika gagal jatuh ke perhitungan ulang penuh."""

    def __init__(self, metric):
        self.m = metric

    def sent_stats(self, hyps, refs):
        st = self.m._extract_corpus_statistics(list(hyps), [list(refs)])
        arr = np.asarray(st, dtype=np.float64)
        full = self.m.corpus_score(list(hyps), [list(refs)]).score
        if abs(self.score(arr.sum(0)) - full) > 1e-6:
            raise RuntimeError("statistik sacrebleu tidak konsisten dengan corpus_score")
        return arr

    def score(self, summed):
        vals = [int(round(x)) for x in summed]
        return float(self.m._compute_score_from_stats(vals).score)


def load_predictions(ckpt_root, cfg):
    frames = []
    for meth in METHODS:
        d = Path(ckpt_root) / STEP_OF[meth] / "units"
        for p in sorted(d.glob("*/predictions.csv")):
            rec = read_json(p.parent / "_UNIT.json", {})
            if rec.get("status") != "COMPLETED":
                continue
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
            params = rec.get("params", {})
            df["method"] = meth
            df["rotation"] = str(params.get("rotation"))
            df["seed"] = str(params.get("seed", "na"))
            frames.append(df)
    if not frames:
        raise RuntimeError("tidak ada prediksi")
    pred = pd.concat(frames, ignore_index=True)
    # copy baseline: keluaran = teks sumber (sekali per rotasi; tidak bergantung seed)
    base = pred[(pred["method"] == pred["method"].iloc[0]) & (pred["mode"] == "direct")]
    base = base[base["seed"] == base["seed"].iloc[0]].copy()
    base["method"], base["mode"], base["seed"], base["hyp"] = "copy", "copy", "na", base["src_text"]
    return pd.concat([pred, base], ignore_index=True)


def check_completeness(pred, cfg):
    problems = []
    for meth in METHODS:
        seeds = ["na"] if meth == "moses" else [str(s) for s in (cfg["seeds"][:1] if meth == "qwen" else cfg["seeds"])]
        for k in ("1", "2", "3"):
            for sd in seeds:
                sub = pred[(pred["method"] == meth) & (pred["rotation"] == k) & (pred["seed"] == sd)]
                if sub.empty:
                    problems.append(f"{meth} r{k} s{sd}: tidak ada prediksi")
                    continue
                dk = set(sub.loc[sub["mode"] == "direct", "key"])
                pk = set(sub.loc[sub["mode"] == "pivot", "key"])
                if dk != pk:
                    problems.append(f"{meth} r{k} s{sd}: item direct != pivot")
    return problems


# ----------------------------------------------------------------------------- tumpang-tindih train-test (analisis sensitivitas)
VARIANTS = ("all", "clean", "clean_strict")


def _norm_key(s):
    return normalize_text(str(s)).casefold()


def overlap_flags_for_rotation(master, split_tbl):
    """Penanda tumpang-tindih item TEST dengan data TRAIN pada satu rotasi.
    repeat_source_train     : teks dialek sumber (dialek yang sama) identik dengan teks sumber di train.
    repeat_indonesian_train : versi Indonesia identik dengan versi Indonesia di train.
    Juga mengembalikan himpunan bentuk teks train per dialek (untuk penanda referensi, per arah)."""
    m = master.merge(split_tbl[["utt_id", "split"]], on="utt_id", validate="one_to_one")
    train = m[m["split"] == "train"]
    test = m[m["split"] == "test"].copy()
    src_forms = set(zip(train["dialek"], train["teks_dialek"].map(_norm_key)))
    ind_forms = set(train["teks_indonesia"].map(_norm_key))
    test["repeat_source_train"] = [int((d, _norm_key(x)) in src_forms) for d, x in zip(test["dialek"], test["teks_dialek"])]
    test["repeat_indonesian_train"] = test["teks_indonesia"].map(lambda x: int(_norm_key(x) in ind_forms))
    ref_forms = {}
    for d in DIALECTS:
        col = f"target_{FULL[d]}"
        forms = set(train.loc[train["dialek"] == d, "teks_dialek"].map(_norm_key))
        forms |= set(train.loc[train["dialek"] != d, col].map(_norm_key))
        ref_forms[d] = forms
    return test[["utt_id", "repeat_source_train", "repeat_indonesian_train"]], ref_forms


def attach_overlap_flags(pred, split_dir):
    """Tambahkan kolom repeat_source_train, repeat_indonesian_train (per item) dan repeat_reference_train
    (per item-arah: referensi target identik dengan teks dialek target di train). Tidak mengubah skor utama."""
    split_dir = Path(split_dir)
    master = pd.read_csv(split_dir / "master_for_splits.csv", dtype=str, keep_default_na=False)
    pred = pred.copy()
    for c in ("repeat_source_train", "repeat_indonesian_train", "repeat_reference_train"):
        pred[c] = 0
    for k in sorted(pred["rotation"].unique()):
        tbl = pd.read_csv(split_dir / f"split_r{k}.csv", dtype=str, keep_default_na=False)
        flags, ref_forms = overlap_flags_for_rotation(master, tbl)
        fm = flags.set_index("utt_id")
        mask = pred["rotation"] == k
        sub = pred.loc[mask]
        missing = set(sub["utt_id"]) - set(fm.index)
        if missing:
            raise RuntimeError(f"rotasi {k}: {len(missing)} utt_id prediksi tidak ada di tabel test (contoh {sorted(missing)[:3]})")
        pred.loc[mask, "repeat_source_train"] = sub["utt_id"].map(fm["repeat_source_train"]).astype(int).values
        pred.loc[mask, "repeat_indonesian_train"] = sub["utt_id"].map(fm["repeat_indonesian_train"]).astype(int).values
        pred.loc[mask, "repeat_reference_train"] = [int(_norm_key(r) in ref_forms[t]) for r, t in zip(sub["ref"], sub["tgt"])]
    return pred


def filter_variant(pred, variant):
    """all = seluruh item test (analisis utama); clean = tanpa item yang sumber/Indonesia-nya muncul di train;
    clean_strict = clean + referensi target tidak muncul sebagai teks dialek target di train.
    Penanda sama untuk direct dan pivot pada item yang sama, sehingga pasangan terjaga."""
    if variant == "all":
        return pred
    need = {"repeat_source_train", "repeat_indonesian_train", "repeat_reference_train"}
    if need - set(pred.columns):
        raise RuntimeError("penanda overlap belum ada pada prediksi (jalankan ulang tahap 09)")
    keep = pred[["repeat_source_train", "repeat_indonesian_train"]].astype(int).max(axis=1).eq(0)
    if variant == "clean_strict":
        keep &= pred["repeat_reference_train"].astype(int).eq(0)
    elif variant != "clean":
        raise ValueError(f"variant tidak dikenal: {variant}")
    return pred[keep]


def sensitivity_tables(pred):
    """Skor direct/pivot pada seluruh item vs subset tanpa overlap train-test, plus ringkasan overlap."""
    mets, _ = metrics()
    rows, counts = [], []
    for variant in VARIANTS:
        sub = filter_variant(pred, variant)
        d = sub[sub["mode"] == "direct"]
        base = d[d["method"] == d["method"].iloc[0]]
        base = base[base["seed"] == base["seed"].iloc[0]].drop_duplicates(["rotation", "key"])
        counts.append({"variant": variant, "n_item_directions": int(len(base)), "n_items": int(base["utt_id"].nunique())})
        for (meth, seed, mode, s, t), g in sub.groupby(["method", "seed", "mode", "src", "tgt"]):
            rows.append({"variant": variant, "method": meth, "seed": seed, "mode": mode, "src": s, "tgt": t, "n": len(g),
                         "chrf": mets["chrf"].corpus_score(g["hyp"].tolist(), [g["ref"].tolist()]).score,
                         "bleu": mets["bleu"].corpus_score(g["hyp"].tolist(), [g["ref"].tolist()]).score})
    by_dir = pd.DataFrame(rows)
    keys = ["variant", "method", "seed", "mode"]
    macro = by_dir.groupby(keys)[["chrf", "bleu"]].mean().reset_index()
    macro["n_directions"] = by_dir.groupby(keys).size().values
    avg = macro[macro["mode"].isin(["direct", "pivot"])].groupby(["variant", "method", "mode"])[["chrf", "bleu"]].mean().reset_index()
    wide = avg.pivot_table(index=["variant", "method"], columns="mode", values=["chrf", "bleu"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    for m in ("chrf", "bleu"):
        wide[f"{m}_delta"] = wide[f"{m}_direct"] - wide[f"{m}_pivot"]
    cnt = pd.DataFrame(counts)
    wide = wide.merge(cnt, on="variant")
    full = float(cnt.loc[cnt["variant"] == "all", "n_item_directions"].iloc[0])
    wide["share_of_all_items"] = wide["n_item_directions"] / full if full else np.nan
    # ringkasan overlap per rotasi x dialek sumber (tingkat item) dan per arah (tingkat referensi)
    d = pred[pred["mode"] == "direct"]
    item = d.drop_duplicates(["rotation", "utt_id"])
    ov_item = item.groupby(["rotation", "src"]).agg(
        n_test_items=("utt_id", "size"),
        n_repeat_source=("repeat_source_train", lambda x: int(x.astype(int).sum())),
        n_repeat_indonesian=("repeat_indonesian_train", lambda x: int(x.astype(int).sum()))).reset_index()
    either = item.assign(e=item[["repeat_source_train", "repeat_indonesian_train"]].astype(int).max(axis=1)).groupby(["rotation", "src"])["e"].sum().values
    ov_item["n_excluded_in_clean"] = either.astype(int)
    ov_item["pct_excluded_in_clean"] = (100 * ov_item["n_excluded_in_clean"] / ov_item["n_test_items"]).round(2)
    refs = d[d["method"] == d["method"].iloc[0]]
    refs = refs[refs["seed"] == refs["seed"].iloc[0]].drop_duplicates(["rotation", "key"])
    ov_ref = refs.groupby(["rotation", "src", "tgt"]).agg(
        n=("key", "size"), n_reference_in_train=("repeat_reference_train", lambda x: int(x.astype(int).sum()))).reset_index()
    ov_ref["pct_reference_in_train"] = (100 * ov_ref["n_reference_in_train"] / ov_ref["n"]).round(2)
    return {"sensitivity_by_direction_pooled": by_dir, "sensitivity_macro": macro, "sensitivity_delta_summary": wide,
            "overlap_summary": ov_item, "overlap_reference_summary": ov_ref}


def dialect_tables(tables):
    """Rangkuman per dialek sumber, per dialek target, dan per arah (rata-rata antar-seed)."""
    p = tables["by_direction_pooled"]
    p = p[p["mode"].isin(["direct", "pivot"])]
    out = {}

    def widen(df, idx):
        w = df.pivot_table(index=idx, columns="mode", values=["chrf", "bleu"])
        w.columns = [f"{a}_{b}" for a, b in w.columns]
        w = w.reset_index()
        for m in ("chrf", "bleu"):
            w[f"{m}_delta"] = w[f"{m}_direct"] - w[f"{m}_pivot"]
        return w

    for axis, name in (("src", "by_source_dialect"), ("tgt", "by_target_dialect")):
        g = p.groupby(["method", "mode", "seed", axis])[["chrf", "bleu"]].mean().reset_index()
        g = g.groupby(["method", "mode", axis])[["chrf", "bleu"]].mean().reset_index()
        out[name] = widen(g, ["method", axis]).rename(columns={axis: "dialect"})
    d = p.groupby(["method", "mode", "src", "tgt"])[["chrf", "bleu"]].mean().reset_index()
    out["delta_by_direction"] = widen(d, ["method", "src", "tgt"])
    return out


def fold_size_tables(master):
    """Ukuran fold (blueprint bagian 2 dan 7: laporkan ukuran fold dan hasil per fold)."""
    agg = dict(rows=("utt_id", "size"), groups=("group", "nunique"), videos=("id_video", "nunique"), speakers=("id_speaker", "nunique"))
    g = master.groupby(["fold", "dialek"]).agg(**agg).reset_index()
    t = master.groupby("fold").agg(**agg).reset_index()
    t["dialek"] = "ALL"
    return pd.concat([g, t], ignore_index=True).sort_values(["fold", "dialek"]).reset_index(drop=True)


def score_tables(pred, cfg):
    mets, ver = metrics()
    rows = []
    for (meth, seed, mode, rot, s, t), g in pred.groupby(["method", "seed", "mode", "rotation", "src", "tgt"]):
        rows.append({"method": meth, "seed": seed, "mode": mode, "rotation": rot, "src": s, "tgt": t, "n": len(g),
                     "chrf": mets["chrf"].corpus_score(g["hyp"].tolist(), [g["ref"].tolist()]).score,
                     "bleu": mets["bleu"].corpus_score(g["hyp"].tolist(), [g["ref"].tolist()]).score})
    by_fold = pd.DataFrame(rows)
    rows = []
    for (meth, seed, mode, s, t), g in pred.groupby(["method", "seed", "mode", "src", "tgt"]):
        rows.append({"method": meth, "seed": seed, "mode": mode, "src": s, "tgt": t, "n": len(g),
                     "chrf": mets["chrf"].corpus_score(g["hyp"].tolist(), [g["ref"].tolist()]).score,
                     "bleu": mets["bleu"].corpus_score(g["hyp"].tolist(), [g["ref"].tolist()]).score})
    pooled = pd.DataFrame(rows)
    macro_fold = by_fold.groupby(["method", "seed", "mode", "rotation"])[["chrf", "bleu"]].mean().reset_index()
    macro_fold["n_directions"] = by_fold.groupby(["method", "seed", "mode", "rotation"]).size().values
    macro_pooled = pooled.groupby(["method", "seed", "mode"])[["chrf", "bleu"]].mean().reset_index()
    macro_pooled["n_directions"] = pooled.groupby(["method", "seed", "mode"]).size().values
    seed_summary = macro_pooled.groupby(["method", "mode"]).agg(chrf_mean=("chrf", "mean"), chrf_sd=("chrf", "std"),
                                                                 bleu_mean=("bleu", "mean"), bleu_sd=("bleu", "std"),
                                                                 n_seeds=("seed", "nunique")).reset_index()
    # pivot tahap-1 (sumber -> Indonesia) sebagai diagnostik
    st1 = pred[pred["mode"] == "pivot"].drop_duplicates(["method", "seed", "rotation", "utt_id"])
    rows = []
    for (meth, seed, s), g in st1.groupby(["method", "seed", "src"]):
        rows.append({"method": meth, "seed": seed, "src": s, "n": len(g),
                     "chrf_vs_teks_indonesia": mets["chrf"].corpus_score(g["pivot_ind_hyp"].tolist(), [g["ind_ref"].tolist()]).score})
    stage1 = pd.DataFrame(rows)
    sig = {"chrf": str(mets["chrf"].get_signature()), "bleu": str(mets["bleu"].get_signature()), "sacrebleu": ver}
    return {"by_direction_fold": by_fold, "by_direction_pooled": pooled, "macro_by_fold": macro_fold,
            "macro_pooled": macro_pooled, "macro_seed_summary": seed_summary, "pivot_stage1": stage1}, sig


# ----------------------------------------------------------------------------- statistics
def _chrf_vec_avgF(S, beta=2.0):
    """chrF dari statistik (n x 3*order): rata-rata F per orde yang efektif."""
    S = np.asarray(S, dtype=np.float64)
    k = S.shape[-1] // 3
    nh, nr, m = S[..., 0::3], S[..., 1::3], S[..., 2::3]
    eps = 1e-16
    prec = np.where(nh > 0, m / np.maximum(nh, 1), eps)
    rec = np.where(nr > 0, m / np.maximum(nr, 1), eps)
    f2 = beta ** 2
    den = f2 * prec + rec
    f = np.where(den > 0, (1 + f2) * prec * rec / np.where(den > 0, den, 1), eps)
    eff = ((nh > 0) & (nr > 0)).sum(-1)
    return np.where(eff > 0, 100 * f.sum(-1) / np.maximum(eff, 1), 0.0)


def _chrf_vec_avgPR(S, beta=2.0):
    """chrF dari statistik: F dari rata-rata presisi & recall per orde efektif."""
    S = np.asarray(S, dtype=np.float64)
    nh, nr, m = S[..., 0::3], S[..., 1::3], S[..., 2::3]
    ok = (nh > 0) & (nr > 0)
    prec = np.where(ok, m / np.maximum(nh, 1), 0.0)
    rec = np.where(ok, m / np.maximum(nr, 1), 0.0)
    eff = ok.sum(-1)
    ap, ar = prec.sum(-1) / np.maximum(eff, 1), rec.sum(-1) / np.maximum(eff, 1)
    f2 = beta ** 2
    den = f2 * ap + ar
    return np.where((eff > 0) & (den > 0), 100 * (1 + f2) * ap * ar / np.where(den > 0, den, 1), 0.0)


def _bleu_vec(S):
    """BLEU (smoothing 'exp', max order 4) dari statistik [sys_len, ref_len, correct1-4, total1-4]."""
    S = np.asarray(S, dtype=np.float64)
    sys_len, ref_len = S[..., 0], S[..., 1]
    correct, total = S[..., 2:6], S[..., 6:10]
    zero = correct == 0
    smooth = np.cumprod(np.where(zero, 2.0, 1.0), axis=-1)
    prec = np.where(zero, 100.0 / (smooth * np.maximum(total, 1)), 100.0 * correct / np.maximum(total, 1))
    prec = np.where(total > 0, prec, 0.0)
    with np.errstate(divide="ignore"):
        logp = np.where(prec > 0, np.log(np.maximum(prec, 1e-300)), -np.inf).mean(-1)
    bp = np.where(sys_len >= ref_len, 1.0, np.exp(1 - ref_len / np.maximum(sys_len, 1)))
    bp = np.where(sys_len > 0, bp, 0.0)
    return np.where(np.isfinite(logp), bp * np.exp(logp), 0.0)


class VecScorer:
    """Skor korpus tervektorisasi dari statistik sacrebleu. Rumus dipilih dengan MENCOCOKKAN ke
    sacrebleu._compute_score_from_stats pada data nyata; jika tidak ada yang cocok dipakai jalur
    lambat (sacrebleu langsung) sehingga hasil selalu identik dengan sacrebleu."""

    def __init__(self, metric, name):
        self.m, self.name = metric, name
        self.slow = StatScorer(metric)
        self.fn = None

    def calibrate(self, stats_list):
        cands = [_chrf_vec_avgF, _chrf_vec_avgPR] if self.name == "chrf" else [_bleu_vec]
        tests = [s for s in stats_list[:40]]
        ref = np.array([self.slow.score(s) for s in tests])
        for c in cands:
            with np.errstate(all="ignore"):
                ok = np.allclose(c(np.vstack(tests)), ref, atol=1e-6)
            if ok:
                self.fn = c
                LOG.info("  skor %s tervektorisasi cocok dengan sacrebleu (%s)", self.name, c.__name__)
                return
        LOG.warning("  rumus vektor %s tidak cocok dengan sacrebleu versi ini -> jalur lambat (hasil tetap benar)", self.name)

    def __call__(self, S):
        S = np.atleast_2d(S)
        if self.fn is not None:
            with np.errstate(all="ignore"):
                return self.fn(S)
        return np.array([self.slow.score(row) for row in S])


def _group_sums(pred_ms, scorer, groups_by_src):
    """Untuk satu (method, seed, mode): matriks jumlah statistik per grup untuk tiap arah."""
    out = {}
    for (s, t), g in pred_ms.groupby(["src", "tgt"]):
        g = g.sort_values("key")
        st = scorer.sent_stats(g["hyp"].tolist(), g["ref"].tolist())
        glist = groups_by_src[s]
        idx = {gr: i for i, gr in enumerate(glist)}
        M = np.zeros((len(glist), st.shape[1]))
        np.add.at(M, [idx[x] for x in g["group"]], st)
        out[(s, t)] = M
    return out


def holm_adjust(p):
    """Koreksi Holm–Bonferroni (NaN dilewati)."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, run = len(order), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def paired_group_tests(pred, cfg, metric_name="chrf", variant="all"):
    """Direct vs pivot per metode, pada item test yang sama.
    INFERENSI UTAMA (H1): paired bootstrap tingkat grup, diresample bertingkat per dialek sumber -> CI 95%.
    PENDUKUNG (eksploratif): uji permutasi tingkat grup (label direct/pivot ditukar untuk seluruh kalimat dalam
    satu grup) + koreksi Holm antar metode. Dapat dimatikan dengan eval.run_permutation=False.
    Statistik: rata-rata (atas seed) dari macro-average 30 arah selisih skor korpus direct - pivot.
    variant: all | clean | clean_strict (lihat filter_variant); inferensi kondisional pada model yang sudah dilatih."""
    pred = filter_variant(pred, variant)
    mets, _ = metrics()
    scorer = StatScorer(mets[metric_name])
    vs = VecScorer(mets[metric_name], metric_name)
    ec = cfg["eval"]
    B, P = int(ec["bootstrap_n"]), int(ec["permutation_n"])
    run_perm = bool(ec.get("run_permutation", True))
    rng = np.random.default_rng(int(ec["stats_seed"]))
    present = set(zip(pred["src"], pred["tgt"]))
    if any(d not in present for d in DIRECTIONS):
        LOG.warning("  variant %s: tidak seluruh 30 arah punya item -> uji dilewati", variant)
        return pd.DataFrame(), pd.DataFrame()
    groups_by_src = {s: sorted(pred.loc[pred["src"] == s, "group"].unique()) for s in DIALECTS}
    ng = {s: len(groups_by_src[s]) for s in DIALECTS}
    summary, per_dir = [], []
    # bobot bootstrap & flip permutasi sama untuk semua metode (perbandingan sebanding)
    Wb = {s: np.stack([np.bincount(rng.integers(0, ng[s], ng[s]), minlength=ng[s]) for _ in range(B)]).astype(float) for s in DIALECTS}
    Fp = {s: rng.integers(0, 2, (P, ng[s])).astype(float) for s in DIALECTS} if run_perm else None
    for meth in METHODS:
        sub = pred[pred["method"] == meth]
        seeds = sorted(sub["seed"].unique())
        if not seeds:
            continue
        D = {sd: _group_sums(sub[(sub["seed"] == sd) & (sub["mode"] == "direct")], scorer, groups_by_src) for sd in seeds}
        Pv = {sd: _group_sums(sub[(sub["seed"] == sd) & (sub["mode"] == "pivot")], scorer, groups_by_src) for sd in seeds}
        if vs.fn is None:
            vs.calibrate([m.sum(0) for m in list(D[seeds[0]].values()) + list(Pv[seeds[0]].values())] +
                         [m[i] for m in D[seeds[0]].values() for i in range(min(2, len(m)))])

        def deltas(sd, W=None, F=None):
            """-> array (n_rep, 30) selisih per arah."""
            cols = []
            for (s, t) in DIRECTIONS:
                dm, pm = D[sd][(s, t)], Pv[sd][(s, t)]
                if W is not None:
                    dsum, psum = W[s] @ dm, W[s] @ pm
                elif F is not None:
                    f = F[s]
                    dsum = (1 - f) @ dm + f @ pm
                    psum = (1 - f) @ pm + f @ dm
                else:
                    dsum, psum = dm.sum(0, keepdims=True), pm.sum(0, keepdims=True)
                cols.append(vs(dsum) - vs(psum))
            return np.stack(cols, axis=1)

        obs_d = {sd: deltas(sd)[0] for sd in seeds}
        boot_d = {sd: deltas(sd, W=Wb) for sd in seeds}
        perm_d = {sd: deltas(sd, F=Fp) for sd in seeds} if run_perm else None
        labels = [(f"seed={sd}", [sd]) for sd in seeds] + ([("mean_over_seeds", seeds)] if len(seeds) > 1 else [])
        for label, sl in labels:
            obs_dir = np.mean([obs_d[sd] for sd in sl], axis=0)
            obs = float(obs_dir.mean())
            boot_dir = np.mean([boot_d[sd] for sd in sl], axis=0)
            boots = boot_dir.mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            if run_perm:
                perms = np.mean([perm_d[sd] for sd in sl], axis=0).mean(1)
                p_val = float((np.sum(np.abs(perms) >= abs(obs) - 1e-12) + 1) / (P + 1))
            else:
                p_val = float("nan")
            summary.append({"method": meth, "seeds": label, "metric": metric_name, "variant": variant,
                            "is_primary_row": label == "mean_over_seeds" or len(seeds) == 1,
                            "delta_direct_minus_pivot": obs, "ci95_low": float(lo), "ci95_high": float(hi),
                            "ci_excludes_zero": bool(lo > 0 or hi < 0),
                            "n_dirs_direct_better": int((obs_dir > 0).sum()), "n_dirs_pivot_better": int((obs_dir < 0).sum()),
                            "bootstrap_n": B, "perm_p_two_sided": p_val, "permutation_n": P if run_perm else 0,
                            "n_groups": int(sum(ng.values()))})
            for j, (s, t) in enumerate(DIRECTIONS):
                lo2, hi2 = np.percentile(boot_dir[:, j], [2.5, 97.5])
                per_dir.append({"method": meth, "seeds": label, "metric": metric_name, "variant": variant, "src": s, "tgt": t,
                                "delta_direct_minus_pivot": float(obs_dir[j]), "ci95_low": float(lo2), "ci95_high": float(hi2),
                                "n_groups_src": ng[s]})
        LOG.info("  statistik %s (%s, %s) selesai", meth, metric_name, variant)
    df = pd.DataFrame(summary)
    if len(df):
        df["perm_p_holm"] = np.nan
        prim = df[df["is_primary_row"]]
        if run_perm and len(prim):
            df.loc[prim.index, "perm_p_holm"] = holm_adjust(prim["perm_p_two_sided"].values)
    return df, pd.DataFrame(per_dir)


def mantel_subset_test(delta, prox, dialects, method="spearman", min_dialects=4):
    """H2 eksploratif: korelasi delta(s,t) dengan kedekatan leksikal(s,t), pada himpunan dialek TERBESAR yang
    seluruh pasangannya punya data (Swadesh terverifikasi + delta). Dialek yang belum tervalidasi tidak
    dipaksakan masuk. p-value eksak dari seluruh n! permutasi label dialek (uji tipe Mantel).
    Mengembalikan daftar hasil (satu per subset berukuran maksimum); kosong bila tidak ada subset >= min_dialects."""
    from scipy.stats import spearmanr, pearsonr
    f = spearmanr if method == "spearman" else pearsonr

    def has(d, a, b):
        v = d.get((a, b))
        return v is not None and not (isinstance(v, float) and np.isnan(v))

    def complete(sub):
        return all(has(prox, a, b) and has(delta, a, b) for a in sub for b in sub if a != b)

    subsets = []
    for size in range(len(dialects), int(min_dialects) - 1, -1):
        subsets = [c for c in itertools.combinations(dialects, size) if complete(c)]
        if subsets:
            break
    out = []
    for sub in subsets:
        cells = [(s, t) for s in sub for t in sub if s != t]
        x = np.array([delta[c] for c in cells], dtype=float)
        y = np.array([prox[c] for c in cells], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obs = float(f(x, y)[0])
            cnt, tot = 0, 0
            if not np.isnan(obs):
                for perm in itertools.permutations(sub):
                    mp = dict(zip(sub, perm))
                    yp = np.array([prox[(mp[s], mp[t])] for s, t in cells], dtype=float)
                    r = f(x, yp)[0]
                    cnt += abs(r) >= abs(obs) - 1e-12
                    tot += 1
            else:
                tot = int(np.prod(range(1, len(sub) + 1)))
        out.append({"dialects": ",".join(sub), "n_dialects": len(sub), "n_cells": len(cells), "corr_method": method,
                    "r": obs, "p_exact": (cnt / tot) if (tot and not np.isnan(obs)) else float("nan"),
                    "n_perm": tot, "p_resolution": 1.0 / tot if tot else float("nan")})
    return out


def mantel_test(delta: dict, prox: dict, method="spearman"):
    """Kompatibilitas: uji pada keenam dialek (bila lengkap)."""
    res = mantel_subset_test(delta, prox, list(DIALECTS), method, min_dialects=len(DIALECTS))
    if not res:
        raise ValueError("data tidak lengkap untuk keenam dialek")
    r = res[0]
    return {"r": r["r"], "p_exact": r["p_exact"], "n_perm": r["n_perm"], "method": method}
