#!/usr/bin/env python3
"""
Blood type-I interferon signature and survival in ALS.

Reproduces every number, table and figure in:
  Al Sawaf H. "Blood type-I interferon signature and survival in amyotrophic
  lateral sclerosis" (manuscript).

Data: public NCBI GEO series GSE112676, GSE112680 (Illumina HT-12 v3/v4 whole
blood) and GSE234297 (whole-blood RNA-seq). Run:

    pip install -r requirements.txt
    python analysis.py --data data --out results

The first run downloads about 580 MB from NCBI GEO into --data.
"""
import argparse, gzip, os, re, urllib.request
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm, chi2, fisher_exact
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/{stub}/{gse}/{kind}/{name}"
FILES = {
    "GSE112676": [("suppl", "GSE112676_HT12_V3_preQC_nonnormalized.txt.gz"),
                  ("matrix", "GSE112676_series_matrix.txt.gz")],
    "GSE112680": [("suppl", "GSE112680_HT12_V4_preQC_nonnormalized.txt.gz"),
                  ("matrix", "GSE112680_series_matrix.txt.gz"),
                  ("soft", "GSE112680_family.soft.gz")],      # holds the GPL10558 annotation
    "GSE234297": [("suppl", "GSE234297_gene_raw_counts.txt.gz"),
                  ("matrix", "GSE234297_series_matrix.txt.gz")],
}
STD = ["IFI27", "IFI44", "IFI44L", "IFIT1", "ISG15", "RSAD2", "SIGLEC1"]
CARLETTA = {"carletta_panALS": ["CD180", "CD69", "CXCL10", "CXCL11", "CD14", "CD5L", "IFITM3", "ZBP1", "PNP"],
            "carletta_ageDeath": ["ZBP1", "OAS1", "PYHIN1", "PARP14", "SERTAD3", "ALDH1B1"],
            "carletta_C9dur": ["ALDH1B1", "CD38", "SP110", "TAP1", "TRIM22", "FGL2"]}
CELL = {"neutrophil": ["FCGR3B", "CXCR2", "CSF3R", "FPR2", "CMTM2"],
        "T_cell": ["CD3E", "CD3D", "CD2", "CD28", "LCK"],
        "B_cell": ["CD79A", "MS4A1", "CD19", "CD22", "BANK1"],
        "NK_cell": ["GNLY", "NKG7", "KLRD1", "KLRF1", "PRF1"],
        "monocyte": ["CD14", "LYZ", "CSF1R", "FCN1", "VCAN"]}
CELLCOLS = ["cell_" + c for c in CELL]


# ---------------------------------------------------------------- download
def fetch(data):
    os.makedirs(data, exist_ok=True)
    for gse, items in FILES.items():
        for kind, name in items:
            dest = os.path.join(data, name)
            if os.path.exists(dest):
                continue
            url = GEO.format(stub=gse[:-3] + "nnn", gse=gse, kind=kind, name=name)
            print("downloading", url)
            urllib.request.urlretrieve(url, dest + ".part")
            os.replace(dest + ".part", dest)


def series_meta(path):
    """Sample sheet from a GEO series matrix: title + every characteristics field."""
    rows = {}
    with gzip.open(path, "rt", errors="replace") as h:
        for line in h:
            if line.startswith("!Sample_geo_accession"):
                rows["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                rows["title"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                tag = vals[0].split(": ", 1)[0]
                rows[tag] = [v.split(": ", 1)[1] if ": " in v else v for v in vals]
            elif line.startswith("!series_matrix_table_begin"):
                break
    return pd.DataFrame(rows)


def platform_annotation(soft):
    out, inside, hdr = [], False, None
    with gzip.open(soft, "rt", errors="replace") as h:
        for line in h:
            if line.startswith("!platform_table_begin"):
                inside = True; continue
            if line.startswith("!platform_table_end"):
                break
            if inside:
                p = line.rstrip("\n").split("\t")
                if hdr is None: hdr = p; continue
                out.append(p)
    return pd.DataFrame(out, columns=hdr)


# ---------------------------------------------------------------- helpers
def qnorm(X):
    r = np.argsort(np.argsort(X, axis=0), axis=0)
    return np.sort(X, axis=0).mean(axis=1)[r]


def remove_batch(Q, batch, covars):
    """limma::removeBatchEffect equivalent, protecting covars."""
    B = pd.get_dummies(batch, drop_first=True).astype(float); B = B - B.mean()
    X = np.column_stack([np.ones(len(batch)), covars.values, B.values])
    beta, *_ = np.linalg.lstsq(X, Q.values.T, rcond=None)
    return Q - (B.values @ beta[-B.shape[1]:]).T


def outliers(Qk, det):
    C = np.corrcoef(Qk.values.T); np.fill_diagonal(C, np.nan)
    conn = pd.Series(np.nanmean(C, axis=1), index=Qk.columns); zc = (conn - conn.mean()) / conn.std()
    dfr = (det[Qk.columns] < 0.01).mean(); zd = (dfr - dfr.mean()) / dfr.std()
    Xc = (Qk.values - Qk.values.mean(1, keepdims=True)).T
    U, S, _ = np.linalg.svd(Xc, full_matrices=False); pcs = U[:, :2] * S[:2]
    zpc = pd.Series(np.abs((pcs - pcs.mean(0)) / pcs.std(0)).max(1), index=Qk.columns)
    return (zc < -3) | (zd < -3) | (zpc > 3)


def score(G, genes, ref=None):
    gg = [g for g in genes if g in G.index]
    X = G.loc[gg]; R = X[ref] if ref is not None else X
    return X.sub(R.mean(axis=1), axis=0).div(R.std(axis=1), axis=0).mean(), gg


# ---------------------------------------------------------------- arrays
def process_array(gse, raw, meta, sym):
    df = pd.read_csv(raw, sep="\t", index_col=0)
    sig = df[[c for c in df if c.endswith("AVG_Signal")]].astype(float)
    det = df[[c for c in df if c.endswith("Detection_Pval")]].astype(float)
    sig.columns = [c.split(".")[0] for c in sig]; det.columns = [c.split(".")[0] for c in det]
    lsig = np.log2(sig.clip(lower=1))
    # arrays that report detection as 1 - p (positive signal/detection correlation)
    sign = pd.Series({c: pd.Series(lsig[c].values).corr(pd.Series(det[c].values), method="spearman") for c in sig})
    flipped = sign[sign > 0].index
    det[flipped] = 1 - det[flipped]
    batch = pd.Series("B", index=sig.columns); batch[flipped] = "A"
    m = meta.set_index("sid").loc[sig.columns]
    cov = pd.DataFrame({"als": (m.diagnosis == "ALS").astype(float), "male": (m.Sex == "m").astype(float)}, index=m.index)
    keep = (det < 0.01).mean(axis=1) >= 0.10
    Q = pd.DataFrame(qnorm(lsig.values), index=lsig.index, columns=lsig.columns)[keep]
    if len(flipped): Q = remove_batch(Q, batch, cov)
    out = outliers(Q, det); good = Q.columns[~out.values]
    Q2 = pd.DataFrame(qnorm(lsig[good].values), index=lsig.index, columns=good)
    keep2 = (det[good] < 0.01).mean(axis=1) >= 0.10; Q2 = Q2[keep2]
    if len(flipped): Q2 = remove_batch(Q2, batch[good], cov.loc[good])
    s = sym.reindex(Q2.index).dropna()
    G = Q2.loc[s.index].groupby(s.values).mean()
    print(f"{gse}: {len(flipped)} arrays with flipped detection; {int(out.sum())} outliers removed; {int(keep2.sum())} probes kept")
    return G, batch[good], int(keep2.sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); fetch(a.data); D = lambda n: os.path.join(a.data, n)
    ann = platform_annotation(D("GSE112680_family.soft.gz"))
    sym = ann.dropna(subset=["Symbol"]).set_index("ID")["Symbol"]
    tabs, G = [], {}
    for gse, raw in [("GSE112676", "GSE112676_HT12_V3_preQC_nonnormalized.txt.gz"),
                     ("GSE112680", "GSE112680_HT12_V4_preQC_nonnormalized.txt.gz")]:
        meta = series_meta(D(f"{gse}_series_matrix.txt.gz")); meta["sid"] = meta.title.str.split("_").str[-1]
        G[gse], batch, _ = process_array(gse, D(raw), meta, sym)
        m = meta.set_index("sid").loc[G[gse].columns].copy(); m["gse"] = gse; m["batch"] = batch.reindex(m.index) if gse == "GSE112676" else "-"
        tabs.append(m)
    both = set(G["GSE112676"].index) & set(G["GSE112680"].index)
    sets = {"ifn_std6": [g for g in STD if g in both], **{k: [g for g in v if g in both] for k, v in CARLETTA.items()}}
    print("genes used per score:", sets)
    S = []
    for gse, m in zip(G, tabs):
        ctrl = m.index[m.diagnosis == "CON"]
        for k, genes in sets.items(): m[k], _ = score(G[gse], genes, ctrl)
        for c, genes in CELL.items(): m["cell_" + c], _ = score(G[gse], genes)
        m["sex_male"] = (m.Sex == "m").astype(int)
        for c in ["age_onset", "survival_yr", "censored"]: m[c] = pd.to_numeric(m[c], errors="coerce")
        m["event"] = 1 - m["censored"]
        c = m.loc[ctrl, "ifn_std6"]; m["ifn_high"] = (m.ifn_std6 > c.median() + 2.5 * c.std()).astype(int)
        S.append(m.reset_index())
    S = pd.concat(S, ignore_index=True); S.to_csv(os.path.join(a.out, "isg_scores.csv"), index=False)

    # ---- group comparisons
    rows = []
    for gse in G:
        d = S[S.gse == gse].copy(); cats = ["CON", "ALS", "MIM"] if gse == "GSE112680" else ["CON", "ALS"]
        d["diagnosis"] = pd.Categorical(d.diagnosis, categories=cats)
        for sc in sets:
            for adj in ["unadjusted", "cell-adjusted"]:
                f = f"{sc} ~ C(diagnosis) + sex_male" + (" + C(batch)" if gse == "GSE112676" else "") + (" + " + " + ".join(CELLCOLS) if adj == "cell-adjusted" else "")
                fit = smf.ols(f, data=d).fit(cov_type="HC3")
                for lvl in cats[1:]:
                    t = f"C(diagnosis)[T.{lvl}]"; ci = fit.conf_int().loc[t]
                    rows.append(dict(cohort=gse, score=sc, model=adj, contrast=f"{lvl} vs CON", estimate=fit.params[t], ci_low=ci[0], ci_high=ci[1], z=fit.tvalues[t], p=fit.pvalues[t], n=int(fit.nobs)))
                if "MIM" in cats:
                    d2 = d[d.diagnosis != "CON"].copy(); d2["diagnosis"] = pd.Categorical(d2.diagnosis.astype(str), categories=["MIM", "ALS"])
                    fit = smf.ols(f, data=d2).fit(cov_type="HC3"); t = "C(diagnosis)[T.ALS]"; ci = fit.conf_int().loc[t]
                    rows.append(dict(cohort=gse, score=sc, model=adj, contrast="ALS vs MIM", estimate=fit.params[t], ci_low=ci[0], ci_high=ci[1], z=fit.tvalues[t], p=fit.pvalues[t], n=int(fit.nobs)))

    # ---- replication cohort (RNA-seq)
    cnt = pd.read_csv(D("GSE234297_gene_raw_counts.txt.gz"), sep="\t", index_col=0); cnt.index = cnt.index.astype(str)
    e2s = dict(ann.dropna(subset=["Entrez_Gene_ID", "Symbol"]).drop_duplicates("Entrez_Gene_ID")[["Entrez_Gene_ID", "Symbol"]].values)
    cpm = cnt.div(cnt.sum(0), axis=1) * 1e6; lc = np.log2(cpm[(cpm > 1).mean(1) >= 0.10] + 1)
    lc["sym"] = [e2s.get(i) for i in lc.index]; lc = lc.dropna(subset=["sym"]).groupby("sym").mean()
    m3 = series_meta(D("GSE234297_series_matrix.txt.gz")); m3["sid"] = m3.title.str.split("_").str[-1]
    m3 = m3.set_index("sid").loc[lc.columns]; m3["ALS"] = (m3["disease state"] == "sALS").astype(int)
    m3["sex_male"] = (lc.loc["RPS4Y1"] > lc.loc["XIST"]).astype(int)
    ctrl = m3.index[m3.ALS == 0]
    for c, genes in CELL.items(): m3["cell_" + c], _ = score(lc, genes)
    m3["ifn_std6"], _ = score(lc, sets["ifn_std6"], ctrl); m3["ifn_std7"], _ = score(lc, STD, ctrl)
    for sc in ["ifn_std6", "ifn_std7"]:
        for adj in ["unadjusted", "cell-adjusted"]:
            fit = smf.ols(f"{sc} ~ ALS + sex_male" + (" + " + " + ".join(CELLCOLS) if adj == "cell-adjusted" else ""), data=m3).fit(cov_type="HC3")
            ci = fit.conf_int().loc["ALS"]
            rows.append(dict(cohort="GSE234297", score=sc, model=adj, contrast="ALS vs CON", estimate=fit.params["ALS"], ci_low=ci[0], ci_high=ci[1], z=fit.tvalues["ALS"], p=fit.pvalues["ALS"], n=int(fit.nobs)))
    m3.reset_index().to_csv(os.path.join(a.out, "isg_scores_GSE234297.csv"), index=False)
    grp = pd.DataFrame(rows); grp.to_csv(os.path.join(a.out, "Supplementary_Table_S1_group_comparisons.csv"), index=False)

    # pooled ALS vs control, three cohorts
    for mdl, d in grp[(grp.score == "ifn_std6") & (grp.contrast == "ALS vs CON")].groupby("model"):
        se = (d.ci_high - d.ci_low) / 3.92; w = 1 / se**2; est = (w * d.estimate).sum() / w.sum(); s = np.sqrt(1 / w.sum())
        Q = (w * (d.estimate - est)**2).sum()
        print(f"pooled ALS vs CON ({mdl}): {est:.2f} SD ({est-1.96*s:.2f} to {est+1.96*s:.2f}), I2 = {max(0,(Q-2)/Q)*100:.0f}%")
    # interferon-high shares
    for gse, d in list(S.groupby("gse")) + [("GSE234297", m3.assign(diagnosis=np.where(m3.ALS == 1, "ALS", "CON"), ifn_high=(m3.ifn_std6 > m3.loc[ctrl, "ifn_std6"].median() + 2.5 * m3.loc[ctrl, "ifn_std6"].std()).astype(int)))]:
        print(gse, d.groupby("diagnosis").ifn_high.agg(["sum", "count", "mean"]).round(3).to_dict("index"))

    # ---- survival
    A = S[(S.diagnosis == "ALS") & S.survival_yr.notna() & S.event.notna() & S.age_onset.notna() & S.site_onset.isin(["s", "b"])].copy()
    A["bulbar"] = (A.site_onset == "b").astype(int)

    def cox(d, sc, adj, high=False, trim=False):
        d = d.copy()
        if trim:
            lo, up = d[sc].quantile([0.025, 0.975]); d = d[(d[sc] >= lo) & (d[sc] <= up)]
        if high: x = "ifn_high"
        else: d["x"] = (d[sc] - d[sc].mean()) / d[sc].std(); x = "x"
        cols = [x, "age_onset", "sex_male", "bulbar"] + (CELLCOLS if adj else [])
        strata = ["batch"] if d.gse.iloc[0] == "GSE112676" else None
        dd = d[cols + ["survival_yr", "event"] + (strata or [])]
        cph = CoxPHFitter().fit(dd, "survival_yr", "event", strata=strata); s = cph.summary.loc[x]
        ph = proportional_hazard_test(cph, dd, time_transform="rank").summary.loc[x, "p"]
        return dict(logHR=s["coef"], se=s["se(coef)"], HR=s["exp(coef)"], ci_low=s["exp(coef) lower 95%"], ci_high=s["exp(coef) upper 95%"], z=s["z"], p=s["p"], PH_test_p=ph, n=len(dd), events=int(dd.event.sum()))

    def meta(a1, a2):
        w = np.array([1 / a1["se"]**2, 1 / a2["se"]**2]); b = np.array([a1["logHR"], a2["logHR"]])
        est = (w * b).sum() / w.sum(); se = np.sqrt(1 / w.sum()); Q = (w * (b - est)**2).sum()
        return dict(logHR=est, se=se, HR=np.exp(est), ci_low=np.exp(est - 1.96 * se), ci_high=np.exp(est + 1.96 * se), z=est / se, p=2 * norm.sf(abs(est / se)), I2_pct=max(0, (Q - 1) / Q) * 100 if Q > 0 else 0, n=a1["n"] + a2["n"], events=a1["events"] + a2["events"])
    res = []
    plan = [("primary", "ifn_std6", True, {}), ("primary, no cell adjustment", "ifn_std6", False, {}),
            *[("secondary gene set", k, True, {}) for k in CARLETTA],
            ("interferon-high vs low (cutoff)", "ifn_std6", True, {"high": True}),
            ("trimmed 5% most extreme scores", "ifn_std6", True, {"trim": True})]
    for lab, sc, adj, kw in plan:
        r = {g: cox(A[A.gse == g], sc, adj, **kw) for g in ["GSE112676", "GSE112680"]}
        for g, v in r.items(): res.append(dict(analysis=lab, score=sc, cohort=g, **v))
        res.append(dict(analysis=lab, score=sc, cohort="meta (IVW)", **meta(r["GSE112676"], r["GSE112680"])))
    R = pd.DataFrame(res); R.to_csv(os.path.join(a.out, "Supplementary_Table_S2_survival_models.csv"), index=False)
    print(R[R.cohort == "meta (IVW)"][["analysis", "score", "HR", "ci_low", "ci_high", "p"]].round(3).to_string(index=False))
    print("minimum detectable HR per SD (80% power, alpha 0.05):", round(float(np.exp((norm.ppf(0.975) + norm.ppf(0.8)) / np.sqrt(R.loc[0, "events"] + R.loc[1, "events"]))), 2))
    figures(S, A, R, a.out)


def figures(S, A, R, out):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    COL = {"CON": "#8C8C8C", "ALS": "#C2410C", "MIM": "#2F6FB0"}; NAME = {"CON": "Controls", "ALS": "ALS", "MIM": "Mimics"}
    save = dict(dpi=600, format="tiff", pil_kwargs={"compression": "tiff_lzw"}, bbox_inches="tight")
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, (g, lab) in zip(axes, [("GSE112676", "Cohort 1 (GSE112676)"), ("GSE112680", "Cohort 2 (GSE112680)")]):
        d = S[S.gse == g]; grps = [x for x in ["CON", "ALS", "MIM"] if x in d.diagnosis.unique()]; vals = [d[d.diagnosis == x].ifn_std6.values for x in grps]
        bp = ax.boxplot(vals, positions=range(len(grps)), widths=0.5, showfliers=False, patch_artist=True, medianprops={"color": "black"})
        for b, x in zip(bp["boxes"], grps): b.set_facecolor("none"); b.set_edgecolor(COL[x])
        for i, (x, v) in enumerate(zip(grps, vals)): ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=5, color=COL[x], alpha=0.45, lw=0, zorder=0)
        c = d[d.diagnosis == "CON"].ifn_std6; ax.axhline(c.median() + 2.5 * c.std(), ls="--", lw=0.8, color="#6B6B6B")
        ax.set_xticks(range(len(grps))); ax.set_xticklabels([f"{NAME[x]}\nn = {len(v)}" for x, v in zip(grps, vals)]); ax.set_title(lab, loc="left")
    axes[0].set_ylabel("Interferon score (SD from controls)")
    fig.savefig(os.path.join(out, "Figure1.tiff"), **save); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (g, lab) in zip(axes, [("GSE112676", "Cohort 1"), ("GSE112680", "Cohort 2")]):
        d = A[A.gse == g]
        for flag, col, ls, name in [(0, "#8C8C8C", "-", "Interferon-low"), (1, "#C2410C", "--", "Interferon-high")]:
            dd = d[d.ifn_high == flag]; km = KaplanMeierFitter().fit(dd.survival_yr, dd.event)
            ax.step(km.survival_function_.index, km.survival_function_.iloc[:, 0], where="post", color=col, ls=ls, label=f"{name} (n = {len(dd)})")
        r = R[(R.analysis == "interferon-high vs low (cutoff)") & (R.cohort == g)].iloc[0]
        ax.legend(frameon=False, fontsize=7, title=f"adjusted HR {r.HR:.2f} ({r.ci_low:.2f}–{r.ci_high:.2f})", title_fontsize=7)
        ax.set_title(lab, loc="left"); ax.set_xlabel("Years since symptom onset"); ax.set_xlim(0, 14)
    axes[0].set_ylabel("Proportion event-free")
    fig.savefig(os.path.join(out, "Figure2.tiff"), **save); plt.close(fig)
    F = R[R.cohort == "meta (IVW)"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    for i, r in F.iterrows():
        y = len(F) - 1 - i; ax.plot([r.ci_low, r.ci_high], [y, y], color="black"); ax.plot(r.HR, y, "o", color="#C2410C" if i == 0 else "black")
    ax.axvline(1, color="#6B6B6B", lw=0.8); ax.set_xscale("log"); ax.set_xlim(0.5, 2)
    ax.set_yticks(range(len(F))); ax.set_yticklabels([f"{a} ({s})" for a, s in zip(F.analysis, F.score)][::-1], fontsize=7)
    ax.set_xlabel("Hazard ratio, both cohorts combined")
    fig.savefig(os.path.join(out, "Figure3.tiff"), **save); plt.close(fig)


if __name__ == "__main__":
    main()
