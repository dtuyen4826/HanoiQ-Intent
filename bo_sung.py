# ================================================================================================
# HanoiQ-Intent | bo_sung.py
# PHÂN TÍCH BỔ SUNG theo yêu cầu phản biện: chọn mạch lồng nhau (mục 2.2), TanhMLP, giao thức đối xứng, loại 31 phiếu nghi ngờ, dừng sớm cắt tỉa (mục 3.2, 4)
# Cách chạy (trong thư mục này):
#   python bo_sung.py chon-long-nhau --so-loi 4
#   python bo_sung.py hqcnn-long-nhau --so-loi 4
#   python bo_sung.py tanhmlp --so-loi 4
#   python bo_sung.py doi-xung --so-loi 4
#   python bo_sung.py phu --so-loi 4
#   python bo_sung.py tong-hop      -> ket_qua/bo_sung/tong_hop.csv
# ================================================================================================
import sys, pathlib, argparse, json, time, warnings, itertools
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
import chay_lai as C
from model_hqcnn import HQCNN, CONFIG
warnings.filterwarnings("ignore")
OUT = C.thiet_lap.OUT / "bo_sung"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = C.SEEDS
MAXK = {"A": 100, "B": 100, "S2": 50, "S1": 50}

def save_rows(f, rows):
    df = pd.DataFrame(rows)
    df.to_csv(f, mode="a", header=not f.exists(), index=False)

def run_pool(fn, jobs, n, f, label):
    t0 = time.time()
    with Pool(n) as P:
        for i, r in enumerate(P.imap_unordered(fn, jobs, chunksize=1)):
            save_rows(f, r if isinstance(r, list) else [r])
            if i % 10 == 0 or i == len(jobs) - 1: print(f"{label} [{i+1}/{len(jobs)}] {time.time()-t0:.0f}s", flush=True)

def pending(f, jobs, keyf, cols):
    if not f.exists(): return jobs
    d = pd.read_csv(f); done = set(map(tuple, d[cols].astype(str).values))
    return [j for j in jobs if tuple(map(str, keyf(j))) not in done]

def chon_long_nhau(n):
    f = OUT / "chon_long_nhau_chi_tiet.csv"; jobs = []
    for s in SEEDS:
        tr, va, _ = C.get_split(s); nd = len(tr) + len(va)
        for i, (trf, vaf) in enumerate(KFold(5, shuffle=True, random_state=s).split(np.arange(nd))):
            for c in C.CAND: jobs.append((s, c, i, trf, vaf))
    jobs = pending(f, jobs, lambda j: (j[0], j[1], j[2]), ["lan_chia", "cau_hinh", "fold"])
    run_pool(C.job_cand, jobs, n, f, "chon")
    d = pd.read_csv(f)
    g = d.groupby(["lan_chia", "cau_hinh"]).R2.mean().reset_index().sort_values("R2", ascending=False).groupby("lan_chia").head(1)
    g["entangler"] = g.cau_hinh.str.split("|").str[0]; g["n_layers"] = g.cau_hinh.str.extract(r"L=(\d)")[0].astype(int)
    g["reupload"] = g.cau_hinh.str.contains("lap=co"); g.sort_values("lan_chia").to_csv(OUT / "cau_hinh_theo_lan_chia.csv", index=False)
    print(g.cau_hinh.value_counts().to_string())

def cfg_long_nhau(seed):
    c = pd.read_csv(OUT / "cau_hinh_theo_lan_chia.csv").set_index("lan_chia").loc[seed]
    return dict(CONFIG, entangler=c.entangler, n_layers=int(c.n_layers), reupload=bool(c.reupload))

def fit_net(make, seed, Xtr, ytr, Xva, yva, Xtests):
    sc = StandardScaler().fit(Xtr); m1 = make(seed).fit(sc.transform(Xtr), ytr, sc.transform(Xva), yva); E = int(m1.best_epoch)
    Xa, ya = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]); sc2 = StandardScaler().fit(Xa)
    m2 = make(seed, epochs=E, patience=E + 1, min_delta=-1e18).fit(sc2.transform(Xa), ya, sc2.transform(Xa[:2]), ya[:2])
    return [m2.predict(sc2.transform(Xt)) for Xt in Xtests], E

def scenario_runs(name, make, seed, kbs, levels=None):
    d = C.data(); X, y = d["X"], d["y"]; tr, va, te = C.get_split(seed); rows = []
    for kb in kbs:
        if kb == "C":
            nc = d["nc"]; Xts = [X[te] + nc[(nc.lan_chia == seed) & (nc.sigma == sg)].sort_values("thu_tu")[C.FEATS].values for sg in C.C_SIGMAS]
            ps, E = fit_net(make, seed, X[tr], y[tr], X[va], y[va], Xts)
            rows += [dict(mo_hinh=name, lan_chia=seed, kich_ban="C", muc=sg, epoch=E, **C.metrics(y[te], p)) for sg, p in zip(C.C_SIGMAS, ps)]
            continue
        Xn, yn = C.get_noise(seed, kb)
        for k in (levels or C.LEVELS)[kb]:
            if k == 0 and kb != "A": continue
            a_, b_, c_, d_ = C.contaminate(X[tr], y[tr], X[va], y[va], Xn, yn, k)
            ps, E = fit_net(make, seed, a_, b_, c_, d_, [X[te]])
            rows.append(dict(mo_hinh=name, lan_chia=seed, kich_ban=kb, muc=k, epoch=E, **C.metrics(y[te], ps[0])))
    return rows

def job_hq_ln(a):
    seed, kb = a; cfg = cfg_long_nhau(seed)
    return scenario_runs("HQCNN_long_nhau", lambda s, **o: HQCNN(seed=s, **{**cfg, **o}), seed, [kb])

def hqcnn_long_nhau(n):
    f = OUT / "hqcnn_long_nhau.csv"; cfgs = pd.read_csv(OUT / "cau_hinh_theo_lan_chia.csv").set_index("lan_chia")
    same = [s for s in SEEDS if cfgs.loc[s, "cau_hinh"] == "zz|L=2|lap=khong"]
    jobs = [(s, kb) for s in SEEDS if s not in same for kb in ("A", "B", "S2", "S1", "C")]
    jobs = pending(f, jobs, lambda j: (j[0], j[1]), ["lan_chia", "kich_ban"])
    print(f"{len(same)} lan chia chon trung cau hinh co dinh (dung lai ket qua cu); chay {len(jobs)} viec")
    run_pool(job_hq_ln, jobs, n, f, "hqcnn")

class TanhMLP(HQCNN):
    def __init__(self, hidden=5, **kw):
        kw["quantum"] = False; super().__init__(**kw); self.hidden = hidden
    def _init(self, d):
        r = np.random.default_rng(self.seed); n, h = self.n_qubits, self.hidden
        self.p = {"W": r.normal(0, 0.1, (n, d)), "b": np.zeros(n), "V": r.normal(0, 1 / np.sqrt(n), (h, n)), "c": np.zeros(h),
                  "wo": r.normal(0, 0.1, h), "bo": np.zeros(1)}
    def n_params(self): return int(sum(v.size for v in self.p.values()))
    def _fwd(self, X, p):
        a = X @ p["W"].T + p["b"]; t = np.tanh(a); th = (np.pi / 2) * t
        hpre = th @ p["V"].T + p["c"]; hh = np.tanh(hpre)
        return hh @ p["wo"] + p["bo"][0], {"t": t, "th": th, "h": hh}
    def _lossgrad(self, X, z, p):
        out, c = self._fwd(X, p); r = out - z; B = len(z); d = self.delta_t
        if self.loss == "huber":
            a = np.abs(r); L = np.where(a <= d, 0.5 * r * r, d * (a - 0.5 * d)).mean(); dr = np.clip(r, -d, d) / B
        else: L = (r * r).mean(); dr = 2 * r / B
        g = {"wo": c["h"].T @ dr, "bo": np.array([dr.sum()])}
        dh = np.outer(dr, p["wo"]) * (1 - c["h"] ** 2); g["V"] = dh.T @ c["th"]; g["c"] = dh.sum(0)
        dth = dh @ p["V"]; da = dth * (np.pi / 2) * (1 - c["t"] ** 2); g["W"] = da.T @ X; g["b"] = da.sum(0)
        return L, g

def job_tanhmlp(a):
    seed, kb = a
    return scenario_runs("TanhMLP", lambda s, **o: TanhMLP(seed=s, **{**CONFIG, **o}), seed, [kb])

def tanhmlp(n):
    f = OUT / "tanhmlp.csv"; jobs = [(s, kb) for s in SEEDS for kb in ("A", "B", "S2", "S1", "C")]
    jobs = pending(f, jobs, lambda j: (j[0], j[1]), ["lan_chia", "kich_ban"]); run_pool(job_tanhmlp, jobs, n, f, "tanhmlp")

def job_sym(a):
    name, seed, kb = a; d = C.data(); X, y = d["X"], d["y"]; tr, va, te = C.get_split(seed)
    Xn, yn = C.get_noise(seed, kb); a_, b_, c_, d_ = C.contaminate(X[tr], y[tr], X[va], y[va], Xn, yn, MAXK[kb])
    Xa, ya = np.vstack([a_, c_]), np.concatenate([b_, d_]); mk, grid = C.GRIDS[name]
    if grid:
        g = GridSearchCV(mk(seed), grid, cv=KFold(5, shuffle=True, random_state=seed), scoring="r2", n_jobs=1).fit(Xa, ya); params = g.best_params_
    else: params = {}
    p = C.fit_classical(name, seed, Xa, ya, [X[te]], params)[0]
    return dict(mo_hinh=name, lan_chia=seed, kich_ban=kb, muc=MAXK[kb], tham_so=json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}), **C.metrics(y[te], p))

def doi_xung(n):
    f = OUT / "doi_xung.csv"; jobs = [(m, s, kb) for kb in MAXK for s in SEEDS for m in C.CLASSICAL]
    jobs = pending(f, jobs, lambda j: j, ["mo_hinh", "lan_chia", "kich_ban"]); run_pool(job_sym, jobs, n, f, "doi-xung")

def careless_flags():
    import common
    it = common.load_items(str(pathlib.Path(C.thiet_lap.DATA) / "khao_sat.xlsx")).values
    raw = pd.read_excel(pathlib.Path(C.thiet_lap.DATA) / "khao_sat.xlsx")
    ls = np.array([max(len(list(g)) for _, g in itertools.groupby(r)) for r in it])
    mu = it.mean(0); Ci = np.linalg.pinv(np.cov(it.T)); d2 = np.einsum("ij,jk,ik->i", it - mu, Ci, it - mu)
    pm = 1 - stats.chi2.cdf(d2, it.shape[1]); dup = raw["Flag_trung_mau_tra_loi_32_cau"].astype(str).str.strip().str.lower().isin(["1", "true", "co", "có", "x", "yes"]).values
    return (ls >= 16) | (pm < 0.001) | dup, dict(longstring=int((ls >= 16).sum()), mahalanobis=int((pm < 0.001).sum()), trung=int(dup.sum()))

def job_phu(a):
    kind, name, seed = a; d = C.data(); X, y = d["X"], d["y"]; tr, va, te = C.get_split(seed); rows = []
    if kind == "loai31":
        fl, _ = careless_flags(); tr2, va2 = tr[~fl[tr]], va[~fl[va]]
        if name in ("HQCNN", "TanhNet"):
            cfg = dict(CONFIG, quantum=(name == "HQCNN"))
            ps, E = fit_net(lambda s, **o: HQCNN(seed=s, **{**cfg, **o}), seed, X[tr2], y[tr2], X[va2], y[va2], [X[te]]); p = ps[0]
        else:
            E = np.nan; P = C.load_params(); p = C.fit_classical(name, seed, X[np.r_[tr2, va2]], y[np.r_[tr2, va2]], [X[te]], P.get((name, seed), {}))[0]
        rows.append(dict(phan_tich="loai_31_phieu", mo_hinh=name, lan_chia=seed, muc=0, epoch=E, **C.metrics(y[te], p)))
    if kind == "cattia":
        Xn, yn = C.get_noise(seed, "B")
        for k in (0, 30, 40, 100):
            a_, b_, c_, d_ = C.contaminate(X[tr], y[tr], X[va], y[va], Xn, yn, k)
            ps, E = fit_net(lambda s, **o: HQCNN(seed=s, **{**CONFIG, "robust_val": True, **o}), seed, a_, b_, c_, d_, [X[te]])
            rows.append(dict(phan_tich="dung_som_cat_tia", mo_hinh="HQCNN", lan_chia=seed, muc=k, epoch=E, **C.metrics(y[te], ps[0])))
    return rows

def phu(n):
    f = OUT / "phan_tich_phu.csv"
    jobs = [("loai31", m, s) for s in SEEDS for m in C.NEURAL + C.CLASSICAL] + [("cattia", "HQCNN", s) for s in SEEDS]
    jobs = pending(f, jobs, lambda j: ({"loai31": "loai_31_phieu", "cattia": "dung_som_cat_tia"}[j[0]], j[1], j[2]), ["phan_tich", "mo_hinh", "lan_chia"])
    run_pool(job_phu, jobs, n, f, "phu")

def tong_hop(n=None):
    base = pd.read_csv(C.thiet_lap.OUT / "chay_lai" / "ket_qua_chay_lai.csv"); base = base[base.ban == "huan_luyen_xac_thuc"].drop(columns="ban")
    clean = base[(base.kich_ban == "A") & (base.muc == 0)]
    def full(d):
        d = d.copy(); c0 = d[(d.kich_ban == "A") & (d.muc == 0)].assign(kich_ban="B"); c1 = c0.assign(kich_ban="S2"); c2 = c0.assign(kich_ban="S1")
        return pd.concat([d, c0, c1, c2]).drop_duplicates(["mo_hinh", "lan_chia", "kich_ban", "muc"])
    def compare(a, b, kb, k):
        x = a[(a.kich_ban == kb) & (a.muc == k)].set_index("lan_chia").R2; y = b[(b.kich_ban == kb) & (b.muc == k)].set_index("lan_chia").R2
        j = x.index.intersection(y.index)
        if len(j) < 3: return dict(kich_ban=kb, muc=k, n=len(j), R2_a=np.nan, R2_b=np.nan, chenh=np.nan, ci_thap=np.nan, ci_cao=np.nan, p=np.nan)
        m, lo, hi, p = C.nb((x[j] - y[j]).values)
        return dict(kich_ban=kb, muc=k, n=len(j), R2_a=x[j].mean(), R2_b=y[j].mean(), chenh=m, ci_thap=lo, ci_cao=hi, p=p)
    cells = [("A", 0)] + [(kb, k) for kb, k in MAXK.items()] + [("C", 0.2)]
    out = []
    hq = full(base[base.mo_hinh == "HQCNN"]); tn = full(base[base.mo_hinh == "TanhNet"])
    if (OUT / "hqcnn_long_nhau.csv").exists():
        ln = pd.read_csv(OUT / "hqcnn_long_nhau.csv"); cf = pd.read_csv(OUT / "cau_hinh_theo_lan_chia.csv").set_index("lan_chia")
        same = [s for s in SEEDS if cf.loc[s, "cau_hinh"] == "zz|L=2|lap=khong"]
        ln = pd.concat([ln.drop(columns="mo_hinh"), base[(base.mo_hinh == "HQCNN") & base.lan_chia.isin(same)].drop(columns="mo_hinh")])
        ln = full(ln.assign(mo_hinh="HQCNN_long_nhau"))
        out += [dict(so_sanh="HQCNN_long_nhau - HQCNN", **compare(ln, hq, kb, k)) for kb, k in cells]
        out += [dict(so_sanh="HQCNN_long_nhau - TanhNet", **compare(ln, tn, kb, k)) for kb, k in cells]
    if (OUT / "tanhmlp.csv").exists():
        tm = full(pd.read_csv(OUT / "tanhmlp.csv"))
        out += [dict(so_sanh="HQCNN - TanhMLP", **compare(hq, tm, kb, k)) for kb, k in cells]
        out += [dict(so_sanh="TanhNet - TanhMLP", **compare(tn, tm, kb, k)) for kb, k in cells]
    if (OUT / "doi_xung.csv").exists():
        dx = pd.read_csv(OUT / "doi_xung.csv")
        for m in C.CLASSICAL:
            for kb, k in MAXK.items():
                out.append(dict(so_sanh=f"{m} doi xung - {m} goc", **compare(dx[dx.mo_hinh == m], base[base.mo_hinh == m], kb, k)))
                out.append(dict(so_sanh=f"HQCNN - {m} doi xung", **compare(hq, dx[dx.mo_hinh == m], kb, k)))
    if (OUT / "phan_tich_phu.csv").exists():
        ph = pd.read_csv(OUT / "phan_tich_phu.csv")
        l31 = ph[ph.phan_tich == "loai_31_phieu"].assign(kich_ban="A")
        for m in C.NEURAL + C.CLASSICAL:
            out.append(dict(so_sanh=f"{m} loai 31 - {m} goc", **compare(l31[l31.mo_hinh == m], base[base.mo_hinh == m], "A", 0)))
        ct = ph[ph.phan_tich == "dung_som_cat_tia"].assign(kich_ban="B")
        for k in (0, 30, 40, 100):
            out.append(dict(so_sanh="HQCNN cat tia - HQCNN", **compare(ct, hq, "B", k)))
    r = pd.DataFrame(out).dropna(subset=["p"]); r["p_holm"] = r.groupby("so_sanh").p.transform(lambda p: C.holm(p.values))
    r.to_csv(OUT / "tong_hop.csv", index=False); print(r.round(4).to_string())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc"); ap.add_argument("--so-loi", type=int, default=2); a = ap.parse_args()
    {"chon-long-nhau": chon_long_nhau, "hqcnn-long-nhau": hqcnn_long_nhau, "tanhmlp": tanhmlp, "doi-xung": doi_xung, "phu": phu, "tong-hop": tong_hop}[a.buoc](a.so_loi)
