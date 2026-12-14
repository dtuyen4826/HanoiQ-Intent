# ================================================================================================
# HanoiQ-Intent | cfa.py
# CFA tám nhân tố và một nhân tố, HTMT, Fornell–Larcker, Harman (mục 2.1)
# Cách chạy (trong thư mục này):
#   python cfa.py                             -> ket_qua/bo_sung/cfa.json
# ================================================================================================
import json, pathlib, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import thiet_lap, common
KEYS = list(common.N_ITEMS)

def fit_cfa(R, groups, N):
    p = R.shape[0]; k = max(groups) + 1
    il = np.tril_indices(k, -1)
    def unpack(th):
        lam = th[:p]; psi = np.exp(th[p:2 * p]); Lc = np.eye(k); Lc[il] = th[2 * p:]
        Lc = Lc / np.linalg.norm(Lc, axis=1, keepdims=True); Phi = Lc @ Lc.T
        Lam = np.zeros((p, k)); Lam[np.arange(p), groups] = lam
        return Lam, Phi, psi
    def f(th):
        Lam, Phi, psi = unpack(th); S = Lam @ Phi @ Lam.T + np.diag(psi)
        s, ld = np.linalg.slogdet(S)
        if s <= 0: return 1e10
        return ld + np.trace(R @ np.linalg.inv(S)) - np.linalg.slogdet(R)[1] - p
    th0 = np.r_[np.full(p, 0.6), np.log(np.full(p, 0.6)), np.full(len(il[0]), 0.3)]
    res = minimize(f, th0, method="L-BFGS-B", options={"maxiter": 20000, "maxfun": 200000})
    Lam, Phi, psi = unpack(res.x); q = 2 * p + len(il[0]); df = p * (p + 1) // 2 - q
    return dict(F=res.fun, chi2=(N - 1) * res.fun, df=df, lam=Lam[np.arange(p), groups], Phi=Phi, psi=psi, ok=bool(res.success),
                Sigma=Lam @ Phi @ Lam.T + np.diag(psi))

def main():
    it = common.load_items(str(pathlib.Path(thiet_lap.DATA) / "khao_sat.xlsx")); N = len(it)
    cols = list(it.columns); groups = np.array([KEYS.index(next(k for k in KEYS if c.startswith(k) and c[len(k):].isdigit())) for c in cols])
    R = np.corrcoef(it.values.T); p = R.shape[0]
    m8 = fit_cfa(R, groups, N); m1 = fit_cfa(R, np.zeros(p, int), N)
    chi0 = (N - 1) * (-np.linalg.slogdet(R)[1]); df0 = p * (p - 1) // 2
    def idx(m):
        d = max(m["chi2"] - m["df"], 0); d0 = max(chi0 - df0, 0)
        cfi = 1 - d / max(d0, d); tli = ((chi0 / df0) - (m["chi2"] / m["df"])) / ((chi0 / df0) - 1)
        rmsea = np.sqrt(d / (m["df"] * (N - 1))); res = R - m["Sigma"]; srmr = np.sqrt((res[np.tril_indices(p)] ** 2).mean())
        return dict(chi2=round(m["chi2"], 1), df=int(m["df"]), chi2_df=round(m["chi2"] / m["df"], 2), CFI=round(cfi, 3), TLI=round(tli, 3), RMSEA=round(rmsea, 3), SRMR=round(srmr, 3), hoi_tu=m["ok"])
    out = {"mo_hinh_8_nhan_to": idx(m8), "mo_hinh_1_nhan_to": idx(m1), "thang_do": {}}
    lam = m8["lam"]; Phi = m8["Phi"]
    for g, kname in enumerate(KEYS):
        l = lam[groups == g]; ave = float((l ** 2).mean()); cr = float(l.sum() ** 2 / (l.sum() ** 2 + (1 - l ** 2).sum()))
        out["thang_do"][kname] = dict(he_so_tai=[round(float(x), 2) for x in l], AVE=round(ave, 3), CR=round(cr, 3), can_AVE=round(np.sqrt(ave), 3))
    H = np.full((8, 8), np.nan)
    for a in range(8):
        for b in range(a + 1, 8):
            ia, ib = np.where(groups == a)[0], np.where(groups == b)[0]
            het = np.abs(R[np.ix_(ia, ib)]).mean()
            mono = lambda ii: np.abs(R[np.ix_(ii, ii)][np.triu_indices(len(ii), 1)]).mean()
            H[a, b] = H[b, a] = het / np.sqrt(mono(ia) * mono(ib))
    out["HTMT"] = pd.DataFrame(H, KEYS, KEYS).round(2).to_dict()
    out["HTMT_lon_nhat"] = round(float(np.nanmax(H)), 2)
    out["tuong_quan_nhan_to"] = pd.DataFrame(Phi, KEYS, KEYS).round(2).to_dict()
    fl = []
    for a in range(8):
        for b in range(a + 1, 8):
            if abs(Phi[a, b]) > min(np.sqrt((lam[groups == a] ** 2).mean()), np.sqrt((lam[groups == b] ** 2).mean())): fl.append(f"{KEYS[a]}-{KEYS[b]}")
    out["vi_pham_Fornell_Larcker"] = fl
    ev = np.sort(np.linalg.eigvalsh(R))[::-1]; out["Harman_ty_le_nhan_to_dau"] = round(float(ev[0] / p), 3)
    o = thiet_lap.OUT / "bo_sung"; o.mkdir(parents=True, exist_ok=True)
    (o / "cfa.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
