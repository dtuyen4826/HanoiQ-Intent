# ================================================================================================
# HanoiQ-Intent | chay_lai.py  –  FILE CHẠY CHÍNH, tái lập toàn bộ kết quả của bài báo
#
#   python chay_lai.py               Tạo Bảng 1–3 và Hình 1–4 từ kết quả đã lưu trong ket_qua/  (khoảng 20 giây)
#   python chay_lai.py tat-ca -n 4   Huấn luyện lại TOÀN BỘ thí nghiệm rồi tạo bảng và hình  (10–12 giờ với 4 lõi)
#   python chay_lai.py kiem-tra      Kiểm tra dữ liệu, 20 lần chia và bộ phiếu nhiễu  (vài giây)
#
# Các bước riêng của thí nghiệm chính (9 mô hình × kịch bản A, B, S2, S1, C × 20 lần chia; mục 2.3–3.2):
#   python chay_lai.py tinh-chinh -n 4   chọn siêu tham số 6 mô hình cổ điển
#   python chay_lai.py chay -n 4         huấn luyện mọi mô hình -> ket_qua/chay_lai/ket_qua_chay_lai.csv
#   python chay_lai.py tong-hop          Bảng 2, Bảng 3 -> ket_qua/chay_lai/bang_du_lieu_sach.csv, bang_kich_ban_nhieu.csv
# Mỗi bước tự bỏ qua phần đã chạy xong: nếu bị ngắt, chạy lại đúng lệnh là tiếp tục.
# ================================================================================================
import sys, pathlib, argparse, itertools, json, time, warnings
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import thiet_lap
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from sklearn.model_selection import KFold, GridSearchCV, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, HuberRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from common import load_xy, metrics
from model_hqcnn import HQCNN, CONFIG

warnings.filterwarnings("ignore")
DATA_XLSX = HERE / "du_lieu_chay_lai.xlsx"
OUT = thiet_lap.OUT / "chay_lai"; OUT.mkdir(exist_ok=True, parents=True)
SEEDS = [42] + list(range(1, 20))
LEVELS = {"A": list(range(0, 101, 10)), "B": list(range(0, 101, 10)), "S2": list(range(0, 51, 10)), "S1": list(range(0, 51, 10))}
C_SIGMAS = [0.0, 0.05, 0.10, 0.15, 0.20]
CLASSICAL = ["OLS", "Huber", "SVR", "RF", "GB", "MLP"]
NEURAL = ["HQCNN", "TanhNet"]

GRIDS = {
    "OLS":   (lambda s: make_pipeline(StandardScaler(), LinearRegression()), {}),
    "Huber": (lambda s: make_pipeline(StandardScaler(), HuberRegressor(max_iter=2000)),
              {"huberregressor__epsilon": [1.1, 1.35, 1.75], "huberregressor__alpha": [1e-4, 1e-2, 1.0]}),
    "SVR":   (lambda s: make_pipeline(StandardScaler(), SVR(kernel="rbf")),
              {"svr__C": [0.3, 1, 3, 10], "svr__gamma": [0.01, 0.03, 0.1], "svr__epsilon": [0.1, 0.2, 0.4]}),
    "RF":    (lambda s: RandomForestRegressor(n_estimators=300, random_state=s, n_jobs=1),
              {"min_samples_leaf": [1, 3, 5, 10], "max_features": [0.33, 0.66, 1.0]}),
    "GB":    (lambda s: GradientBoostingRegressor(subsample=0.8, random_state=s),
              {"n_estimators": [100, 200, 400], "learning_rate": [0.03, 0.1], "max_depth": [1, 2, 3]}),
    "MLP":   (lambda s: make_pipeline(StandardScaler(), MLPRegressor(activation="relu", solver="lbfgs", max_iter=3000, random_state=s)),
              {"mlpregressor__hidden_layer_sizes": [(16,), (16, 8)], "mlpregressor__alpha": [0.3, 1.0, 3.0, 10.0]}),
}

_cache = {}
def data():
    if not _cache:
        f = pathlib.Path(thiet_lap.DATA) / "khao_sat.xlsx"
        if not f.exists(): f = HERE / "khao_sat.xlsx"
        X, y = load_xy(str(f))
        x = pd.ExcelFile(DATA_XLSX)
        ch = x.parse("chia_du_lieu"); nh = x.parse("phieu_nhieu"); nc = x.parse("nhieu_kich_ban_C")
        assert len(ch) == len(y), "So phieu trong khao_sat.xlsx khac voi tep chia du lieu"
        assert np.allclose(ch["YDMS"].values, y), "Thu tu phieu trong khao_sat.xlsx khac voi tep chia du lieu"
        _cache.update(X=X, y=y, chia=ch, nhieu=nh, nc=nc)
    return _cache

def get_split(seed):
    d = data(); g = d["chia"][f"lan_chia_{seed}"].values
    return [np.where(g == t)[0] for t in ("huan_luyen", "xac_thuc", "kiem_tra")]

FEATS = ["GC", "CL", "DG", "KM", "NT", "TC", "XH"]
def get_noise(seed, kb):
    nh = data()["nhieu"]; t = nh[(nh.lan_chia == seed) & (nh.kich_ban == kb)].sort_values("thu_tu")
    return t[FEATS].values.astype(float), t["YDMS"].values.astype(float)

def contaminate(Xtr, ytr, Xva, yva, Xn, yn, k):
    tr = [i for i in range(k) if i % 10 < 8]; va = [i for i in range(k) if i % 10 >= 8]
    return np.vstack([Xtr, Xn[tr]]), np.concatenate([ytr, yn[tr]]), np.vstack([Xva, Xn[va]]), np.concatenate([yva, yn[va]])

def hqcnn_cfg(seed, name):
    cfg = dict(CONFIG)
    if name == "TanhNet": cfg["quantum"] = False
    f = OUT / "cau_hinh_hqcnn_theo_lan_chia.csv"
    if f.exists():
        c = pd.read_csv(f).set_index("lan_chia").loc[seed]
        if name == "HQCNN": cfg.update(entangler=c.entangler, n_layers=int(c.n_layers), reupload=bool(c.reupload))
    return cfg

def fit_neural(name, seed, Xtr, ytr, Xva, yva, Xtests):
    cfg = hqcnn_cfg(seed, name)
    sc = StandardScaler().fit(Xtr)
    m1 = HQCNN(seed=seed, **cfg).fit(sc.transform(Xtr), ytr, sc.transform(Xva), yva)
    E = int(m1.best_epoch)
    Xa, ya = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]); sc2 = StandardScaler().fit(Xa)
    cfg2 = {**cfg, "epochs": E, "patience": E + 1, "min_delta": -1e18}
    m2 = HQCNN(seed=seed, **cfg2).fit(sc2.transform(Xa), ya, sc2.transform(Xa[:2]), ya[:2])
    out = {"chi_huan_luyen": [m1.predict(sc.transform(Xt)) for Xt in Xtests],
           "huan_luyen_xac_thuc": [m2.predict(sc2.transform(Xt)) for Xt in Xtests]}
    return out, E

def fit_classical(name, seed, Xa, ya, Xtests, params, clip=False):
    mk, _ = GRIDS[name]; m = mk(seed)
    if params: m.set_params(**params)
    if clip: Xa = np.clip(Xa, 1, 5); Xtests = [np.clip(Xt, 1, 5) for Xt in Xtests]
    m.fit(Xa, ya); return [m.predict(Xt) for Xt in Xtests]

def load_params():
    f = OUT / "sieu_tham_so_theo_lan_chia.csv"
    if not f.exists(): sys.exit("Chua co sieu_tham_so_theo_lan_chia.csv: chay buoc 'tinh-chinh' truoc.")
    t = pd.read_csv(f); P = {}
    for _, r in t.iterrows():
        P[(r.mo_hinh, int(r.lan_chia))] = json.loads(r.tham_so, object_hook=lambda d: {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})
    return P

def kiem_tra():
    d = data(); print(f"So phieu: {len(d['y'])}; trung binh YDMS {d['y'].mean():.3f}")
    for s in SEEDS:
        tr, va, te = get_split(s); assert len(set(tr) | set(va) | set(te)) == len(d["y"])
    print("Kich thuoc lan chia (huan luyen / xac thuc / kiem tra):", [len(i) for i in get_split(42)])
    print(d["nhieu"].groupby("kich_ban").size().div(len(SEEDS)).rename("so phieu nhieu moi lan chia").to_string())
    print("OK: du lieu, 20 lan chia va bo phieu nhieu khop nhau.")

def job_tune(a):
    name, seed = a; d = data(); tr, va, te = get_split(seed); dev = np.concatenate([tr, va])
    mk, grid = GRIDS[name]
    if not grid: return dict(mo_hinh=name, lan_chia=seed, tham_so="{}", R2_kdc=np.nan)
    g = GridSearchCV(mk(seed), grid, cv=KFold(5, shuffle=True, random_state=seed), scoring="r2", n_jobs=1).fit(d["X"][dev], d["y"][dev])
    return dict(mo_hinh=name, lan_chia=seed, tham_so=json.dumps(g.best_params_), R2_kdc=g.best_score_)

def tinh_chinh(n, seeds):
    f = OUT / "sieu_tham_so_theo_lan_chia.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["mo_hinh", "lan_chia"])
    jobs = [(m, s) for s in seeds for m in CLASSICAL if not ((done.mo_hinh == m) & (done.lan_chia == s)).any()]
    with Pool(n) as P:
        for i, r in enumerate(P.imap_unordered(job_tune, jobs)):
            done = pd.concat([done, pd.DataFrame([r])]); done.to_csv(f, index=False); print(f"[{i+1}/{len(jobs)}] {r['mo_hinh']} lan chia {r['lan_chia']}: {r['tham_so']}", flush=True)

CAND = {}
for ent in ("cnot", "zz"):
    for L in (1, 2, 3):
        for re_ in (False, True):
            if L == 1 and re_: continue
            CAND[f"{ent}|L={L}|lap={'co' if re_ else 'khong'}"] = dict(entangler=ent, n_layers=L, reupload=re_)

def job_cand(a):
    seed, name, i, trf, vaf = a; d = data(); tr, va, _ = get_split(seed); dev = np.concatenate([tr, va])
    Xd, yd = d["X"][dev], d["y"][dev]; ntr = int(round(0.8 * len(trf)))
    r = np.random.default_rng(seed + i).permutation(trf); a_, b_ = r[:ntr], r[ntr:]
    sc = StandardScaler().fit(Xd[a_]); m = HQCNN(seed=i, **{**CONFIG, **CAND[name]}).fit(sc.transform(Xd[a_]), yd[a_], sc.transform(Xd[b_]), yd[b_])
    e = yd[vaf] - m.predict(sc.transform(Xd[vaf]))
    return dict(lan_chia=seed, cau_hinh=name, fold=i, R2=1 - (e ** 2).sum() / ((yd[vaf] - yd[a_].mean()) ** 2).sum())

def chon_hqcnn(n, seeds):
    f = OUT / "chon_hqcnn_chi_tiet.csv"; done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["lan_chia", "cau_hinh", "fold"])
    jobs = []
    for s in seeds:
        tr, va, _ = get_split(s); nd = len(tr) + len(va)
        for i, (trf, vaf) in enumerate(KFold(5, shuffle=True, random_state=s).split(np.arange(nd))):
            for c in CAND:
                if not ((done.lan_chia == s) & (done.cau_hinh == c) & (done.fold == i)).any(): jobs.append((s, c, i, trf, vaf))
    with Pool(n) as P:
        for k, r in enumerate(P.imap_unordered(job_cand, jobs)):
            done = pd.concat([done, pd.DataFrame([r])]); done.to_csv(f, index=False)
            if k % 10 == 0: print(f"[{k+1}/{len(jobs)}]", flush=True)
    g = done.groupby(["lan_chia", "cau_hinh"]).R2.mean().reset_index().sort_values("R2", ascending=False).groupby("lan_chia").head(1)
    g["entangler"] = g.cau_hinh.str.split("|").str[0]; g["n_layers"] = g.cau_hinh.str.extract(r"L=(\d)").astype(int)
    g["reupload"] = g.cau_hinh.str.contains("lap=co"); g.to_csv(OUT / "cau_hinh_hqcnn_theo_lan_chia.csv", index=False); print(g.to_string(index=False))

def job_run(a):
    model, seed, kb, P = a; d = data(); X, y = d["X"], d["y"]; tr, va, te = get_split(seed)
    Xtr, Xva, Xte, ytr, yva, yte = X[tr], X[va], X[te], y[tr], y[va], y[te]
    rows = []
    if kb == "C":
        nc = d["nc"]; Xts = []
        for sg in C_SIGMAS:
            t = nc[(nc.lan_chia == seed) & (nc.sigma == sg)].sort_values("thu_tu")
            assert (t["stt_phieu_kiem_tra"].values - 1 == te).all(), "Thu tu phieu kiem tra khong khop"
            Xts.append(Xte + t[FEATS].values)
        if model in NEURAL:
            out, E = fit_neural(model, seed, Xtr, ytr, Xva, yva, Xts)
            for ban, ps in out.items():
                for sg, p in zip(C_SIGMAS, ps): rows.append(dict(mo_hinh=model, ban=ban, lan_chia=seed, kich_ban=kb, muc=sg, epoch=E, **metrics(yte, p)))
        else:
            ps = fit_classical(model.replace("-cat", ""), seed, np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), Xts, P.get((model.replace("-cat", ""), seed), {}), clip=model.endswith("-cat"))
            for sg, p in zip(C_SIGMAS, ps): rows.append(dict(mo_hinh=model, ban="huan_luyen_xac_thuc", lan_chia=seed, kich_ban=kb, muc=sg, **metrics(yte, p)))
        return rows
    Xn, yn = get_noise(seed, kb)
    for k in LEVELS[kb]:
        if k == 0 and kb != "A": continue
        a_, b_, c_, d_ = contaminate(Xtr, ytr, Xva, yva, Xn, yn, k)
        if model in NEURAL:
            out, E = fit_neural(model, seed, a_, b_, c_, d_, [Xte])
            for ban, ps in out.items(): rows.append(dict(mo_hinh=model, ban=ban, lan_chia=seed, kich_ban=kb, muc=k, epoch=E, **metrics(yte, ps[0])))
        else:
            base = model.replace("-cat", "")
            p = fit_classical(base, seed, np.vstack([a_, c_]), np.concatenate([b_, d_]), [Xte], P.get((base, seed), {}), clip=model.endswith("-cat"))[0]
            rows.append(dict(mo_hinh=model, ban="huan_luyen_xac_thuc", lan_chia=seed, kich_ban=kb, muc=k, **metrics(yte, p)))
    return rows

def chay(n, seeds):
    P = load_params(); f = OUT / "ket_qua_chay_lai.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["mo_hinh", "lan_chia", "kich_ban"])
    jobs = []
    for kb in ("A", "B", "S2", "S1", "C"):
        models = NEURAL + CLASSICAL + (["OLS-cat", "Huber-cat"] if kb == "S2" else [])
        for s in seeds:
            for m in models:
                if not ((done.mo_hinh == m) & (done.lan_chia == s) & (done.kich_ban == kb)).any(): jobs.append((m, s, kb, P))
    jobs.sort(key=lambda j: j[0] not in NEURAL)
    t0 = time.time()
    with Pool(n) as Pp:
        for i, r in enumerate(Pp.imap_unordered(job_run, jobs, chunksize=1)):
            done = pd.concat([done, pd.DataFrame(r)]); done.to_csv(f, index=False)
            print(f"[{i+1}/{len(jobs)}] {r[0]['mo_hinh']} | lan chia {r[0]['lan_chia']} | kich ban {r[0]['kich_ban']} | {time.time()-t0:.0f} giay", flush=True)

RATIO = 0.25
def nb(dv):
    dv = np.asarray(dv, float); J = len(dv); m = dv.mean(); se = np.sqrt((1 / J + RATIO) * dv.var(ddof=1)); h = stats.t.ppf(.975, J - 1) * se
    return m, m - h, m + h, 2 * stats.t.sf(abs(m / se), J - 1) if se > 0 else 1.0
def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for i, j in enumerate(o): run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1, run)
    return adj

def tong_hop():
    r = pd.read_csv(OUT / "ket_qua_chay_lai.csv")
    main = r[r.ban == "huan_luyen_xac_thuc"]
    def piv(kb, k): t = main[(main.kich_ban == ("A" if k == 0 else kb)) & (main.muc == k)]; return t.pivot_table(index="lan_chia", columns="mo_hinh", values="R2")
    lines = []
    p0 = piv("A", 0); H = p0["HQCNN"]; res = []
    for m in [c for c in p0.columns if c != "HQCNN"]:
        dm, lo, hi, p = nb(H - p0[m]); res.append([m, p0[m].mean(), p0[m].std(), dm, lo, hi, p])
    t = pd.DataFrame(res, columns=["mo_hinh", "R2", "DLC", "HQCNN_tru_mo_hinh", "KTC_duoi", "KTC_tren", "p"])
    main5 = t.mo_hinh.isin(["OLS", "SVR", "RF", "GB", "MLP"]); t.loc[main5, "p_Holm"] = holm(t.loc[main5, "p"].values)
    t = pd.concat([pd.DataFrame([["HQCNN", H.mean(), H.std(), np.nan, np.nan, np.nan, np.nan, np.nan]], columns=t.columns), t]).sort_values("R2", ascending=False)
    t.to_csv(OUT / "bang_du_lieu_sach.csv", index=False); lines.append("== Du lieu sach (20 lan chia chung)\n" + t.round(3).to_string(index=False))
    out = []
    for kb, k in (("A", 100), ("B", 100), ("S2", 50), ("S1", 50)):
        pk = piv(kb, k)
        for m in pk.columns:
            row = dict(kich_ban=kb, k=k, mo_hinh=m, R2=pk[m].mean(), DLC=pk[m].std())
            if m != "HQCNN": dm, lo, hi, p = nb(pk["HQCNN"] - pk[m]); row.update(HQCNN_tru_mo_hinh=dm, KTC_duoi=lo, KTC_tren=hi, p=p)
            out.append(row)
    t = pd.DataFrame(out); t.to_csv(OUT / "bang_kich_ban_nhieu.csv", index=False); lines.append("== Muc cay cao nhat\n" + t.round(3).to_string(index=False))
    nn = r[(r.kich_ban == "A") & (r.muc == 0) & r.mo_hinh.isin(NEURAL)].pivot_table(index=["mo_hinh", "lan_chia"], columns="ban", values="R2")
    for m in NEURAL:
        x = nn.loc[m]; dm, lo, hi, p = nb(x["huan_luyen_xac_thuc"] - x["chi_huan_luyen"])
        lines.append(f"== {m}: khop tren huan luyen + xac thuc so voi chi huan luyen (du lieu sach): {dm:+.3f} [{lo:.3f}; {hi:.3f}], p = {p:.3f}")
    txt = "\n\n".join(lines); (OUT / "tong_hop.txt").write_text(txt, encoding="utf-8"); print(txt)

# ---------------------------------------------------------------- chạy các file khác theo thứ tự của bài
HUAN_LUYEN = [  # (mô tả, lệnh) – chỉ chạy với "tat-ca"
    ("Mục 2.2 – chọn cấu hình mạch (13 ứng viên)",          ["01_chon_cau_hinh_hqcnn.py", "{n}"]),
    ("Mục 2.3 – chọn siêu tham số mô hình cổ điển",          ["chay_lai.py", "tinh-chinh", "--so-loi", "{n}"]),
    ("Mục 3.1–3.2 – thí nghiệm chính",                       ["chay_lai.py", "chay", "--so-loi", "{n}"]),
    ("Mục 2.2 – chọn cấu hình lồng nhau",                    ["bo_sung.py", "chon-long-nhau", "--so-loi", "{n}"]),
    ("Mục 2.2 – HQCNN với cấu hình chọn lồng nhau",           ["bo_sung.py", "hqcnn-long-nhau", "--so-loi", "{n}"]),
    ("Mục 3.3 – TanhMLP",                                     ["bo_sung.py", "tanhmlp", "--so-loi", "{n}"]),
    ("Mục 3.2 – giao thức đối xứng",                          ["bo_sung.py", "doi-xung", "--so-loi", "{n}"]),
    ("Mục 3.2, 4 – loại phiếu nghi ngờ, dừng sớm cắt tỉa",    ["bo_sung.py", "phu", "--so-loi", "{n}"]),
    ("Mục 3.3 – cắt bỏ trên 20 lần chia",                     ["bo_sung_2.py", "cat-bo", "--so-loi", "{n}"]),
    ("Mục 4 – dừng sớm theo mất mát Huber",                   ["bo_sung_2.py", "dung-som-huber", "--so-loi", "{n}"]),
    ("Mục 3.5 – IsingZZ phân rã CNOT–RZ–CNOT",                ["bo_sung_2.py", "D-phan-ra", "--so-loi", "{n}"]),
    ("Mục 3.3 – biến đích có cài tương tác",                  ["tuong_tac.py", "chay", "--so-loi", "{n}"]),
    ("Mục 3.4–3.5 – nhiễu khử cực",                           ["16_nhieu_phan_cung_D.py"]),
    ("Mục 3.4–3.5 – tổng hợp nhiễu khử cực",                  ["17_phan_tich_D.py"]),
    ("Mục 3.4 – cấy phiếu mâu thuẫn trên 20 lần chia (cần cho bước sau)", ["13_cay_nhieu_giai_doan_2.py"]),
    ("Mục 3.4 – đối chiếu Mệnh đề 1, 3, 4",                   ["23_doi_chieu_ly_thuyet.py"]),
    ("Mục 4 – ít dữ liệu",                                    ["18_it_du_lieu_va_sieu_nhieu.py"]),
    ("Mục 4 – 28 phát biểu, kernel lượng tử",                 ["21_dau_vao_28_cau_kernel_tran_nhieu.py"]),
]
BANG_HINH = [   # chỉ đọc ket_qua/, chạy vài giây
    ("Bảng 2, Bảng 3",                                        ["chay_lai.py", "tong-hop"]),
    ("Tổng hợp phân tích bổ sung",                            ["bo_sung.py", "tong-hop"]),
    ("CFA, HTMT, Fornell–Larcker, Harman",                    ["cfa.py"]),
    ("Bảng 1 (α, ω, CR, AVE)",                                ["bang_1.py"]),
    ("Hình 1",                                                ["hinh_1.py"]),
    ("Hình 2, Hình 4",                                        ["hinh_peerj.py"]),
    ("Hình 3",                                                ["tuong_tac.py", "hinh"]),
]


def _goi(buoc, n):
    import subprocess
    for i, (mo_ta, lenh) in enumerate(buoc):
        lenh = [c.format(n=n) for c in lenh]
        print(f"\n>>> {mo_ta}:  python {' '.join(lenh)}", flush=True)
        if subprocess.run([sys.executable, str(HERE / lenh[0])] + lenh[1:], cwd=HERE).returncode != 0:
            con_lai = ["python " + " ".join(c.format(n=n) for c in l) for _, l in buoc[i:]]
            sys.exit(f"LỖI ở bước: {mo_ta}.\nCác bước trước đã xong, KHÔNG cần chạy lại tat-ca. "
                     "Sửa lỗi rồi chạy lần lượt các lệnh còn lại:\n  " + "\n  ".join(con_lai)
                     + "\n  python chay_lai.py")


CAN_CO = ["chay_lai/ket_qua_chay_lai.csv", "bo_sung/tong_hop.csv", "tuong_tac/ket_qua_tuong_tac.csv", "ket_qua_nhieu_luong_tu.csv"]


def bang_hinh():
    thieu = [f for f in CAN_CO if not (HERE / "ket_qua" / f).exists()]
    if thieu:
        sys.exit("Chưa có kết quả huấn luyện trong thư mục ket_qua/ (thiếu: " + ", ".join(thieu) + ").\n"
                 "Hãy chạy toàn bộ thí nghiệm từ đầu:   python chay_lai.py tat-ca -n 4   (nhiều giờ)")
    _goi(BANG_HINH, 1)
    print("\nXONG. Bảng 1 và Hình 1–4: thư mục hinh/ (Bang_1.png, Hinh_1.png ... Hinh_4.png)")
    print("Bảng 2, Bảng 3: ket_qua/chay_lai/bang_du_lieu_sach.csv, ket_qua/chay_lai/bang_kich_ban_nhieu.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tái lập kết quả bài báo HanoiQ-Intent")
    ap.add_argument("buoc", nargs="?", default="bang-hinh",
                    choices=["bang-hinh", "tat-ca", "kiem-tra", "tinh-chinh", "chon-hqcnn", "chay", "tong-hop"])
    ap.add_argument("--so-loi", "-n", type=int, default=2, help="số lõi CPU")
    ap.add_argument("--nhanh", action="store_true", help="chi chay lan chia 42 de thu")
    a = ap.parse_args(); seeds = [42] if a.nhanh else SEEDS
    if a.buoc == "bang-hinh": bang_hinh()
    if a.buoc == "tat-ca": kiem_tra(); _goi(HUAN_LUYEN, a.so_loi); bang_hinh()
    {"kiem-tra": kiem_tra, "tong-hop": tong_hop}.get(a.buoc, lambda: None)()
    if a.buoc == "tinh-chinh": tinh_chinh(a.so_loi, seeds)
    if a.buoc == "chon-hqcnn": chon_hqcnn(a.so_loi, seeds)
    if a.buoc == "chay": chay(a.so_loi, seeds)
