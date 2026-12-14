# ================================================================================================
# HanoiQ-Intent | qsim_noisy.py
# BỘ MÔ PHỎNG CÓ NHIỄU (ma trận mật độ, kênh khử cực) cho kịch bản D (không chạy trực tiếp)
# ================================================================================================
import numpy as np
from qsim import ry, rz, had, cnot, zzdiag, zsign

def depol(v, k, p, n):
    if p == 0: return v
    B = v.shape[0]; a, b = 2 ** k, 2 ** (n - 1 - k)
    t = v.reshape(B, a, 2, b, a, 2, b)
    tr = 0.5 * (t[:, :, 0, :, :, 0, :] + t[:, :, 1, :, :, 1, :])
    out = (1 - p) * t
    out[:, :, 0, :, :, 0, :] += p * tr; out[:, :, 1, :, :, 1, :] += p * tr
    return out.reshape(B, -1)

def forward_noisy(ops, ang, cw, n, p):
    B = ang.shape[0]; N = 2 * n; v = np.zeros((B, 4 ** n), np.complex64); v[:, 0] = 1
    for op in ops:
        g = op[0]
        if g == 'H': k = op[1]; v = had(had(v, k, N), k + n, N); qs = [k]
        elif g in ('E', 'Y'):
            k = op[1]; th = ang[:, op[2], k] if g == 'E' else cw[op[2], k, 0]
            v = ry(ry(v, k, th, N), k + n, th, N); qs = [k]
        elif g == 'Z': k = op[1]; th = cw[op[2], k, 1]; v = rz(rz(v, k, th, N), k + n, -th, N); qs = [k]
        elif g == 'P':
            a, b, th = op[1], op[2], cw[op[3], op[1], 2]
            v = v * np.exp(-0.5j * th * (zzdiag(a, b, N) - zzdiag(a + n, b + n, N))); qs = [a, b]
        else: c, t = op[1], op[2]; v = cnot(cnot(v, c, t, N), c + n, t + n, N); qs = [c, t]
        v = v.astype(np.complex64)
        for k in qs: v = depol(v, k, p, n)
    diag = v.reshape(B, 2 ** n, 2 ** n)[:, np.arange(2 ** n), np.arange(2 ** n)].real
    return diag @ zsign(n).T
