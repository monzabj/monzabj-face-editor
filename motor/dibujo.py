"""Dibujar la cabeza por procesador."""
import numpy as np
from . import rapido
from .pes import normales, soldar

R_OJO = .0124


def esfera(n=28):
    t = np.linspace(0, np.pi, n); p = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False); T, Q = np.meshgrid(t, p, indexing="ij")
    V = np.c_[(np.sin(T) * np.cos(Q)).ravel(), (np.sin(T) * np.sin(Q)).ravel(), np.cos(T).ravel()]; F = []
    for i in range(n - 1):
        for j in range(2 * n):
            a, b = i * 2 * n + j, i * 2 * n + (j + 1) % (2 * n); F += [[a, a + 2 * n, b], [b, a + 2 * n, b + 2 * n]]
    color = np.where((V[:, 2] > .978)[:, None], [.01, .01, .01], np.where((V[:, 2] > .87)[:, None], [.10, .055, .03], [.66, .63, .61]))
    return V, np.array(F), color


ESFERA = esfera()


class Escena:
    """Piel (con textura), ojos y opcionalmente pelo."""
    def __init__(s, P, U, F, ojos, tex=None, relieve=None, pelo=None, N=None):
        n = len(P); s.nf = len(F); s.F = np.vstack([F] + [ESFERA[1] + n + k * len(ESFERA[0]) for k in range(len(ojos))]); s.U = U; s.tex, s.rel, s.pelo = tex, relieve, pelo
        s.P = np.vstack([P] + [ESFERA[0] * R_OJO + c for c in ojos]); s.C = np.vstack([np.zeros((n, 3))] + [ESFERA[2]] * len(ojos))
        s.N = np.vstack([normales(P, F, soldar(P)) if N is None else N] + [ESFERA[0]] * len(ojos))

    def ver(s, cam, w=None, h=None, luz=(-.25, .45, .85), amb=.60, dif=.48, esp=.05, borde=0., fondo=.55, extra=False):
        w, h = w or cam.wh[0], h or cam.wh[1]; xy, z = cam.proyectar(s.P); I, B, Z = rapido.triangulos(xy, np.where(z > .02, z, 1e9), s.F, h, w)
        im = np.full((h, w, 3), fondo, "f4"); m = I >= 0; t = I[m]; b = B[m][..., None]; fv = s.F[t]; n = (s.N[fv] * b).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; piel = t < s.nf
        col = np.empty((len(t), 3), "f4"); col[~piel] = (s.C[fv[~piel]] * b[~piel]).sum(1)
        if s.tex is None: col[piel] = .72
        else:
            uv = (s.U[fv[piel]] * b[piel]).sum(1); T = s.tex.shape[0]; col[piel] = rapido.muestras(s.tex, uv[:, 0] * T - .5, uv[:, 1] * T - .5)
            if s.rel is not None: n[piel] = s._relieve(t[piel], uv, n[piel])
        L = s_dir(cam.R.T @ np.array(luz, float)); V = cam.R.T @ [0, 0, 1.]; H = s_dir(L + V); lam = np.clip(n @ L, 0, 1)
        brillo = np.clip(n @ H, 0, 1) ** np.where(piel, 28, 180) * np.where(piel, esp, .9) + np.clip(1 - n @ V, 0, 1) ** 3 * borde
        im[m] = np.clip(col ** 2.2 * (amb + dif * lam)[:, None] * 1.6 + brillo[:, None], 0, 1) ** (1 / 2.2)
        if s.pelo is not None:
            v, u, f, tx = s.pelo; xy, z = cam.proyectar(v); im = rapido.pelo(im, Z, xy, z, u, f, tx)
        return (im, I, B, n, m) if extra else im

    def _relieve(s, t, uv, n):
        tr = s.F[t]; P, U = s.P, s.U; e1, e2 = P[tr[:, 1]] - P[tr[:, 0]], P[tr[:, 2]] - P[tr[:, 0]]; d1, d2 = U[tr[:, 1]] - U[tr[:, 0]], U[tr[:, 2]] - U[tr[:, 0]]
        det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; det = np.where(abs(det) < 1e-12, 1e-12, det)[:, None]
        tg = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det; tg -= n * (tg * n).sum(1, keepdims=True); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
        bt = (e2 * d1[:, :1] - e1 * d2[:, :1]) / det; bt -= n * (bt * n).sum(1, keepdims=True) + tg * (bt * tg).sum(1, keepdims=True); bt /= np.linalg.norm(bt, axis=1, keepdims=True) + 1e-9
        T = s.rel.shape[0]; q = rapido.muestras(s.rel, uv[:, 0] * T - .5, uv[:, 1] * T - .5); r = tg * q[:, :1] + bt * q[:, 1:2] + n * q[:, 2:3]
        return np.nan_to_num(r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-9))


def s_dir(v): return v / (np.linalg.norm(v) + 1e-12)
