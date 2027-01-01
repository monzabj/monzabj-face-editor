"""Pega la cabeza del juego sobre la cara que arma el motor de detalle (ver detalle.py).

La cara de adentro (ojos, nariz, boca, mejillas) la pone el motor; el contorno y el resto de la cabeza, el ajuste de siempre,
que sigue mejor los bordes. Los parpados y los labios se guian por los puntos de cada foto."""
import numpy as np
from . import forma, luz, pes, rapido
from .imagen import borroso, escalon as esc
from .piel import Lienzo

ADENTRO = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 95, 88, 178, 87, 14, 317, 402, 318, 324]; ARRIBA = [13, 82, 81, 80, 191, 312, 311, 310, 415]; ABAJO = [14, 87, 178, 88, 95, 317, 402, 318, 324]
LABIO = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375]; PARPADOS = [246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249, 263]


def _igualar(a, b, w):
    """Escala, giro y corrimiento que llevan los puntos a sobre los b."""
    w = w / w.sum(); ca, cb = w @ a, w @ b; A, B = a - ca, b - cb; U, S, V = np.linalg.svd((A * w[:, None]).T @ B); D = np.diag([1, 1, np.sign(np.linalg.det(U @ V))]); R = (U @ D @ V).T; s = (S * np.diag(D)).sum() / (w @ (A ** 2).sum(1)); return lambda x: s * (x - ca) @ R.T + cb


def _cercano(Q, V, T, n=10):
    """Punto de la superficie (V, T) mas cercano a cada Q: (lugar, hacia donde mira, distancia)."""
    c = V[T].mean(1); o, N, d = np.zeros_like(Q), np.zeros_like(Q), np.full(len(Q), 9.); orden = np.argsort(c[:, 1]); cy = c[orden, 1]
    for s in np.array_split(np.argsort(Q[:, 1]), max(1, len(Q) // 60)):      # de a franjas de altura: comparar todo con todo tarda mucho mas
        q = Q[s]; a, b = np.searchsorted(cy, [q[:, 1].min() - .012, q[:, 1].max() + .012]); cand = orden[a:b] if b - a > 4 * n else np.arange(len(c)); D = ((q[:, None] - c[cand][None]) ** 2).sum(2); K = cand[np.argpartition(D, n, 1)[:, :n]]
        for m in range(n):
            t = T[K[:, m]]; A, B, C = V[t[:, 0]], V[t[:, 1]], V[t[:, 2]]; ab, ac = B - A, C - A; nn = np.cross(ab, ac); ar = (nn ** 2).sum(1) + 1e-18; r = q - A; g = (np.cross(ab, r) * nn).sum(1) / ar; h = (np.cross(r, ac) * nn).sum(1) / ar; l = np.clip(np.stack([1 - g - h, h, g], 1), 0, 1); l /= l.sum(1, keepdims=True); p = A * l[:, :1] + B * l[:, 1:2] + C * l[:, 2:]
            w = np.linalg.norm(p - q, axis=1); k = w < d[s]; i = s[k]; d[i] = w[k]; o[i] = p[k]; N[i] = nn[k] / np.sqrt(ar[k])[:, None]
    return o, N, d


def _visibles(p):
    """Que puntos se ven de afuera: lo de adentro de la boca, la nariz y los parpados no se apoya en nada."""
    F = forma.F; v = np.zeros(len(p), bool)
    for a in np.radians((-60, -35, -15, 0, 15, 35, 60)):
        for b in np.radians((0, -25)):
            R = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); q = (p - [0, 1.66, .09]) @ R.T; xy = np.c_[q[:, 0] * 4000 + 500, 600 - q[:, 1] * 4000]; I = rapido.triangulos(xy, 1 - q[:, 2], F, 1200, 1000)[0]; n = np.bincount(I[I >= 0], minlength=len(F)); e1, e2 = xy[F[:, 1]] - xy[F[:, 0]], xy[F[:, 2]] - xy[F[:, 0]]; ar = abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2; v[F[(n > .55 * np.maximum(ar, 1)) & (ar > 3)]] = True
    return v | v[forma.SOLD]


def _puntos(r, puntos, H, T):
    """Los 478 puntos de cada foto, llevados a la superficie del motor. Devuelve (lugar de cada uno, cuanto cambia entre fotos)."""
    S = []
    for X, xy, M, P in zip(r["caras"], r["proy"], r["M"], puntos):
        X = X.astype(float); xy = xy.astype(float).copy(); xy[:, 1] = 223 - xy[:, 1]; A = np.linalg.lstsq(np.c_[X, np.ones(len(X))], xy, rcond=None)[0].T; d = np.cross(A[0, :3], A[1, :3]); h = X @ (d / np.linalg.norm(d)); h = h if np.corrcoef(h, X[:, 2])[0, 1] > 0 else -h
        k = 5.; p = (np.c_[P[:, :2], np.ones(len(P))] @ np.asarray(M).T) * k; I, B, _ = rapido.triangulos(xy * k, 20 - h, T, int(224 * k), int(224 * k)); q = np.clip(p.round().astype(int), 0, int(224 * k) - 1); t = I[q[:, 1], q[:, 0]]; b = B[q[:, 1], q[:, 0]].astype(float); b /= np.maximum(b.sum(1, keepdims=True), 1e-9); z = (H[T[np.maximum(t, 0)]] * b[..., None]).sum(1); z[t < 0] = np.nan; S.append(z)
    S = np.stack(S)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore"); L = np.nanmedian(S, 0); return L, np.nanmedian(np.linalg.norm(S - L, axis=2), 0)


def unir(p0, r, puntos):
    """p0: cara del ajuste de siempre (malla estadistica). r: lo que devolvio el motor. puntos: los 478 de cada foto, en el mismo orden.
    Devuelve (malla nueva, superficie del motor en el lugar de la cabeza, sus triangulos)."""
    F, sold, MU = forma.F, forma.SOLD, forma.MU; T = r["tri"].astype("i4"); H = r["caras"].mean(0).astype(float); n = len(MU); L, disp = _puntos(r, puntos, H, T); t, ba, _ = forma.puntos_en_malla(0.); Fj = F[t]; lm = lambda p: (p[Fj] * ba[..., None]).sum(1); l0 = lm(p0)
    ok = np.isfinite(L).all(1); ok[468:] = False; ok[forma.CONTORNO] = ok[forma.FRENTE] = ok[forma.CEJAS] = False; w = np.zeros(478); w[ok] = 1 / (disp[ok] * 100 + .5); al = _igualar(np.nan_to_num(L), l0, w); esc_ = np.linalg.norm(al(np.array([[1., 0, 0]])) - al(np.zeros((1, 3)))); H = al(H); L = al(L); disp = disp * esc_ * 1e3
    if np.median(np.linalg.norm(L[ok] - l0[ok], axis=1)) > .010: raise RuntimeError("la cara del motor no coincide con las fotos")
    # vecinos, para que la malla se mueva sin arrugarse
    ve = [set() for _ in range(n)]
    for a, b, c in sold[F]: ve[a] |= {b, c}; ve[b] |= {a, c}; ve[c] |= {a, b}
    I, J = np.concatenate([np.full(len(v), i) for i, v in enumerate(ve)]).astype(int), np.concatenate([np.array(sorted(v), int) for v in ve]); gr = np.maximum(np.bincount(I, minlength=n), 1)
    junta = lambda a, i: np.stack([np.bincount(i, a[:, k], n) for k in range(3)], 1); lap = lambda d: d - junta(d[J], I) / gr[:, None]; lapt = lambda e: e - junta((e / gr[:, None])[I], J)
    ed = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); cod, c = np.unique(ed[:, 0].astype("i8") * len(H) + ed[:, 1], return_counts=True); Hb = H[np.unique(np.r_[cod[c == 1] // len(H), cod[c == 1] % len(H)])]; Hb = Hb[Hb[:, 1] > p0[:, 1].min()]      # borde de la cara del motor: ahi no vale
    x, y, z = MU.T; ax = abs(x); usar = esc(.055, .085, z) * (1 - esc(1.716, 1.728, y)) * esc(1.574, 1.586, y) * (1 - np.exp(-(((ax - .0315) / .0165) ** 2 + ((y - 1.6995) / .0085) ** 2) ** 2) * (z > .11)); usar[(ax < .0125) & (y > 1.644) & (y < 1.6575) & (z > .146)] *= .15; usar[(ax < .028) & (y > 1.624) & (y < 1.638) & (z > .13)] *= .45; usar *= _visibles(p0)
    wl = np.zeros(478); g = np.isfinite(L).all(1); wl[g] = 1 / (1 + disp[g] ** 2); wl[468:] = 0; wl[forma.CONTORNO] = wl[forma.FRENTE] = 0; wl[forma.CEJAS] *= .15; wl[ADENTRO] = 0; wl[LABIO] *= 1.6; wl[PARPADOS] *= 2.5; wl *= 1.2; L = np.nan_to_num(L); wi = np.zeros(478); wi[ARRIBA] = wi[ABAJO] = .5; linea = .5 * (L[ARRIBA] + L[ABAJO]); fijo = 3 * (1 - esc(.045, .075, z) * (1 - esc(1.735, 1.752, y)) * esc(1.555, 1.575, y)) + .02; d = np.zeros((n, 3)); cen = np.array([0, 1.66, .04])

    def repartir(e): return sum(junta(e * ba[:, k:k + 1], Fj[:, k]) for k in range(3))
    for la in (60, 40, 25, 16, 10, 7, 5, 3.5, 2.5, 2, 1.6, 1.3, 1.1, 1.):      # primero casi rigida, despues cada vez mas suelta
        q = p0 + d; o, N, dist = _cercano(q, H, T); N = N * np.sign((N * (q - cen)).sum(1))[:, None]; lb = np.sqrt(((q[:, None] - Hb[None]) ** 2).sum(2)).min(1); nq = pes.normales(q, F, sold); nq = nq * np.sign((nq * (q - cen)).sum(1))[:, None]; ws = usar * esc(.002, .010, lb) * np.exp(-(dist / .010) ** 2) * np.clip((N * nq).sum(1), 0, 1) ** 2
        lq = lm(q); ri = np.zeros((478, 3)); ri[ARRIBA] = ri[ABAJO] = linea - .5 * (lq[ARRIBA] + lq[ABAJO]); ri[:, 2] = 0      # la linea de la boca solo sube o baja; la profundidad la ponen los labios de afuera

        def A(v): e = lm(v); e2 = wl[:, None] * e; e2[:, :2] += wi[:, None] * e[:, :2]; return la * lapt(lap(v)) + fijo[:, None] * v + (ws * (N * v).sum(1))[:, None] * N + .05 * ws[:, None] * v + repartir(e2)
        b = -(la * lapt(lap(d)) + fijo[:, None] * d) + (ws * (N * (o - q)).sum(1))[:, None] * N + repartir(wl[:, None] * (L - lq) + wi[:, None] * ri); v = np.zeros_like(d); r_ = b.copy(); s = r_.copy(); rr = (r_ * r_).sum(); tope = 1e-10 * rr
        for _ in range(160):
            As = A(s); a = rr / max((s * As).sum(), 1e-30); v += a * s; r_ -= a * As; r2 = (r_ * r_).sum()
            if r2 < tope: break
            s = r_ + r2 / rr * s; rr = r2
        d += v
    p = p0 + d[sold]
    # el contorno queda el del ajuste de siempre; comisuras y bolsas de los ojos se promedian con el otro lado (es lo mas flojo del motor)
    co = esc(.030, .055, ax) * (1 - esc(1.688, 1.706, y)) * esc(1.585, 1.600, y); p = p + (p0 - p) * (co[:, None] * [1., .5, .5]); dm = p - MU; D = ((MU[:, None] * [-1, 1, 1] - MU[None]) ** 2).sum(2); j = D.argmin(1); zona = np.maximum(np.exp(-(((ax - .0235) / .011) ** 2 + ((y - 1.632) / .008) ** 2) ** 2) * (z > .11), np.exp(-(((ax - .034) / .020) ** 2 + ((y - 1.685) / .0085) ** 2) ** 2) * (z > .09)); p = p + (dm[j] * [-1, 1, 1] - dm) * (.5 * zona * (np.sqrt(D.min(1)) < .003))[:, None]
    return p, H.astype("f4"), T


def relieve(cab, H, T, lado=1024, liso=3.5):
    """Lo que la malla del juego no llega a dibujar y el motor si (pliegues, aletas de la nariz, menton), como relieve: dict(nx, ny, W)."""
    b = cab.base; P = cab.P; li = Lienzo(lado); un = luz._un; n = pes.normales(P, b.F, b.sold); tg, bt = luz.tangentes(P, b.U, b.F, b.sold); q, N, TG, BT = (li.mapa(b.U, b.F, a.astype("f4"))[0].astype(float) for a in (P, n, tg, bt)); N = un(N); TG = un(TG - N * (TG * N).sum(-1, keepdims=True)); BT = un(BT - N * (BT * N).sum(-1, keepdims=True) - TG * (BT * TG).sum(-1, keepdims=True)); H = H.astype(float)
    # las dos superficies se comparan desenrolladas alrededor de la cabeza
    e, z0, y0, y1 = 9000, .045, 1.55, 1.76; w, h = int(.30 * e), int((y1 - y0) * e); cil = lambda p: (np.arctan2(p[..., 0], p[..., 2] - z0) * .095, p[..., 1], np.hypot(p[..., 0], p[..., 2] - z0)); a, y_, r = cil(H); I, B, _ = rapido.triangulos(np.c_[a * e + w / 2, (y1 - y_) * e], 1 - r, T, h, w); nh = pes.normales(H, T); k = I >= 0; M = np.zeros((h, w, 4), "f4"); t = T[I[k]]; c = B[k][..., None]; M[k] = np.concatenate([un((nh[t] * c).sum(1)), (r[t][..., None] * c).sum(1)], -1); ok = k.astype("f4"); M = np.dstack([borroso(np.ascontiguousarray(M[..., i]), liso) for i in range(4)]) / np.maximum(borroso(ok, liso), 1e-4)[..., None]
    a, y_, r = cil(q); ix, iy = a * e + w / 2, (y1 - y_) * e; S = rapido.muestras(M.astype("f4"), ix, iy); o = rapido.muestras(np.dstack([ok, borroso(ok, 16), ok]).astype("f4"), ix, iy); m = un(S[..., :3].astype(float)); dr = (S[..., 3] - r) * 1e3; nz = (m * N).sum(-1); W = np.exp(-(dr / 1.3) ** 2) * esc(.9, 1., o[..., 0]) * esc(.90, .995, o[..., 1]) * esc(.35, .75, nz) * li.hit      # el borde de la cara del motor viene serruchado: lejos de ahi
    # no en la frente (arrugas que inventa por el pelo), ni pegado al ojo, ni en la linea de la boca, ni en las orejas
    x, y, z, ax = li.x, li.y, li.z, li.ax; ojo = np.clip(np.exp(-(((ax - .0312) / .0165) ** 2 + ((y - 1.6985) / .0085) ** 2) ** 2), 0, 1) * (z > .10); dentro = (ax < .021) & (abs(y - 1.6325) < .0042) & (z > .12); W = W * (1 - esc(1.711, 1.718, y)) * esc(1.588 + .018 * esc(.012, .034, ax), 1.602 + .022 * esc(.012, .034, ax), y) * (1 - esc(.050, .062, ax)) * (1 - .75 * ojo) * (1 - li.g(dentro, 4)) * (1 - .6 * np.clip(li.g(li.labio, 6), 0, 1)) * (1 - np.clip(li.oreja * 2, 0, 1))
    return dict(nx=np.nan_to_num(np.clip((m * TG).sum(-1), -.7, .7)).astype("f4"), ny=np.nan_to_num(np.clip((m * BT).sum(-1), -.7, .7)).astype("f4"), W=np.nan_to_num(np.clip(li.g(W, 6), 0, 1)).astype("f4"))
