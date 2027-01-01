"""Separa la piel de la luz.

De cada foto se calcula de donde venia la luz (con la forma 3D de la cara) y se la resta. Lo que coincide entre todas las
fotos es piel; lo que cambia de una a otra es sombra o brillo, y se va. El detalle fino sale de la mejor foto."""
import numpy as np
from . import forma, pes, rapido
from .imagen import borroso, brillo, escalon as esc

GRIS = np.array([.299, .587, .114], "f4")


def _un(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _b3(a, r): return np.dstack([borroso(np.ascontiguousarray(a[..., i]), r) for i in range(a.shape[-1])])


def _armonicos(n):
    """Luz suave que puede venir de cualquier lado: 9 numeros alcanzan para describirla."""
    x, y, z = n[..., 0], n[..., 1], n[..., 2]; return np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], -1)


def direcciones(li, cab, motor=None):
    """Hacia donde mira cada punto de la piel. motor: relieve fino del motor de detalle, si se uso."""
    b = cab.base; n = pes.normales(cab.P, b.F, b.sold); N = _un(li.mapa(b.U, b.F, n.astype("f4"))[0].astype(float))
    if motor is None: return N
    TG, BT = [li.mapa(b.U, b.F, a.astype("f4"))[0].astype(float) for a in tangentes(cab.P, b.U, b.F, b.sold)]; TG = _un(TG - N * (TG * N).sum(-1, keepdims=True)); BT = _un(BT - N * (BT * N).sum(-1, keepdims=True) - TG * (BT * TG).sum(-1, keepdims=True))
    x, y, w = (motor[k].astype(float)[..., None] for k in ("nx", "ny", "W")); m = _un(TG * x + BT * y + N * np.sqrt(np.clip(1 - x * x - y * y, .05, 1))); return _un(N * (1 - w) + m * w)


def tangentes(P, U, F, sold):
    """Base de cada punto para el relieve: x hacia la derecha de la textura, y hacia abajo."""
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]; d1, d2 = U[F[:, 1]] - U[F[:, 0]], U[F[:, 2]] - U[F[:, 0]]; det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; det = np.where(abs(det) < 1e-12, 1e-12, det)[:, None]; out = []
    for v in ((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det, (e2 * d1[:, :1] - e1 * d2[:, :1]) / det):
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12); a = np.zeros_like(P); [np.add.at(a, sold[F[:, k]], v) for k in range(3)]; out.append(a[sold])
    return out


def _sacar_luz(li, Y, C, v, nv, cara, rasgos):
    """(color sin luz, cuanto dividir, coeficientes) de una foto. C: color visto, v: visible, nv: que tan de frente."""
    g, gm = li.g, li.gm; x, y, ax = li.x, li.y, li.ax; c = np.clip(C, 0, 1) ** 2.2; L = brillo(C); cen = v & cara & (ax > .02) & (ax < .045) & (y > 1.66) & (y < 1.69)
    if cen.sum() < 200: return None
    ref = np.median(L[cen]); ok = v & cara & (nv > .35) & ~rasgos & (L > .45 * ref) & (L < 1.6 * ref)
    if ok.sum() < 3000: return None
    A, b, w0 = Y[ok][::5], c[ok][::5], nv[ok][::5]; w = w0.copy()
    for _ in range(8):      # lo que no cierra con una luz suave (sombra de la nariz, brillos, lunares) pesa menos en cada pasada
        X = np.linalg.solve((A * w[:, None]).T @ A + np.diag([1e-3] + [.02 * w.sum()] * 8), (A * w[:, None]).T @ b); s = np.maximum(A @ X, .02); e = abs(np.log(np.maximum(b, 1e-3) / s)).mean(1); w = w0 / (1 + (e / .12) ** 2)
    piso = .25 * np.median(s, 0); a = c / np.maximum(Y @ X, piso); u = ok & (nv > .45); med = np.median(a[u], 0) if u.any() else np.median(a[ok], 0); al = np.clip(a / med, 1e-3, 4) ** (1 / 2.2)
    pareja = (u & (brillo(al) > .72) & (brillo(al) < 1.3)).astype("f4"); lo = np.nan_to_num(gm(al, pareja > .5, 170), nan=1.); k = np.clip(g(pareja, 170) * 5, 0, 1)[..., None]; lo = np.clip(lo * k + (1 - k), .5, 2.); return (al / lo).astype("f4"), lo, (X, piso, med)


def _zona_barba(li): return li.hit & (((li.y < 1.6535) & ~((li.ax > .0345) & (li.y > 1.6450))) | ((li.ax > .047) & (li.y < 1.694))) & ~li.labio_fino


def _pesos(li, al, v, nv, y0=1.598):
    """Cuanto creerle a cada punto de una foto: nada en los bordes de lo que se ve, ni donde la piel se ve de canto, ni sobre el pelo."""
    g = li.g; x, y, z, ax = li.x, li.y, li.z, li.ax; L = brillo(al); pelo = np.clip(g((v & (y > 1.718) & ((L < .80) | (L > 1.25)) & ~li.ceja), 14) * 3, 0, 1); lat = esc(.018, .040, ax)
    return (esc(.66, .985, np.clip(g(v & li.hit, 12), 0, 1)) * esc(.24, .66, np.nan_to_num(li.gm(nv[..., None], li.hit, 6))[..., 0]) * (1 - esc(1.7365, 1.7425, y)) * (1 - pelo) * esc(y0 + .010 * lat, y0 + .014 + .016 * lat, y)).astype("f4")


def cejas(li, C, v, nv, mover=(0., 0.)):
    """Las cejas solas: cuanto mas oscuro que la piel de al lado es cada pelito. Devuelve (color relativo, cantidad).
    mover: cuanto bajarlas (mm) y cuanto girarlas (mm que baja cada mm hacia afuera), segun la comparacion con las fotos."""
    g, gm = li.g, li.gm; x, y, z, ax = li.x, li.y, li.z, li.ax; L = brillo(C); cen = v & (ax > .02) & (ax < .045) & (y > 1.66) & (y < 1.69) & (z > .09); ref = np.median(L[cen]) if cen.any() else .5
    pi = v & li.hit & (L > .62 * ref) & (L < 1.5 * ref) & ~li.labio & ~li.ojo & (y < 1.7405) & (nv > .25); pi &= g(~pi, 3) < .25; lo = np.nan_to_num(gm(C, pi, 170)); k = np.clip(g(pi, 170) * 6, 0, 1)[..., None]; lo = lo * k + np.nan_to_num(gm(C, pi, 420)) * (1 - k); r = C / np.maximum(lo, .04); L = brillo(r)
    zona = li.hit & (ax > .004) & (ax < .060) & (y > 1.698) & (y < 1.738) & (z > .085) & v; b = np.nan_to_num(np.clip((.90 - L) / .40, 0, 1)) * zona * esc(1.7045, 1.7080, y)
    lisa = li.hit & v & (L > .86) & (L < 1.3) & (y > 1.712) & (y < 1.750) & (ax < .07) & (z > .08); k = np.clip(g(lisa, 14) * 5, 0, 1)[..., None]; sk = np.nan_to_num(gm(r, lisa, 14), nan=1.) * k + (1 - k); out = np.ones_like(r); q = np.clip(r / np.maximum(sk, .3), .2, 1.05).astype("f4"); dens = np.dstack([np.clip(g(b, 2.5) / .18, 0, 1)] * 3).astype("f4")
    for lado in (-1, 1):
        m = zona & (x * lado > 0); u, w = ax[m] * 1e3 - 30, y[m] * 1e3 - 1715
        if not m.any(): continue
        bb = b[m] * (ax[m] < .057) * (ax[m] > .011) * (abs(w - 1.5) < 7.5); cas = np.clip(((u + 30) // 2).astype(int), 0, 34); den = np.bincount(cas, bb, 35); ok = den > 6 * (li.T / 2048) ** 2
        if ok.sum() < 6: return None
        cen = np.bincount(cas, bb * w, 35)[ok] / den[ok]; pol = np.polyfit(np.where(ok)[0] * 2 - 29, cen, 2, w=np.sqrt(den[ok])); w2 = w + mover[0] + mover[1] * u; alto = abs(w2 - np.polyval(pol, np.clip(u, -19, 26)))      # el recorrido de la ceja: lo que queda lejos es pelo o sombra
        iy, ix = np.where(m); po = lambda u, w: np.stack([np.ones_like(u), u, w, u * u, u * w, w * w, u ** 3, u * u * w, u * w * w, w ** 3], 1).astype(float); A = po(u, w); dif = po(u, w2) - A; X_, Y_ = (i + dif @ np.linalg.lstsq(A, i.astype(float), rcond=None)[0] for i in (ix, iy))
        d_ = rapido.muestras(dens, X_, Y_)[:, :1] * ((1 - esc(5.2, 7.4, alto)) * (1 - esc(.050, .0555, ax[m])))[:, None]; out[m] = 1 - (1 - rapido.muestras(q, X_, Y_)) * d_
    L = brillo(out)[..., None]; out = L + (out - L) * .6; return out.astype("f4"), np.clip((1 - L[..., 0]) * 1.5, 0, 1).astype("f4")


def _pliegue(li, dp, rel, W):
    """Cuanto se marca la linea del parpado de arriba en las fotos (0: no tiene, 1: muy marcada). dp: mm al borde del parpado."""
    m = li.hit & (li.ax > .020) & (li.ax < .045) & (li.y > 1.700) & (li.z > .10) & (W > .5); L = brillo(rel); f = lambda a, b: np.median(L[m & (dp > a) & (dp < b)]) if (m & (dp > a) & (dp < b)).sum() > 60 else np.nan
    p = [f(a, a + .8) for a in np.arange(.8, 6.4, .4)]; p = np.array(p); i = np.arange(len(p)); ok = np.isfinite(p)
    if ok.sum() < 8: return 0., 3.2
    p = np.interp(i, i[ok], p[ok]); k = 2 + int(np.argmin(p[2:10] - .5 * (np.maximum.accumulate(p)[2:10] + np.maximum.accumulate(p[::-1])[::-1][2:10]))); hondo = .5 * (p[:k].max() + p[k + 1:].max()) - p[k]; return float(np.clip(hondo / .10, 0, 1)), float(np.clip(.8 + .4 * k + .4, 2.4, 4.4))


def piel(li, cab, vistas, principal, frente, lados, mover=(0., 0.), motor=None, chico=None, achicar=None, barba=False, aviso=lambda x: None):
    """vistas: {nombre: (color, visible, que tan de frente)} en espacio de textura, al tamaño de li. chico: lienzo de la mitad.
    barba: hay barba, asi que la luz se mide con la piel de arriba y lo oscuro de abajo se respeta.
    Devuelve dict(rel, W, ceja, usadas) o None si no alcanza."""
    l = chico; T, t = li.T, l.T; x, y, z, ax = l.x, l.y, l.z, l.ax; cara = l.hit & (y > 1.590) & (y < 1.742) & (ax < .066) & (z > .03); ojo = np.exp(-(((ax - .0312) / .019) ** 2 + ((y - 1.6985) / .0095) ** 2) ** 2) * (z > .10) > .35; rasgos = ojo | (l.ceja & (y > 1.704)) | l.labio | l.agujero; rasgos = rasgos | _zona_barba(l) if barba else rasgos; Y = _armonicos(direcciones(l, cab, motor)); R, W, K = {}, {}, {}
    for i, (n, (C, v, nv)) in enumerate(vistas.items()):
        c, v_, n_ = achicar(C, t), achicar(v.astype("f4")[..., None], t)[..., 0] > .97, achicar(nv[..., None], t)[..., 0]; r = _sacar_luz(l, Y, np.nan_to_num(c), v_, np.nan_to_num(n_), cara, rasgos); aviso(.6 * (i + 1) / len(vistas))
        if r is None: continue
        R[n], lo, K[n] = r[0], r[1], r; w = _pesos(l, r[0], v_, n_); arriba = esc(1.7135, 1.7175, y); de_lado = n in lados
        W[n] = w * (1 - arriba * de_lado) * (1 - esc(.058, .066, ax) * (1 - de_lado)) * (1 - (0 if n == principal else .75 if n == frente else 1.) * esc(1.7015, 1.7060, y) * (1 - esc(1.729, 1.734, y)) * (z > .06))
    if principal not in R: return None
    # banda ancha: el valor en que coinciden las fotos
    nom = list(R); w = np.stack([W[n] * (1. if n == principal else .7) for n in nom]).astype("f4"); Lo = np.stack([np.nan_to_num(l.gm(R[n], W[n] > .02, 6.4), nan=1.) for n in nom]); Lo = np.clip(np.where(Lo < .02, 1, Lo), .1, 2.); g1 = np.log(np.maximum(Lo @ GRIS, 1e-3)); med = (w * g1).sum(0) / np.maximum(w.sum(0), 1e-6)
    for e in (.16, .12, .09, .07): wr = w / (1 + ((g1 - med) / e) ** 2) + w * .02; wr = np.stack([borroso(a, 2. * t / 1024) for a in wr]); med = (wr * g1).sum(0) / np.maximum(wr.sum(0), 1e-6)
    falta = np.clip(1 - w.sum(0) * 3, 0, 1); cons = ((wr[..., None] * Lo).sum(0) + 1e-3 * falta[..., None]) / (wr.sum(0) + 1e-3 * falta + 1e-9)[..., None]; cub = np.clip(w.sum(0) * 1.4, 0, 1); aviso(.7)
    # a tamaño completo, con el detalle fino de la mejor foto que vea cada lugar
    x, y, z, ax = li.x, li.y, li.z, li.ax; g, gm = li.g, li.gm; C2 = achicar(cons.astype("f4"), T); cu = achicar(cub.astype("f4")[..., None], T)[..., 0]; fina = np.ones((T, T, 3), "f4"); tapado = np.zeros((T, T), "f4")
    for n in [n for n in dict.fromkeys([principal, frente, *lados, *nom]) if n in R][:5]:
        C, v, nv = vistas[n]; (X, piso, med_), lo = K[n][2], K[n][1]; S = achicar(((np.maximum(Y @ X, piso) * med_) ** (1 / 2.2) * lo).astype("f4"), T); a = C / np.maximum(S, .03); m = v & li.hit & (nv > .2); a = np.where(m[..., None], a, np.nan_to_num(gm(a.astype("f4"), m, 5), nan=1.)); hi = np.clip(a / np.maximum(np.dstack([g(a[..., i], 6.4) for i in range(3)]), .03), .45, 1.3); L = brillo(hi)[..., None]; hi = np.where(L > 1.03, hi * (1.03 + (L - 1.03) * .35) / np.maximum(L, .05), hi); q = (np.clip(achicar(W[n].astype("f4")[..., None], T)[..., 0] * 1.5, 0, 1) * (1 - tapado))[..., None]; fina = fina + (hi - 1) * q; tapado = tapado + q[..., 0]
    aviso(.85); L = lambda a: brillo(a)[..., None]; cuenca = np.clip(np.exp(-(((ax - .0290) / .0215) ** 2 + ((y - 1.6975) / .0130) ** 2) ** 2), 0, 1) * (z > .10); ojo = np.exp(-(((ax - .0312) / .0185) ** 2 + ((y - 1.6985) / .0090) ** 2) ** 2) * (z > .10); rasgo = np.clip(np.maximum(cuenca * .9, np.clip(g(li.labio | li.agujero, 7) * 2.2, 0, 1)), 0, 1)[..., None]
    con = np.clip(g(_zona_barba(li), 8), 0, 1) if barba else np.zeros((T, T), "f4"); rasgo = np.maximum(rasgo, con[..., None])
    # fuera de ojos, labios y agujeros la piel no puede irse lejos del tono: lo que se va es sombra que quedo
    l_ = L(C2); tope = (.14 - .09 * esc(.030, .045, ax) * (1 - esc(1.618, 1.632, y)))[..., None]; pl = np.where(l_ < 1, 1 - tope * np.tanh((1 - l_) / .14), 1 + .07 * np.tanh((l_ - 1) / .07)); C2 = C2 * rasgo + C2 / np.maximum(l_, .05) * pl * (1 - rasgo)
    tapa = (np.clip(g(ojo > .3, 4), 0, 1) * esc(1.6995, 1.7015, y) * (1 - esc(1.7055, 1.7075, y)))[..., None]; fina = fina * (1 - tapa) + np.clip(fina, .66, 1.02) * tapa; rel = C2 * fina      # en el parpado, sin los pelitos de las pestañas
    def piso(rel, zona, minimo, color): l_ = L(rel); k = np.clip((minimo + .1 * np.tanh((l_ - minimo) / .1) - l_) / np.maximum(1 - l_, .05), 0, 1) * (np.clip(g(zona, 4), 0, 1) * (1 - con))[..., None]; return rel * (1 - k) + k * np.array(color, "f4")
    rel = piso(rel, (z > .12) & (ax < .024) & (y > 1.645) & (y < 1.672), .80, (1, .97, .96)); bo = np.clip(g((ax < .033) & (y > 1.614) & (y < 1.650) & (z > .11), 4), 0, 1)[..., None]; bo = bo * np.maximum(1 - con, np.clip(g(li.labio_fino, 3), 0, 1))[..., None]; l_ = L(rel); k = np.clip((.56 - l_) / .44, 0, 1) * bo; rel = rel * (1 - k) + k * np.array([.93, .80, .80], "f4"); l_ = L(rel); rel = rel * (1 - bo) + rel / np.maximum(l_, .05) * np.minimum(l_, 1.04) * bo
    l_ = L(rel); k = np.clip(((.82 + .12 * (1 - esc(.070, .082, z)))[..., None] - l_) / np.maximum(1 - l_, .05), 0, 1) * (esc(.046, .054, ax) * (y < 1.700) * (1 - con))[..., None]; rel = rel * (1 - k) + k      # costado: sin la sombra de la oreja
    # de las cejas para arriba: piel pareja, y las cejas aparte, medidas contra la piel de al lado
    s = esc(0, 1, np.clip((ax - .012) / .02, 0, 1)); arriba = (esc(1.7045 + .0025 * s, 1.7080 + .0020 * s, y) * (li.hit & (z > .04)))[..., None]; ce = None
    for n in dict.fromkeys([frente, principal]):
        if n in vistas and ce is None: ce = cejas(li, *vistas[n], mover)
    if ce is None: return None
    rel = rel * (1 - arriba) + (1 + (np.clip(fina, .9, 1.04) - 1) * .35) * arriba; rel = rel * ce[0]; cu = cu * (1 - esc(.0575, .0655, ax) * esc(1.676, 1.690, y)) * (1 - esc(1.7385, 1.7430, y)); aviso(1.)
    return dict(rel=np.nan_to_num(rel, nan=1.).astype("f4"), W=np.clip(np.maximum(cu, np.clip(ce[1] * 3, 0, 1)), 0, 1).astype("f4"), ceja=ce[1], usadas=nom)
