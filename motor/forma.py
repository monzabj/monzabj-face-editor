"""Forma de la cara a partir de los puntos marcados en muchas fotos a la vez.

La cara se describe como promedio + 100 variaciones sacadas de 745 caras reales del juego. Para cada foto se
busca tambien desde donde se saco. Los puntos del detector se ubican en la malla dibujandola con la misma camara
y pasandole el mismo detector: asi sus manias se cancelan."""
import os
import numpy as np
from . import ajustes, detector, rapido
from .camara import Camara, O, giro, giro_y, ubicar
from .dibujo import Escena, R_OJO
from .imagen import leer
from .pes import normales

_b = np.load(os.path.join(ajustes.DATOS, "base.npz")); B = {k: _b[k] for k in _b.files}
MU, BB, F, UV, SOLD = B["mu"].astype(float), B["BB"].astype(float), B["F"], B["UV"].astype(float), B["sold"]
K = len(BB)
# el centro del ojo se deduce del aro de parpados: medido en 97 caras del juego, con medio milimetro de error
ANILLO = [np.where((np.linalg.norm(MU - [x, 1.7005, .1420], axis=1) < .0175) & (MU[:, 2] > .144))[0] for x in (.0318, -.0318)]
DESP_OJO = np.array([[-.0018, .0008, -.0100], [.0018, .0008, -.0100]])


def ojos_de(p): return np.stack([p[i].mean(0) for i in ANILLO]) + DESP_OJO


OJOS = ojos_de(MU)
LM3 = (MU[F[np.clip(B["lm_tri"], 0, len(F) - 1)]] * B["lm_bar"][..., None]).sum(1); LM_OK = (B["lm_tri"] >= 0) & (B["lm_tri"] < len(F))
CONTORNO = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
FRENTE = [10, 338, 297, 332, 284, 251, 109, 67, 103, 54, 21, 151, 108, 69, 104, 68, 71, 337, 299, 333, 298, 301, 9]
CEJAS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
PESO_IRIS = 1.
IRIS = list(range(468, 478)); LM_OK[IRIS] = False
_d = np.linalg.norm(MU[:, None] - OJOS[None], axis=2).min(1); PARPADO = np.where((_d < R_OJO + .0045) & (MU[:, 2] > .1445))[0]
_neutra = None


def neutra():
    global _neutra
    if _neutra is None: _neutra = np.load(os.path.join(ajustes.DEL_JUEGO, "piel.npy")).astype("f4") / 255
    return _neutra


def camara_inicial(P, wh, f=None):
    """Desde donde se saco la foto, probando varios angulos con la cara promedio."""
    f = f or .80 * max(wh); ojos = np.linalg.norm(P[468, :2] - P[473, :2]) + 1e-6; ang = detector.angulo(P); c = P[:468, :2].mean(0) - np.array(wh) / 2; mejor = None
    w = LM_OK.astype(float) / max(ojos, .15 * np.linalg.norm(np.ptp(P[:, :2], 0))) * 25; w[CONTORNO] *= .35
    for yaw in (-65, -42, -20, 0, 20, 42, 65):
        for cab in (-.25, .15):
            z = f * .20 / max(np.ptp(P[:468, 1]) * np.cos(ang) + 1e-6, .6 * np.linalg.norm(np.ptp(P[:468, :2], 0)) / 1.4); z = np.clip(z, .15, 8)
            cam = Camara(giro([0, 0, -ang]) @ giro([cab, 0, 0]) @ giro_y(yaw), [c[0] * z / f, -c[1] * z / f, -z], f, wh)
            cam, e = ubicar(LM3, P[:, :2], w, cam, 30, 1.5)
            if mejor is None or e < mejor[1]: mejor = (cam, e)
    return mejor


def en_malla(p, cam, P, tex, ojos=None, tri=F, uv=UV, normal=None, vueltas=2):
    """Dibuja la malla con la camara de la foto, corre el detector ahi y dice sobre que triangulo cae cada punto."""
    lo, hi = P[:, :2].min(0), P[:, :2].max(0); c = (lo + hi) / 2; e = 520 / max(hi - lo); w, h = 760, 820
    if ojos is None: ojos = ojos_de(p)
    im, I, Ba, n, m = Escena(p, uv, tri, ojos, tex, N=normal).ver(cam.recorte(*c, e, w, h), w, h, luz=(-.25, .35, .9), amb=.55, dif=.45, esp=.03, fondo=.72, extra=True)
    Q, conf = detector.puntos(im, w / 2, h / 2, 820, detector.angulo(P), vueltas); x, y = Q[:, 0].round().astype(int), Q[:, 1].round().astype(int)
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h); x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1); yy, xx = np.where(m)
    for i in np.where(ok & ~m[y, x])[0]:      # apenas afuera del contorno: el pixel de cara mas cercano
        d = (xx - x[i]) ** 2 + (yy - y[i]) ** 2; j = d.argmin()
        if d[j] < 14 ** 2: x[i], y[i] = xx[j], yy[j]
        else: ok[i] = False
    t = I[y, x]; ok &= (t >= 0) & (t < len(tri)); Nz = np.zeros(m.shape, "f4"); Nz[m] = n @ cam.R[2]
    return np.where(ok, t, 0), Ba[y, x], ok, Nz[y, x], conf, np.c_[(Q[:, :2] - [w / 2, h / 2]) / e + c, Q[:, 2] / e]


_t = None


def _tabla():
    """Donde cae cada punto segun el giro, aprendido de caras reales (datos/puntos_uv.npz)."""
    global _t
    if _t is None:
        T = 1024; I, Bz, _ = rapido.triangulos(UV * T - .5, np.zeros(len(UV)), F, T, T); q = np.load(os.path.join(ajustes.DATOS, "puntos_uv.npz")); yy, xx = np.where(I >= 0); uv, mm = q["uv"].astype(float), q["cov"].astype(float)
        p = np.clip((uv * T - .5).round().astype(int), 0, T - 1); fuera = I[p[..., 1], p[..., 0]] < 0       # cayo en un hueco (ojo, boca): al pixel de piel mas cercano
        for i, l in zip(*np.where(fuera)): j = ((xx - p[i, l, 0]) ** 2 + (yy - p[i, l, 1]) ** 2).argmin(); uv[i, l] = (np.array([xx[j], yy[j]]) + .5) / T
        _t = q["yaw"].astype(float), uv, mm, I, Bz, T
    return _t


def puntos_en_malla(giro_):
    """(triangulo, baricentricas, dispersion 2x2 en mm2) de los 478 puntos para una cara vista con ese giro."""
    ya, uv, mm, I, Bz, T = _tabla(); g = np.clip(giro_, ya[0], ya[-1]); i = int(np.clip(np.searchsorted(ya, g) - 1, 0, len(ya) - 2)); t = (g - ya[i]) / (ya[i + 1] - ya[i])
    u = uv[i] * (1 - t) + uv[i + 1] * t; s = mm[i] * (1 - t) + mm[i + 1] * t; p = np.clip((u * T - .5).round().astype(int), 0, T - 1); f = I[p[:, 1], p[:, 0]]
    return np.maximum(f, 0), Bz[p[:, 1], p[:, 0]], np.where((f >= 0)[:, None, None], s, np.eye(2) * 1e4)


def _pesos_tabla(f, cov):
    """Matriz 2x2 por punto que convierte pixeles de error en 'cuantas veces lo esperable', en cada direccion."""
    P = f["P"][:, :2]; tam = np.linalg.norm(np.ptp(P, 0)); px_mm = tam / 230.; ruido = max(.0022 * tam, .7)      # el detector tiembla ~0,2 % del tamaño de la cara
    c, s = np.cos(detector.angulo(f["P"])), np.sin(detector.angulo(f["P"])); G = np.array([[c, -s], [s, c]]) @ np.diag([1, -1])      # de mm derechos (y arriba) a la foto (y abajo, inclinada)
    S = G @ (cov * px_mm ** 2) @ G.T + np.eye(2) * ruido ** 2; va, ve = np.linalg.eigh(S); W = np.einsum("nij,nj,nkj->nik", ve, 1 / np.sqrt(va), ve)
    k = np.ones(478); k[IRIS] = 0
    if not f.get("frente_libre"): k[FRENTE] *= .3
    return W * (k * f.get("peso", 1.) * .8)[:, None, None]


def _pesos(f, ok, nz):
    w = ok * np.clip((nz - .05) / .35, 0, 1); w[CONTORNO] = np.maximum(w[CONTORNO], ok[CONTORNO] * .45) * .7; w[IRIS] = 0
    if not f.get("frente_libre"): w[FRENTE] *= .15
    if f.get("lejos"): w[CEJAS] *= .35
    return w / (3.2 * max(np.linalg.norm(np.ptp(f["P"][:, :2], 0)) / 900, .36)) * f.get("peso", 1.)


def _cov_borde(P, k, ang, fino=1.1, largo=6.):
    """Dispersion (mm2, ejes derechos) de puntos del contorno: precisos hacia afuera, flojos a lo largo."""
    n = len(CONTORNO); pos = {l: i for i, l in enumerate(CONTORNO)}; o = []
    for l in k:
        i = pos[l]; d = P[CONTORNO[(i + 2) % n]] - P[CONTORNO[(i - 2) % n]]; c, s = np.cos(-ang), np.sin(-ang); t = np.array([d[0] * c - d[1] * s, -(d[0] * s + d[1] * c)]); t /= np.linalg.norm(t) + 1e-9; m = np.array([-t[1], t[0]])
        o.append(largo ** 2 * np.outer(t, t) + fino ** 2 * np.outer(m, m))
    return np.array(o)


def ajustar(fotos, vueltas=3, aviso=lambda t, x: None, inicio=None, paralelo=None, contorno=True, sigma_foco=.30, ancla=1.6, borde=1.1):
    """fotos: lista de dict(P, cam, grupo). Devuelve (malla, fotos con camara nueva). paralelo: un Pool.map opcional."""
    a = np.zeros(K) if inicio is None else inicio.copy(); fotos = [dict(f) for f in fotos]; grupos = sorted({f["grupo"] for f in fotos}); escala = np.sqrt(14 / max(14, len(fotos)))
    lf0 = {g: np.mean([np.log(.80 * max(f["cam"].wh)) for f in fotos if f["grupo"] == g]) for g in grupos}; lg = {g: np.mean([np.log(f["cam"].f) for f in fotos if f["grupo"] == g]) for g in grupos}
    for v in range(vueltas):
        for f in fotos: f["t"], f["b"], cov = puntos_en_malla(f["cam"].angulos()[0]); f["cov"] = cov.copy()
        if v and contorno:      # el borde de la cara depende de cada persona: se ubica dibujando la malla actual
            p = MU + np.tensordot(a, BB, 1)
            for f, (t, b, ok, nz, conf, _) in zip(fotos, (paralelo or map)(_una, [(p, f["cam"], f["P"]) for f in fotos])):
                k = np.array([i for i in CONTORNO if ok[i] and conf > 5 and (i not in FRENTE or f.get("frente_libre"))], int)
                if len(k): f["t"], f["b"] = f["t"].copy(), f["b"].copy(); f["t"][k], f["b"][k] = t[k], b[k]; f["cov"][k] = _cov_borde(f["P"][:, :2], k, detector.angulo(f["P"]), borde)
        for f in fotos: f["w"] = _pesos_tabla(f, f["cov"]) * escala
        a, fotos, lg = _resolver(a, fotos, lg, lf0, sigma_foco, ancla)
        for f in fotos:
            A = (MU[F[f["t"]]] * f["b"][..., None]).sum(1) + np.tensordot(a, (BB[:, F[f["t"]]] * f["b"][None, ..., None]).sum(2), 1); d = np.linalg.norm(f["cam"].proyectar(A)[0] - f["P"][:, :2], axis=1)
            f["error"] = float(np.average(d, weights=np.trace(f["w"], axis1=1, axis2=2) + 1e-12) / np.linalg.norm(np.ptp(f["P"][:, :2], 0)) * 100)
        med = np.median([f["error"] for f in fotos])
        for f in fotos: f["peso"] = float(np.clip((2.2 * med / max(f["error"], 1e-6)) ** 2, .05, 1.)) if f["error"] > 2.2 * med else 1.
        aviso(f"Ajustando la forma, vuelta {v + 1} de {vueltas} (error {med:.2f}%)", (v + 1) / vueltas)
    return a, fotos


def _una(x): return en_malla(x[0], x[1], x[2], neutra())


def _resolver(a, fotos, lg, lf0, sigma_foco=.30, ancla=1.6):
    gs = list(lg); n = len(fotos); N = K + 7 * n + len(gs); lam = 1e-3
    tri = [F[f["t"]] for f in fotos]; A0 = [(MU[t] * f["b"][..., None]).sum(1) for t, f in zip(tri, fotos)]; AB = [(BB[:, t] * f["b"][None, ..., None]).sum(2) for t, f in zip(tri, fotos)]
    O0, OB = ojos_de(MU), np.stack([BB[:, i].mean(1) for i in ANILLO], 1); ex_w = []; obs = []      # el iris: punto del globo que mira a la camara
    for j, f in enumerate(fotos):
        cam = f["cam"]; ang = abs(cam.angulos()[0]); oj = O0 + np.tensordot(a, OB, 1); d = cam.ojo() - oj; d /= np.linalg.norm(d, axis=1, keepdims=True); w = np.eye(2) * np.median(f["w"][:, 0, 0]) * PESO_IRIS * float(np.clip((14 - ang) / 8, 0, 1))      # solo de frente: de costado no se sabe para donde mira
        A0[j] = np.vstack([A0[j], (O0 + R_OJO * d)[::-1]]); AB[j] = np.concatenate([AB[j], OB[:, ::-1]], 1); ex_w.append(np.concatenate([f["w"], [w, w]])); obs.append(np.vstack([f["P2"] if "P2" in f else f["P"][:, :2], f["P"][[468, 473], :2]]))
    BL = (BB[:, PARPADO] - BB[:, PARPADO].mean(1, keepdims=True)) / .0012; BL = BL.reshape(K, -1) * .5

    def armar(a, cams, g, jac):
        c = 0.; H, G = (np.zeros((N, N)), np.zeros(N)) if jac else (None, None)
        for j, f in enumerate(fotos):
            cam = cams[j]; A = A0[j] + np.tensordot(a, AB[j], 1); u, z = cam.proyectar(A); d = np.einsum("nij,nj->ni", ex_w[j], u - obs[j]); no = np.linalg.norm(d, axis=1); wh = ex_w[j] * np.where(no > 1.5, np.sqrt(1.5 / np.maximum(no, 1e-9)), 1)[:, None, None]

            def res(cm): return np.einsum("nij,nj->ni", wh, cm.proyectar(A)[0] - obs[j]).ravel()
            r = res(cam); c += r @ r
            if jac:
                J = np.zeros((len(r), K + 7)); dA = AB[j] @ cam.R.T; v = (A - O) @ cam.R.T + cam.T
                Jx = cam.f * (dA[..., 0] / z + v[:, 0] * dA[..., 2] / z ** 2); Jy = -cam.f * (dA[..., 1] / z + v[:, 1] * dA[..., 2] / z ** 2)
                J[0::2, :K] = (Jx * wh[:, 0, 0] + Jy * wh[:, 0, 1]).T; J[1::2, :K] = (Jx * wh[:, 1, 0] + Jy * wh[:, 1, 1]).T
                for i in range(6): J[:, K + i] = (res(cam.movida(np.eye(6)[i] * 1e-5)) - r) / 1e-5
                J[:, K + 6] = (res(cam.movida(np.zeros(6), 1e-4)) - r) / 1e-4
                ix = np.r_[np.arange(K), K + 7 * j + np.arange(7)]; H[np.ix_(ix, ix)] += J.T @ J; G[ix] += J.T @ r
            e = (np.log(cam.f) - g[f["grupo"]]) / (.004 if f.get("video") else .05); c += e * e      # misma camara, mismo foco
            if jac:
                k1, k2 = K + 7 * j + 6, K + 7 * n + gs.index(f["grupo"]); s = 1 / (.004 if f.get("video") else .05)
                H[k1, k1] += s * s; H[k2, k2] += s * s; H[k1, k2] -= s * s; H[k2, k1] -= s * s; G[k1] += e * s; G[k2] -= e * s
        for i, q in enumerate(gs):
            e = (g[q] - lf0[q]) / sigma_foco; c += e * e
            if jac: k = K + 7 * n + i; H[k, k] += 1 / sigma_foco ** 2; G[k] += e / sigma_foco
        r = a @ BL; c += r @ r + ancla ** 2 * a @ a
        if jac: H[:K, :K] += BL @ BL.T + ancla ** 2 * np.eye(K); G[:K] += BL @ r + ancla ** 2 * a
        return (c, H, G) if jac else c
    cams = [f["cam"] for f in fotos]; g = dict(lg)
    for _ in range(10):
        c, H, G = armar(a, cams, g, True); bien = False
        for _ in range(7):
            d = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-6), G); a2 = a + d[:K]; c2 = [cm.movida(d[K + 7 * j:K + 7 * j + 6], np.clip(d[K + 7 * j + 6], -.3, .3)) for j, cm in enumerate(cams)]; g2 = {q: g[q] + d[K + 7 * n + i] for i, q in enumerate(gs)}
            cn = armar(a2, c2, g2, False)
            if np.isfinite(cn) and cn < c: bien = True; break
            lam *= 6
        if not bien: break
        a, cams, g, lam = a2, c2, g2, max(lam / 5, 1e-7)
        if (c - cn) / c < 2e-3: break
    for f, cm in zip(fotos, cams): f["cam"] = cm
    return a, fotos, g


def malla(a): return MU + np.tensordot(a, BB, 1)


def enderezar(p):
    """De frente no se distingue una cara inclinada de una con la pera atras. Se elige la inclinacion en la que las partes que
    apoyan en el craneo quedan como en las caras reales. Devuelve (malla, A, b) con p' = A p + b y los grados."""
    k = (MU[:, 2] > .02) & (abs(MU[:, 0]) < .076) & (MU[:, 1] > 1.585) & (MU[:, 1] < 1.742); C = ojos_de(p).mean(0)
    X, Y = p[k] - C, MU[k] - C; W = 1 / (1 + (np.linalg.norm(X - Y, axis=1) / .008) ** 2); mx, my = np.average(X, 0, W), np.average(Y, 0, W); a, b = X - mx, Y - my
    t = np.arctan2((W * (a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1])).sum(), (W * (a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2])).sum()); t = np.clip(t, -.14, .14)
    A = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return (p - C) @ A.T + C, A, C - A @ C, float(np.degrees(t))


def corrimiento(cam, P, pos_lm, ok, h, w, paso=6):
    """Campo suave (en pixeles) que lleva cada rasgo de la foto a su lugar en la malla. Devuelve funcion (x, y) -> (dx, dy)."""
    obs = P[:, :2]; a = cam.proyectar(pos_lm)[0]; d = obs - a; ipd = np.linalg.norm(obs[468] - obs[473]) + 1e-6; e = max(ipd, .28 * np.linalg.norm(np.ptp(obs, 0))); ok = ok & (np.linalg.norm(d, axis=1) < .12 * e)
    gx, gy = np.meshgrid(np.arange(0, w, paso), np.arange(0, h, paso)); s = .075 * e; num, den = np.zeros(gx.shape + (2,)), np.full(gx.shape, .12)
    for j in np.where(ok)[0]: k = np.exp(-((gx - a[j, 0]) ** 2 + (gy - a[j, 1]) ** 2) / (2 * s * s)); den += k; num += k[..., None] * d[j]
    c = (num / den[..., None]).astype("f4"); return lambda x, y: rapido.muestras(c, x / paso, y / paso)


def firmes(cov):
    """Puntos con ubicacion confiable en la malla, sin el contorno."""
    ok = cov[:, 0, 0] + cov[:, 1, 1] < 9; ok[468:] = False; ok[CONTORNO] = False; return ok


def puntaje(p, fotos, paralelo=None):
    """Que tan bien explica esta cara fotos que no se usaron para armarla (menos es mejor). Solo se acomoda la camara."""
    return float(np.mean(sorted((paralelo or map)(_puntaje1, [(p, f) for f in fotos]))[:max(1, int(len(fotos) * .85))]))


def _puntaje1(x):
    p, f = x; cam, P = f["cam"], f["P"]; t, b, cov = puntos_en_malla(cam.angulos()[0]); A = (p[F[t]] * b[..., None]).sum(1); w = np.trace(_pesos_tabla(dict(f, peso=1.), cov), axis1=1, axis2=2) / 2
    cam, _ = ubicar(A, P[:, :2], w, cam, 15, 1.5); t2, b2, ok, nz, conf, _ = en_malla(p, cam, P, neutra()); k = np.array([i for i in CONTORNO if ok[i] and i not in FRENTE]); W = _pesos_tabla(dict(f, peso=1.), cov); r = np.einsum("nij,nj->ni", W, cam.proyectar(A)[0] - P[:, :2]); r = np.linalg.norm(r, axis=1)[firmes(cov)]
    if len(k): B2 = (p[F[t2[k]]] * b2[k][..., None]).sum(1); Wk = _pesos_tabla(dict(f, peso=1., P=P), np.concatenate([_cov_borde(P[:, :2], k, detector.angulo(P)), np.repeat(np.eye(2)[None], 478 - len(k), 0)]))[:len(k)]; r2 = np.linalg.norm(np.einsum("nij,nj->ni", Wk, cam.proyectar(B2)[0] - P[k, :2]), axis=1)
    else: r2 = np.zeros(1)
    if len(r) < 20: r = np.full(1, 3.)      # de perfil puro casi no quedan puntos confiables: no opina
    return float(np.minimum(r, 3).mean() + .5 * np.minimum(r2, 3).mean())
