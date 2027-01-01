"""Pinta la piel desde las fotos.

De cada foto se usa cuanto se aparta cada punto del tono de la piel, sin la luz (ver luz.py): asi no quedan
sombras de la habitacion pegadas. Las zonas (ojos, cejas, boca...) se ubican por la coordenada de textura, que en
PES es la misma para todas las caras; por eso sirven para cualquiera."""
import numpy as np
from . import detector, forma, luz, pes, rapido
from .imagen import borroso, borroso_mascara as bm_, brillo, escalon as esc

T0 = 2048
TONO_REF, COLOR_REF = .585, np.array([1.285, .918, .727], "f4")      # brillo y color de una piel clara ya probada en el juego
FOTO_REF, CLARA_REF = np.array([1.230, .950, .760], "f4"), .93      # como salia esa misma piel en sus fotos


class Lienzo:
    """Mapas en espacio de textura para un tamaño dado."""
    _hechos = {}

    def __new__(cls, T):
        if T not in cls._hechos: o = object.__new__(cls); o._armar(T); cls._hechos[T] = o
        return cls._hechos[T]

    def _armar(s, T):
        s.T = T; b = forma.B; q, s.hit = s.mapa(b["UV"], b["F"], b["lugar"]); s.x, s.y, s.z = q[..., 0], q[..., 1], q[..., 2]; s.ax = abs(s.x); x, y, z, ax = s.x, s.y, s.z, s.ax
        nn = pes.normales(b["lugar"].astype(float), b["F"], b["sold"]); s.ny = s.mapa(b["UV"], b["F"], np.c_[nn[:, 1:2], nn[:, 1:2]].astype("f4"))[0][..., 0]
        s.mentoniana = np.maximum(esc(-.58, -.30, s.ny) * esc(1.02, 1.13, np.hypot(ax / .062, (z - .02) / .098)), esc(1.624, 1.638, y))      # 0 debajo de la mandibula y en el cuello (el cuello esta mas adentro)
        s.ojo = (ax > .012) & (ax < .046) & (y > 1.687) & (y < 1.711) & (z > .12); s.ceja = (ax > .006) & (ax < .064) & (y > 1.7010) & (y < 1.730) & (z > .09); s.labio = (ax < .031) & (y > 1.616) & (y < 1.6455) & (z > .13)
        s.labio_fino = s._labios(forma.puntos_en_malla(0.))      # solo los labios, por sus puntos
        s.bajo_nariz = (ax < .024) & (y > 1.644) & (y < 1.670) & (z > .140); s.agujero = (ax < .0165) & (ax > .0022) & (y > 1.645) & (y < 1.6685) & (z > .143) & s.hit; s.oreja = (esc(.066, .071, ax) * (z < .075) * s.hit * (y > 1.64) * (y < 1.725)).astype("f4")

    def _labios(s, lm):
        """Zona de los labios en la textura, a partir del borde que marca el detector."""
        t, b, _ = lm; uv = (forma.UV[forma.F[t]] * b[..., None]).sum(1); q = uv[[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]] * s.T; c = q.mean(0); n = len(q)
        return rapido.triangulos(np.vstack([c[None], q]), np.zeros(n + 1), np.array([[0, i + 1, (i + 1) % n + 1] for i in range(n)]), s.T, s.T)[0] >= 0

    def mapa(s, U, F, at):
        I, Bz, _ = rapido.triangulos(np.asarray(U, float) * s.T - .5, np.zeros(len(U)), F, s.T, s.T); h = I >= 0; o = np.zeros((s.T, s.T, at.shape[1]), "f4"); o[h] = (at[F[I[h]]] * Bz[h][..., None]).sum(1); return o, h

    def g(s, a, r): return borroso(np.asarray(a, "f4"), max(r * s.T / T0, .6))

    def gm(s, a, m, r): return bm_(np.asarray(a, "f4"), m, max(r * s.T / T0, .6))


# ---------- elegir fotos ----------
def _calidad(f):
    P = f["P"]; ipd = np.linalg.norm(P[468, :2] - P[473, :2]) + 1e-6; boca = np.linalg.norm(P[13, :2] - P[14, :2]) / ipd; ojo = (np.linalg.norm(P[159, :2] - P[145, :2]) + np.linalg.norm(P[386, :2] - P[374, :2])) / 2 / ipd
    return min(f.get("nitidez", 1), 5) / 5 + min(ipd / 160, 1.) * .8 - 6 * max(boca - .03, 0) - 8 * max(.09 - ojo, 0)


def elegir(fotos):
    """Que foto usar para cada zona."""
    g = lambda f: f["cam"].angulos(); frontales = sorted([f for f in fotos if abs(g(f)[0]) < 18] or sorted(fotos, key=lambda f: abs(g(f)[0]))[:2], key=lambda f: -(_calidad(f) - abs(g(f)[0]) / 25 - abs(g(f)[1]) / 60)); r = dict(principal=frontales[0], segunda=frontales[min(1, len(frontales) - 1)])
    r["frente"] = max(frontales, key=lambda f: 1.4 * _frente_visible(f) + .5 * _calidad(f)) if frontales else r["principal"]
    for lado, s in (("lado_a", 1), ("lado_b", -1)):      # a: se ve x<0
        c = [f for f in fotos if 20 < s * g(f)[0] < 58]; r[lado] = max(c, key=lambda f: _calidad(f) - abs(s * g(f)[0] - 38) / 60) if c else None
    return r


def _frente_visible(f):
    """Que parte de la frente no esta tapada por pelo."""
    if f.get("cara") is not None: P = f["P"]; a = (P[151, :2] - P[9, :2]); q = np.vstack([P[l, :2] + a * k for l in (108, 151, 337, 69, 299) for k in (0, .6, 1.2)]); return float((rapido.muestras(f["cara"], q[:, 0], q[:, 1]) > .6).mean())
    P, im = f["P"], f["im"]; a, b = P[[108, 337], :2], P[[69, 299], :2]; arriba = (P[151, :2] - P[9, :2]); u = np.linspace(0, 1, 24); pts = np.vstack([a[0] * (1 - t) + a[1] * t + arriba * k for t in u for k in (0, .5, 1.)]); ref = np.vstack([P[[50, 280, 205, 425], :2]])
    im = im.astype("f4") / (255 if im.dtype == np.uint8 else 1); L = brillo(rapido.muestras(im, pts[:, 0], pts[:, 1])); return float((L > .62 * np.median(brillo(rapido.muestras(im, ref[:, 0], ref[:, 1])))).mean())


def _claridad(fotos):
    """Que tan clara es la piel respecto de una piel clara de referencia (1 = igual). Los celulares exponen para la cara,
    asi que el brillo solo no alcanza: se mira tambien cuanto mas oscura es que lo mas claro de la escena."""
    o = []
    for f in fotos:
        im = f["im"].astype("f4") / (255 if f["im"].dtype == np.uint8 else 1); q = f["P"][[50, 280, 205, 425, 187, 411], :2]; L = np.median(brillo(rapido.muestras(im, *q.T))); claro = np.percentile(brillo(im[::7, ::7].reshape(-1, 3)), 96); o.append(.5 * L / .60 + .5 * (L / max(claro, .25)) / .78)
    return float(np.clip(np.median(o), .45, 1.15))


# ---------- capas (lo pesado) ----------
def proyectar(li, cab, f):
    """Trae la foto al espacio de textura. Devuelve color, zona visible y cuan de frente se ve cada punto."""
    b = cab.base; P, U, F = cab.P, b.U, b.F; im = f["im"].astype("f4") / 255 if f["im"].dtype == np.uint8 else f["im"]; h, w = im.shape[:2]; cam = f["cam"]
    nn = pes.normales(P, F, b.sold); q, hit = li.mapa(U, F, np.c_[P, nn].astype("f4")); pos, nor = q[..., :3], q[..., 3:]; nor = nor / (np.linalg.norm(nor, axis=2, keepdims=True) + 1e-9)
    xy, z = cam.proyectar(P); _, _, Zb = rapido.triangulos(xy, z, F, h, w); g, zz = cam.proyectar(pos); X, Y = g[..., 0], g[..., 1]; vd = cam.ojo() - pos; vd = vd / np.linalg.norm(vd, axis=2, keepdims=True); nv = (vd * nor).sum(2)
    # alineado fino: lo que le falta a cada punto detectado para caer en su lugar
    t, ba, cov = forma.puntos_en_malla(cam.angulos()[0]); uv = (forma.UV[forma.F[t]] * ba[..., None]).sum(1); T = li.T; iu = np.clip((uv * T - .5).round().astype(int), 0, T - 1); ok = hit[iu[:, 1], iu[:, 0]] & forma.firmes(cov)
    d = forma.corrimiento(cam, f["P"], pos[iu[:, 1], iu[:, 0]], ok, h, w)(X, Y); S = rapido.muestras(im, X + d[..., 0], Y + d[..., 1])
    vis = hit & li.hit & (zz < Zb[np.clip(Y.round().astype(int), 0, h - 1), np.clip(X.round().astype(int), 0, w - 1)] + .0035) & (X > 2) & (Y > 2) & (X < w - 3) & (Y < h - 3)
    if f.get("cara") is not None: vis &= rapido.muestras(f["cara"], X + d[..., 0], Y + d[..., 1]) > .55      # sin pelo, manos ni anteojos negros
    return S, vis, nv.astype("f4"), nor[..., 1]


def _barba(li, S, v, n, lados):
    """Donde hay barba y cuanto se aparta de la piel limpia. Devuelve (color relativo, cantidad, zona, cantidad segura)."""
    x, y, z, ax = li.x, li.y, li.z, li.ax; pom = v & (n > .35) & (ax > .020) & (ax < .050) & (y > 1.664) & (y < 1.690) & (z > .09) & lados
    if pom.sum() < 60: return None
    c0 = np.median(S[pom], 0)
    # luz de esa parte de la cara, medida solo donde hay piel limpia
    limpia = v & (n > .3) & lados & ~li.ojo & ~li.ceja & ~li.labio & ~li.bajo_nariz & (y > 1.585) & (y < 1.722) & (brillo(S) > .86 * brillo(c0)) & (brillo(S) < 1.4 * brillo(c0)); luz = li.gm(S, limpia.astype("f4"), 150); fe = np.clip(li.g(limpia, 150) * 6, 0, 1)[..., None]; r = S / np.maximum(luz * fe + c0 * (1 - fe), .03); L = brillo(r)
    zona = v & lados & (z > .0) & (y > 1.578) & ~li.labio_fino & ~li.bajo_nariz & ((y < 1.660) | ((ax > .054) & (y < 1.690))) & ~((ax < .032) & (y > 1.6500)); arriba = 1 - esc(1.672, 1.688, y) * (ax > .05); firme = np.clip((.74 - L) / .22, 0, 1) * zona
    D = np.clip((.92 - L) / .22, 0, 1) * zona * arriba; return r, D.astype("f4"), zona, firme


def capas(base, cab, fotos, T=T0, aviso=lambda t, x: None, barba="auto", limpia=True, motor=None, mover=(0., 0.)):
    """Todo lo que no depende de los sliders de piel. limpia: separar piel y luz con todas las fotos (mas lento). motor: relieve del motor de detalle."""
    li = Lienzo(T); g, gm = li.g, li.gm; x, y, z, ax, hit = li.x, li.y, li.z, li.ax, li.hit; sel = elegir(fotos); pr = {}
    for i, (k, f) in enumerate(sel.items()):
        if f is None: pr[k] = None; continue
        otra = next((pr[j] for j in pr if pr[j] is not None and sel[j] is f), None); pr[k] = otra or proyectar(li, cab, f); aviso("Pintando la piel", .1 + .5 * i / len(sel))
    S6, v6, n6, ny = pr["principal"]; S1, v1, n1, _ = pr["frente"]; Sf = pr["segunda"][0]; narina = (ax < .020) & (y > 1.644) & (y < 1.6625) & (z > .150) & (ny < -.25)
    n6 = np.where(li.bajo_nariz, np.maximum(n6, .60 * esc(.0, .10, n6)), n6)

    def relativo(S, m, s=62):
        mf = (m & ~li.ojo & ~li.ceja & ~li.labio & ~narina & (brillo(S) > .35 * np.median(brillo(S[m])) if m.any() else m)).astype("f4"); baja = gm(S, mf, s); return np.clip(S / np.maximum(baja, .03), 0, 1.6), mf
    r6, m6 = relativo(S6, v6 & (n6 > .3) & (y < 1.721) & (y > 1.585)); r1, m1 = relativo(S1, v1 & (n1 > .12) & (y > 1.66) & (y < 1.752) & (ax < .067))
    # el pelo que cae sobre la frente no es piel
    bs = [_barba(li, S6, v6, n6, np.ones_like(hit))] + [_barba(li, pr[k][0], pr[k][1], pr[k][2], s * x > 0) if pr[k] is not None else None for k, s in (("lado_a", -1), ("lado_b", 1))]; cant = [float(b[3][b[2] & (y < 1.640) & (z > .06)].mean()) for b in bs if b is not None and b[2].any()]; cant = float(np.median(cant)) if cant else 0.; con_barba = cant > .22 if barba == "auto" else barba == "si"

    def poner_barba(r, i):
        if not con_barba or bs[i] is None: return r
        k = (np.clip(g(bs[i][1], 7) * 2.2, 0, 1) * np.clip(g(bs[i][3], 22) * 4 + .15, 0, 1))[..., None]; return r * (1 - k) + np.clip(bs[i][0], .10, 1.05) * k
    pelo1 = g(((brillo(r1) < .78) & ((y > 1.727) | (ax > .052))).astype("f4"), 8); w1 = v1 * esc(.14, .36, n1) * esc(1.7035, 1.7085, y) * (1 - esc(1.732, 1.744, y)) * (1 - esc(.054, .066, ax + .35 * np.clip(y - 1.722, 0, 1))) * (z > .05) * (1 - np.clip(pelo1 * 3, 0, 1))
    bajo = (1.576, 1.588) if con_barba else (1.589, 1.602); filo = li.g(li.mentoniana, 5) if con_barba else 1.; w6 = v6 * esc(.28, .58, n6) * (1 - esc(1.713, 1.720, y)) * filo * esc(*bajo, y) * (1 - w1) * (z > .05)
    rasgo = (li.ceja | ((ax > .012) & (ax < .0385) & (y > 1.690) & (y < 1.710) & (z > .12)) | li.labio | ((ax < .021) & (y > 1.645) & (z > .150) & (y < 1.70))).astype("f4"); cerca = np.clip(g(rasgo, 10) * 2, 0, 1)[..., None]
    fino = lambda r, m: (r / np.clip(gm(r, m, 24), .75, 1.3)) * (1 - cerca) + r * cerca; r6, r1 = poner_barba(fino(r6, m6), 0), fino(r1, m1); partes = [(r6, w6, v6), (r1, w1, v1)]
    for k, s in (("lado_a", -1), ("lado_b", 1)):
        if pr[k] is None: continue
        S, v, n, _ = pr[k]; r, m = relativo(S, v & (n > .35) & (s * x > 0) & (y < 1.712) & (y > (1.578 if con_barba else 1.592)) & (ax < .071)); L = brillo(r); ib = 1 if k == "lado_a" else 2; pb = np.clip(g(bs[ib][1], 9) * 2.2, 0, 1) if con_barba and bs[ib] is not None else np.zeros_like(L); v = v & ((g((((L < .83) | (L > 1.35)) & v & (pb < .15)).astype("f4"), 9) < .02) | (pb > .3)); r = poner_barba(np.clip(fino(r, m * v), .91, 1.035), ib)
        partes.append((r, v * esc(.40, .70, n) * esc(0, .012, s * x) * (1 - esc(1.700, 1.710, y)) * filo * esc(bajo[0] + .004, bajo[1] + .006, y) * esc(.030 if con_barba else .045, .052 if con_barba else .066, z) * (1 - esc(.0655, .0705, ax)) * (1 - np.clip(w1 + w6, 0, 1)), v))

    def suave(w, v): e = (g(v, 7) > .985).astype("f4"); return np.clip(g(w * e, 9), 0, 1) * np.clip(g(e, 5), 0, 1)
    W = [suave(w.astype("f4"), v) for _, w, v in partes]; tot = np.sum(W, 0); W = [w * np.where(tot > 1, 1 / np.maximum(tot, 1e-6), 1) for w in W]; tot = np.clip(tot, 0, 1); aviso("Pintando la piel", .7)
    rel = np.sum([r * w[..., None] for (r, _, _), w in zip(partes, W)], 0) / np.maximum(tot, 1e-3)[..., None]
    med = (S6 * m6[..., None]).sum((0, 1)) / max(m6.sum(), 1); clara = _claridad([f for f in {id(sel[k]): sel[k] for k in ("principal", "segunda", "frente")}.values()])
    # volumen: apenas la forma en que la luz natural cae en la cara, simetrica
    vol_s = gm(S6, m6, 48) / np.maximum(gm(S6, m6, 230), .05); sim = .5 * (vol_s + vol_s[:, ::-1]); conf = np.clip(g(m6, 40) * 1.6, 0, 1)[..., None]; L = brillo(sim)[..., None]; cro = sim / np.maximum(L, .05); entre = np.clip(g((ax < .012) & (y > 1.704) & (y < 1.735) & (z > .12) & hit, 14) * 1.3, 0, 1)[..., None]
    vol = 1 + conf * (1 - .75 * entre) * ((np.clip(L, .6, 1.3) ** .45) * (1 + .55 * (np.clip(cro, .85, 1.2) - 1)) - 1)

    def oscuro(S): L = brillo(S); m = (ax < .03) & (y > 1.640) & (y < 1.675) & (z > .13) & hit; return np.clip((.60 - L / max(np.median(L[m]), .02)) / .22, 0, 1)
    ag = np.clip(g(np.maximum(oscuro(S6), oscuro(Sf)) * li.agujero, 4) * 1.35, 0, 1) * hit
    ceja_a = np.clip((.74 - brillo(rel)) / .28, 0, 1) * li.ceja * (y > 1.7065 + .05 * np.clip(.016 - ax, 0, 1)) * np.clip(tot, 0, 1); aviso("Pintando la piel", .85)
    ba = np.zeros_like(tot)
    color_barba = np.ones(3, "f4")
    if con_barba:
        # sigue por debajo de la mandibula, donde ninguna foto llega bien
        num, den = np.zeros_like(tot), np.zeros_like(tot)
        for b in bs:
            if b is not None: num += b[3]; den += b[2]
        z_ = hit & (y > 1.565) & (y < 1.692) & (z > .0) & ~li.labio_fino; ba = np.clip(g(num, 15) / (g(den, 15) + .05), 0, 1) * esc(1.574, 1.592, y + .10 * np.clip(z - .11, 0, .05)) * (1 - esc(1.672, 1.690, y)) * esc(.018, .050, z) * li.g(li.mentoniana, 5) * z_; q = [b[0][b[3] > .7] for b in bs if b is not None and (b[3] > .7).any()]; color_barba = np.clip(np.median(np.vstack(q), 0), .08, .9) if q else color_barba      # hasta el filo de la mandibula, no el cuello
    c = dict(T=T, barba=ba.astype("f4"), color_barba=np.asarray(color_barba, "f4"), cant_barba=cant, rel=rel.astype("f4"), W=tot.astype("f4"), clara=clara, med=med, vol=vol.astype("f4"), agujeros=ag.astype("f4"), ceja_a=ceja_a.astype("f4"), elegidas={k: f and f.get("archivo") for k, f in sel.items()})
    if motor is not None: c["motor"] = motor
    if limpia: _limpiar(c, li, cab, sel, pr, fotos, motor, mover, aviso)
    return c


def _limpiar(c, li, cab, sel, pr, fotos, motor, mover, aviso):
    """Cambia la piel por la que coincide entre todas las fotos."""
    barba = c["barba"].max() > .05
    nombre = {id(f): k for k, f in sel.items() if f is not None}; vistas = {nombre[id(sel[k])]: pr[k][:3] for k in sel if sel[k] is not None}; n = lambda k: nombre.get(id(sel[k])) if sel[k] is not None else None
    for i, f in enumerate([f for f in fotos if id(f) not in nombre and "im" in f and abs(f["cam"].angulos()[0]) < 50][:max(0, 7 - len(vistas))]): vistas[f"otra{i}"] = proyectar(li, cab, f)[:3]
    t = max(li.T // 2, 512); motor = motor and {k: _a(v[..., None], t)[..., 0] for k, v in motor.items()}; r = luz.piel(li, cab, vistas, n("principal"), n("frente"), [k for k in (n("lado_a"), n("lado_b")) if k], mover, motor, Lienzo(t), _a, barba, lambda x: aviso("Sacándole la luz a las fotos", .85 + .13 * x))
    if r is None: return
    d = _bordes(li, cab); pl, alto = luz._pliegue(li, d, r["rel"], r["W"]); c.update(rel=r["rel"], W=r["W"], vol=np.ones_like(c["vol"]), ceja_a=r["ceja"], pliegue=(pl, alto), limpia=True, usadas=len(r["usadas"]))


def _bordes(li, cab):
    """Distancia al borde del parpado, en mm, para cada punto de la textura."""
    b = cab.base; d = pes.distancia(b.P, b.parpado) * 1e3; return li.mapa(b.U, b.F, np.c_[d, d].astype("f4"))[0][..., 0]


PELO_REF, PELO_FOTO = .110, .098      # brillo de la textura de pelo que quedaba bien en el juego para un pelo que en la foto media .098


def factor_pelo(base, foto, k=0.):
    """Por cuanto multiplicar el pelo del jugador base para que tenga el color de la persona. foto: color medido, o None."""
    m = base.pelo_medio()
    if foto is None: return np.full(3, 1 + k, "f4")
    lum = PELO_REF * (max(float(brillo(foto)), .02) / PELO_FOTO) ** .7; c = .5 * foto / max(float(brillo(foto)), .02) + .5 * m / brillo(m); return np.clip(c * lum / m, .25, 3.5).astype("f4") * (1 + k)


# ---------- composicion (lo rapido, depende de los sliders de piel) ----------
class Fondo:
    """Lo que aporta el jugador base: cuero cabelludo rapado, orejas, cuello."""
    def __init__(s, base, T):
        p = base.paquete; t = pes.ftex_a_imagen(p.textura("face_bsm_alp")); s.rgb, s.alfa = _a(t[..., :3], T), _a(t[..., 3], T); li = Lienzo(T); s.base = base; s.li = li; y, z, ax = li.y, li.z, li.ax; lb = s.rgb.mean(2)
        limpio = li.hit & (y < 1.725) & ~((ax < .034) & (y < 1.652) & (y > 1.612) & (z > .13)) & (s.alfa < .3); med = np.median(lb[limpio]) if limpio.any() else .4; limpio = (limpio & (lb > .8 * med)).astype("f4"); lim = np.clip((li.g(limpio, 14) - .90) / .09, 0, 1)[..., None]
        s.grano = 1 + lim * (np.clip(s.rgb / np.maximum(li.gm(s.rgb, limpio, 24), .05), .965, 1.035) - 1); s.ruido = np.clip(1 + (s.rgb - li.g(s.rgb, 6)).mean(2, keepdims=True), .94, 1.06); s.lim = lim; s.med = (s.rgb * limpio[..., None]).sum((0, 1)) / max(limpio.sum(), 1)
        _, s.hs = li.mapa(base.hU, base.hF, base.hP.astype("f4")); d = pes.distancia(base.P, base.parpado); s.parp, _ = li.mapa(base.U, base.F, np.c_[d, base.P - np.where(base.P[:, :1] > 0, base.ojos[:1], base.ojos[1:])].astype("f4"))


def _a(im, T):
    n = im.shape[0]
    if n == T: return im
    if n > T: k = n // T; return im.reshape(T, k, T, k, *im.shape[2:]).mean((1, 3)).astype("f4")
    X, Y = np.meshgrid((np.arange(T) + .5) * n / T - .5, (np.arange(T) + .5) * n / T - .5); return rapido.muestras(im, X, Y)


def componer(c, fondo, v=None):
    """Devuelve (color, transparencia). v: sliders de piel."""
    v = v or {}; T = c["T"]; li = Lienzo(T); g, gm = li.g, li.gm; x, y, z, ax, hit = li.x, li.y, li.z, li.ax, li.hit; k = lambda n: v.get(n, 0) / 100; base = fondo.base
    # la luz de la foto tiñe la piel: se le cree solo en parte
    lum = (c["clara"] / CLARA_REF) ** .55; q = c["med"] / brillo(c["med"]) / FOTO_REF; color = COLOR_REF * np.clip(q, .75, 1.3) ** .35; color = color * (1 + k("calidez") * np.array([.5, 0, -.8], "f4")); color = color / brillo(color) * brillo(COLOR_REF)
    tono = np.clip(TONO_REF * lum * (1 + 1.6 * k("tono")), .05, .85) * color; piel_ = tono * c["vol"]; rel = c["rel"].copy(); W = c["W"][..., None]
    lp = c.get("limpia")
    # contorno de ojos: la foto lo exagera por la luz de arriba
    ez = g(li.ojo & ~(li.ceja & (y > 1.7085)), 7)[..., None]; pest = np.clip((.42 - brillo(rel)) / .15, 0, 1)[..., None]; os_ = np.where(rel < 1, 1 - (1 - rel) * np.clip((.78 if lp else .52) + .9 * k("ojeras"), 0, 1.4), rel); rel = rel * (1 - ez * (1 - pest)) + os_ * ez * (1 - pest)
    rel = np.where(rel > 1.04, 1.04 + (rel - 1.04) * .12, rel); rel = np.clip(1 + (rel - 1) * (1 + .9 * k("marcado")), .02, 1.3)      # sin brillos de la foto
    cj = np.clip((.80 - brillo(rel)) / .35, 0, 1) * li.ceja * (y > 1.705); rel = rel * (1 - np.clip((.05 if lp else .27) + .5 * k("cejas"), -.5, .8) * g(cj, 1.5))[..., None]
    entre = (1 - esc(.0065, .0105, ax)) * esc(1.7035, 1.7085, y) * (z > .12) * hit; rel = 1 + (rel - 1) * (1 - .88 * g(entre, 3))[..., None]      # sin arrugas de ceño
    punta = li.ceja * (y > 1.7045) * esc(.031, .041, ax) * (1 - esc(.056, .062, ax)); rel = rel * (1 - (0 if lp else .19) * g(punta * np.clip((.93 - brillo(rel)) / .10, 0, 1), 2))[..., None]
    b2 = piel_ * (fondo.grano * fondo.lim + (1 + (fondo.ruido - 1) * .6) * (1 - fondo.lim)); o = li.oreja[..., None]; eb = np.clip(fondo.rgb / np.maximum(fondo.med, .03), .25, 1.35) * tono; b2 = b2 * (1 - o) + (.6 * eb + .4 * piel_ * (brillo(eb) / np.maximum(brillo(piel_), .05))[..., None]) * o
    qb = c["barba"][..., None]; pelitos = np.clip(1 + (fondo.ruido - 1) * 3.5, .7, 1.3); b2 = b2 * (1 - qb) + piel_ * (c["color_barba"] * .5 + .5 * brillo(c["color_barba"])) * pelitos * qb
    out = b2 * (1 - W) + piel_ * rel * W; a = c["agujeros"]
    if c.get("limpia"): a = a * np.clip(g(li.agujero & (brillo(fondo.rgb) < .66 * brillo(fondo.med)), 5) * 2.2, 0, 1)      # solo donde de verdad hay agujero: en el juego caen siempre en el mismo lugar de la textura
    a = a[..., None]; out = out * (1 - a) + np.array([.79, .43, .35], "f4") * brillo(tono) * a
    # labios: el dibujo sale de la foto; el rosa se empareja, porque en muchas fotos salen lavados
    lab = np.clip(g(li.labio_fino, 4) * 1.15, 0, 1)[..., None]; L = brillo(out)[..., None]; piel_c = tono / brillo(tono); m = (li.labio_fino & (L[..., 0] > .35 * brillo(tono)))
    if m.sum() > 200:
        propio = np.median((out / np.maximum(L, .02))[m], 0); rosa = piel_c * np.array([1.10, .83, .98], "f4"); rosa = rosa / brillo(rosa); mas_rosa = propio if propio[0] / propio[1] > rosa[0] / rosa[1] else .35 * propio + .65 * rosa
        cr = 1 + (mas_rosa - 1) * (1.15 + .7 * k("labios")); out = out * (1 - .85 * lab) + .85 * lab * np.clip(L * cr * .94, 0, 1)
    out = out * (1 - .13 * np.exp(-((x / .0135) ** 2 + ((y - 1.6125) / .0032) ** 2)) * (z > .12) * hit)[..., None]
    fp = factor_pelo(base, c.get("pelo"), 1.6 * k("pelo")); rapado = np.clip(fondo.rgb * fp, 0, 1); n_ = np.clip(1.6 * g(fondo.alfa, 3), 0, 1)[..., None]; rapado = rapado * n_ + fondo.rgb * (1 - n_)
    # pelo rapado del jugador base
    pe = np.clip(fondo.alfa, 0, 1) * (1 - ((ax < .060) & (y < 1.737) & (z > .09) & hit)); pe = np.where(hit, pe * esc(1.668, 1.690, y), pe)[..., None]; out = out * (1 - pe) + rapado * pe; bb = c["barba"][..., None]; lim = (c["color_barba"].mean() < .95) * (1 - esc(1.655, 1.675, y))[..., None]; sin_b = out * (1 - np.maximum(bb, lim)) + tono * np.maximum(bb, lim)      # el cuello toma el tono de la piel, no el de la barba
    # cuero, nuca y cuello: siguen exactamente el tono del borde de la cara
    c_ = rapido.muestras(g(sin_b, 3), base.U[:, 0] * T - .5, base.U[:, 1] * T - .5); D = ((base.hP[base.hborde][:, None] - base.P[None]) ** 2).sum(2).argmin(1); al = rapido.muestras(fondo.alfa, base.U[:, 0] * T - .5, base.U[:, 1] * T - .5)[D]; util = al < .25; util = util if util.sum() > 5 else al <= np.sort(al)[min(8, len(al) - 1)]
    D2 = ((base.hP[:, None] - base.hP[base.hborde][util][None]) ** 2).sum(2) + 1e-6; pw = 1 / D2 ** 1.5; hc = (pw @ c_[D][util]) / pw.sum(1, keepdims=True); sk, hs = li.mapa(base.hU, base.hF, hc.astype("f4")); sk = np.where(hs[..., None], sk, gm(sk, hs, 8)); al = np.clip(fondo.alfa, 0, 1)[..., None]; cu = sk * fondo.ruido * (1 - al) + rapado * al
    out = np.where(((~hit) & (g(hs, 6) > .02))[..., None], cu, np.where(hit[..., None], out, np.where((g(hit, 2) > .02)[..., None], gm(out, hit, 4), cu)))
    # cejas de un color parejo; la punta va pintada, sin transparencia (brillaba gris)
    L = brillo(out)[..., None]; bm = g(np.clip((.88 - brillo(rel)) / .22, 0, 1) * li.ceja * (y > 1.7052) * c["W"], 3)[..., None]; pc = np.array([1.30, .96, .76], "f4") * .98; pc = .5 * pc + .5 * out / np.maximum(L, .02) if lp else pc; out = out * (1 - bm) + L * pc * bm
    # linea de pestañas
    d, lx, ly = fondo.parp[..., 0] * 1000, fondo.parp[..., 1] * np.sign(x), fondo.parp[..., 2]; zona = hit & (z > .12) & (abs(lx) < .024) & (abs(ly) < .014); arr = esc(-.0012, .0012, ly - (.0002 - .10 * lx)); fin = 1 - esc(.0165, .0205, lx); den = esc(-.0165, -.0095, lx); kp = np.clip(1 + 1.2 * k("pestanas"), 0, 2.2)
    if lp:      # lo que dobla hacia adentro del ojo la foto no lo ve, o trae un pedazo de ojo; y la linea que hace el parpado al doblarse
        fi = g(np.clip(1 - esc(.5, 1.1, d), 0, 1) * zona, 1.2)[..., None]; out = out * (1 - fi) + tono * (np.array([.80, .69, .67], "f4") * (1 - arr[..., None]) + np.array([.42, .34, .34], "f4") * arr[..., None]) * fi
        f_, a_ = c.get("pliegue", (0., 3.2)); f_ = np.clip(f_ + k("pliegue"), 0, 1.5); cu_ = np.clip((lx + .0165) / .033, 0, 1); al_ = a_ * (.75 + .45 * np.sin(np.pi * np.clip(cu_ * .85 + .05, 0, 1))); pg = np.exp(-((d - al_) / .5) ** 2) * zona * (ly > .0005) * (.45 + .55 * esc(0, .35, cu_)) * (1 - .6 * esc(.9, 1., cu_)); out = out * (1 - .9 * f_ * g(pg, 1.)[..., None] * np.array([.40, .50, .52], "f4"))
    ln = np.exp(-(d / 1.55) ** 2) * zona * (arr * (.35 + .65 * den) + (1 - arr) * .42 * (.4 + .6 * esc(-.006, .008, lx))) * fin * kp; di = np.exp(-(d / 3.6) ** 2) * zona * (arr * .20 + (1 - arr) * .10) * kp; ln, di = np.clip(g(ln, 1.6), 0, 1)[..., None], g(di, 4)[..., None]
    out = out * (1 - np.clip(di * np.array([.75, 1., 1.05], "f4"), 0, 1)); out = out * (1 - ln) + np.array([.115, .072, .058], "f4") * ln
    mx = hit & (y > 1.60) & ~((ax < .034) & (y < 1.650) & (y > 1.612) & (z > .13)); out[..., 1] = np.where(mx, np.minimum(out[..., 1], out[..., 0] * .86), out[..., 1]); out[..., 2] = np.where(mx, np.minimum(out[..., 2], out[..., 0] * .78), out[..., 2])
    alfa = np.clip(np.maximum(np.where(hit, pe[..., 0], fondo.alfa), g(c["ceja_a"] * (1 - esc(.034, .043, ax)), 1.5)), 0, 1); return np.clip(out, 0, 1).astype("f4"), alfa.astype("f4")
