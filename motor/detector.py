"""Encuentra la cara en una foto y marca 478 puntos. Corre los modelos .tflite de MediaPipe sin instalar nada."""
import os, struct
import numpy as np
from . import rapido
from .imagen import muestras

DATOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datos")


class _Tabla:
    """Lector minimo de flatbuffers."""
    def __init__(s, b, o):
        s.b, s.o = b, o; s.v = o - struct.unpack_from("<i", b, o)[0]; s.n = struct.unpack_from("<H", b, s.v)[0]

    def campo(s, i):
        p = 4 + 2 * i
        if p >= s.n: return 0
        x = struct.unpack_from("<H", s.b, s.v + p)[0]
        return s.o + x if x else 0

    def num(s, i, f, d=0):
        o = s.campo(i); return struct.unpack_from("<" + f, s.b, o)[0] if o else d

    def _ir(s, o): return o + struct.unpack_from("<I", s.b, o)[0]

    def tabla(s, i):
        o = s.campo(i); return _Tabla(s.b, s._ir(o)) if o else None

    def vector(s, i):
        o = s.campo(i)
        if not o: return 0, 0
        v = s._ir(o); return struct.unpack_from("<I", s.b, v)[0], v + 4

    def tablas(s, i):
        n, v = s.vector(i); return [_Tabla(s.b, s._ir(v + 4 * k)) for k in range(n)]

    def enteros(s, i):
        n, v = s.vector(i); return list(struct.unpack_from(f"<{n}i", s.b, v)) if n else []


class Red:
    SUMA, CONCATENAR, CONV, CONV_CANAL, A_FLOAT, SIGMOIDE, MAXIMO, RELU, FORMA, BORDE, PRELU = 0, 2, 3, 4, 6, 14, 17, 19, 22, 34, 54

    def __init__(s, archivo):
        b = open(os.path.join(DATOS, archivo), "rb").read(); m = _Tabla(b, struct.unpack_from("<I", b, 0)[0])
        ops = [max(c.num(0, "b"), c.num(3, "i")) for c in m.tablas(1)]; g = m.tablas(2)[0]; bufs = m.tablas(4); s.fijos = {}; s.formas = []
        for i, t in enumerate(g.tablas(0)):
            forma = t.enteros(0); s.formas.append(forma); n, v = bufs[t.num(2, "I")].vector(0)
            if n:
                tipo, tam = {0: ("<f4", 4), 1: ("<f2", 2), 2: ("<i4", 4)}[t.num(1, "b")]
                s.fijos[i] = np.frombuffer(b, tipo, offset=v, count=n // tam).reshape(forma)
        s.entrada, s.salidas = g.enteros(1)[0], g.enteros(2)
        s.capas = [(ops[o.num(0, "I")], o.enteros(1), o.enteros(2), o.tabla(4)) for o in g.tablas(3)]
        # los pesos vienen en media precision: se pasan una sola vez
        for op, ent, sal, _ in s.capas:
            if op == s.A_FLOAT and ent[0] in s.fijos: s.fijos[sal[0]] = s.fijos[ent[0]].astype("f4")
        s.capas = [c for c in s.capas if not (c[0] == s.A_FLOAT and c[1][0] in s.fijos)]

    @staticmethod
    def _borde(x, k, paso, modo, valor=0.):
        if modo == 1: return x
        p = []
        for a in (0, 1):
            n = x.shape[a]; t = max((-(-n // paso[a]) - 1) * paso[a] + k[a] - n, 0); p.append((t // 2, t - t // 2))
        return np.pad(x, [*p, (0, 0)], constant_values=valor)

    def correr(s, x):
        v = dict(s.fijos); v[s.entrada] = x.astype("f4")
        activar = lambda y, a: np.maximum(y, 0) if a == 1 else np.clip(y, 0, 6) if a == 3 else y
        for op, E, S, q in s.capas:
            a = v[E[0]]
            if op == s.SUMA: r = activar(a + v[E[1]], q.num(0, "b") if q else 0)
            elif op == s.RELU: r = np.maximum(a, 0)
            elif op == s.PRELU: r = np.where(a >= 0, a, a * v[E[1]])
            elif op == s.SIGMOIDE: r = 1 / (1 + np.exp(-np.clip(a, -50, 50)))
            elif op == s.FORMA: r = a.reshape(s.formas[S[0]])
            elif op == s.BORDE: r = np.pad(a, [tuple(p) for p in v[E[1]]])
            elif op == s.CONCATENAR: r = np.concatenate([v[e] for e in E], axis=q.num(0, "i"))
            elif op == s.A_FLOAT: r = a.astype("f4")
            elif op == 18: r = activar(a * v[E[1]], q.num(0, "b") if q else 0)                       # multiplicar
            elif op == 39: r = np.transpose(a, tuple(v[E[1]]))
            elif op == 25: e = np.exp(a - a.max(-1, keepdims=True)); r = e / e.sum(-1, keepdims=True)
            elif op == 74: r = a.sum(tuple(np.ravel(v[E[1]])), keepdims=bool(q.num(0, "b")))
            elif op in (23, 97): r = _agrandar(a[0], v[E[1]], op == 23, bool(q.num(3 if op == 23 else 1, "b")), bool(q.num(2 if op == 23 else 0, "b")))[None]
            elif op == 67: r = _convolucion_inversa(v[E[2]][0], v[E[1]], v[E[0]], (q.num(2, "i", 1), q.num(1, "i", 1)), q.num(0, "b"), v[E[3]] if len(E) > 3 and E[3] >= 0 else None)[None]
            elif op == s.MAXIMO:
                k = (q.num(4, "i"), q.num(3, "i")); paso = (q.num(2, "i", 1), q.num(1, "i", 1)); y = s._borde(a[0], k, paso, q.num(0, "b"), -1e9)
                r = np.lib.stride_tricks.sliding_window_view(y, k, axis=(0, 1))[::paso[0], ::paso[1]].max((3, 4))[None]
            elif op in (s.CONV, s.CONV_CANAL):
                w = v[E[1]]; paso = (q.num(2, "i", 1), q.num(1, "i", 1)); y = s._borde(a[0], w.shape[1:3], paso, q.num(0, "b"))
                r = rapido.convolucion(y, w, v[E[2]], paso) if op == s.CONV else rapido.convolucion_canal(y, w[0], v[E[2]], paso)
                r = activar(r[None], q.num(3 if op == s.CONV else 4, "b"))
            else: raise ValueError(f"capa {op} no soportada")
            v[S[0]] = r
        return [v[o] for o in s.salidas]


def _agrandar(a, tam, lineal, medio, esquinas):
    h, w = a.shape[:2]; H, W = int(tam[0]), int(tam[1]); f = lambda n, N: np.arange(N) * ((n - 1) / max(N - 1, 1)) if esquinas else (np.arange(N) + .5) * n / N - (.5 if lineal else 0) if medio else np.arange(N) * n / N
    y, x = f(h, H), f(w, W)
    if not lineal: return a[np.clip(np.floor(y).astype(int), 0, h - 1)][:, np.clip(np.floor(x).astype(int), 0, w - 1)]
    y, x = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1); i, j = np.floor(y).astype(int), np.floor(x).astype(int); i2, j2 = np.minimum(i + 1, h - 1), np.minimum(j + 1, w - 1); fy, fx = (y - i)[:, None, None].astype("f4"), (x - j)[None, :, None].astype("f4")
    return (a[i][:, j] * (1 - fx) + a[i][:, j2] * fx) * (1 - fy) + (a[i2][:, j] * (1 - fx) + a[i2][:, j2] * fx) * fy


def _convolucion_inversa(a, k, tam, paso, modo, bias):
    h, w, _ = a.shape; co, kh, kw, _ = k.shape; H, W = int(tam[1]), int(tam[2]); o = np.zeros(((h - 1) * paso[0] + kh, (w - 1) * paso[1] + kw, co), "f4")
    for i in range(kh):
        for j in range(kw): o[i:i + h * paso[0]:paso[0], j:j + w * paso[1]:paso[1]][:h, :w] += np.tensordot(a, k[:, i, j], axes=(2, 1))
    y, x = [(max(n - N, 0) // 2 if modo == 0 else 0) for n, N in zip(o.shape, (H, W))]; o = o[y:y + H, x:x + W]; return o if bias is None else o + bias


_redes = {}


def _red(nombre):
    if nombre not in _redes: _redes[nombre] = Red(nombre)
    return _redes[nombre]


def _recorte(im, cx, cy, lado, ang, n):
    g = (np.arange(n) + .5) / n - .5; X, Y = np.meshgrid(g, g); c, s = np.cos(ang), np.sin(ang)
    k = int(lado / n / 2)
    if k > 1:   # achicar antes para no perder detalle
        from .imagen import borroso
        a, b = int(max(cx - lado, 0)), int(max(cy - lado, 0)); im = borroso(im[b:int(cy + lado) + 2, a:int(cx + lado) + 2], k * .6); cx, cy = cx - a, cy - b
    return muestras(im, cx + lado * (X * c - Y * s), cy + lado * (X * s + Y * c))


_g16 = (np.stack(np.meshgrid(np.arange(16), np.arange(16)), -1).reshape(-1, 2) + .5) / 16
_g8 = (np.stack(np.meshgrid(np.arange(8), np.arange(8)), -1).reshape(-1, 2) + .5) / 8
ANCLAS = np.vstack([np.repeat(_g16, 2, 0), np.repeat(_g8, 6, 0)])


def _candidatas(im, cx, cy, lado, ang):
    caja, punt = _red("face_detector.tflite").correr(_recorte(im, cx, cy, lado, ang, 128)[None] * 2 - 1)
    p = 1 / (1 + np.exp(-np.clip(punt.ravel(), -50, 50))); out = []
    for i in np.argsort(-p)[:2]:
        if p[i] < .45: break
        b = caja[0, i] / 128; x, y = b[0] + ANCLAS[i, 0] - .5, b[1] + ANCLAS[i, 1] - .5; c, s = np.cos(ang), np.sin(ang)
        ojos = b[4:8].reshape(2, 2); giro = np.arctan2(*(ojos[1] - ojos[0])[::-1])
        out.append((float(p[i]), cx + lado * (x * c - y * s), cy + lado * (x * s + y * c), lado * float(max(b[2], b[3])), ang + giro))
    return out


def puntos(im, cx, cy, lado, ang=0., vueltas=4):
    """478 puntos (x, y en pixeles, z relativa) y confianza. Recentra solo en cada vuelta."""
    red = _red("face_landmarks_detector.tflite")
    for _ in range(vueltas):
        g = (np.arange(256) + .5) / 256 - .5; X, Y = np.meshgrid(g, g); c, s = np.cos(ang), np.sin(ang)
        out = red.correr(muestras(im, cx + lado * (X * c - Y * s), cy + lado * (X * s + Y * c))[None]); L = out[0].reshape(478, 3)
        u, w = L[:, 0] / 256 - .5, L[:, 1] / 256 - .5; P = np.c_[cx + lado * (u * c - w * s), cy + lado * (u * s + w * c), L[:, 2] / 256 * lado]
        ang = angulo(P); c, s = np.cos(-ang), np.sin(-ang); q = np.c_[P[:, 0] * c - P[:, 1] * s, P[:, 0] * s + P[:, 1] * c]
        lo, hi = q.min(0), q.max(0); m = (lo + hi) / 2; cx, cy = m[0] * np.cos(ang) - m[1] * np.sin(ang), m[0] * np.sin(ang) + m[1] * np.cos(ang); lado = 1.5 * max(hi - lo)
    return P, float(out[1].ravel()[0])


def angulo(P):
    d = P[263] - P[33]; return float(np.arctan2(d[1], d[0]))


def buscar(im, video=False):
    """Busca la cara en toda la foto. Devuelve (puntos, confianza) o (None, 0). video: no insiste con caras torcidas ni chicas."""
    h, w = im.shape[:2]; L = max(h, w); zonas = [(w / 2, h / 2, L)]
    for f in ((.62,) if video else (.62, .40)):
        lado = L * f; nx, ny = [max(1, int(np.ceil((d - lado) / (lado * .5))) + 1) for d in (w, h)]
        zonas += [(lado / 2 + i * max(w - lado, 0) / max(nx - 1, 1) if nx > 1 else w / 2, lado / 2 + j * max(h - lado, 0) / max(ny - 1, 1) if ny > 1 else h / 2, lado) for i in range(nx) for j in range(ny)]
    cand = []
    for ang in ((0.,) if video else (0., .6, -.6, 1.15, -1.15)):
        for z in zonas: cand += _candidatas(im, *z, ang)
        if ang == 0. and any(c[0] > .85 for c in cand): break
    cand.sort(reverse=True); elegidas = []
    for c in cand:
        if all(np.hypot(c[1] - e[1], c[2] - e[2]) > .35 * e[3] or abs(np.log(c[3] / e[3])) > .5 for e in elegidas): elegidas.append(c)
        if len(elegidas) == (2 if video else 5): break
    mejor = (None, 0.); tam = 0
    for _, cx, cy, lado, ang in elegidas:
        P, conf = puntos(im, cx, cy, lado * 1.7, ang); t = np.ptp(P[:, 0]) * np.ptp(P[:, 1])
        if conf > 5 and conf * min(1, (t / (.012 * w * h)) ** .25) > mejor[1] * min(1, (max(tam, 1) / (.012 * w * h)) ** .25): mejor, tam = (P, conf), t
    return mejor


def nitidez(im, P):
    """Cuanto detalle tiene la zona de la cara (para elegir fotos)."""
    ipd = np.linalg.norm(P[468, :2] - P[473, :2]); c = P[:, :2].mean(0); g = np.linspace(-1.1, 1.1, 256) * ipd; X, Y = np.meshgrid(c[0] + g, c[1] + g)
    a = muestras(im, X, Y).mean(2); d = a[1:-1, 1:-1] * 4 - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(np.sqrt((d ** 2).mean()) * 100 * min(1., ipd / 90))


def zonas(im, P, margen=2.6):
    """Separa fondo, pelo, piel del cuerpo, piel de la cara, ropa y otros. Devuelve probabilidades (alto, ancho, 6) del tamaño de im."""
    c = P[:468, :2].mean(0); tam = np.linalg.norm(np.ptp(P[:468, :2], 0)); c = c + (P[10, :2] - P[152, :2]) * .12; return zonas_en(im, c[0], c[1], tam * margen * .72, angulo(P))


def zonas_en(im, cx, cy, lado, a=0.):
    """Lo mismo, diciendole donde esta la cabeza (sirve de atras, donde no hay cara)."""
    r = _red("recorte.tflite").correr(_recorte(im, cx, cy, lado, a, 256)[None])[0][0]; r = np.exp(r - r.max(-1, keepdims=True)); r /= r.sum(-1, keepdims=True)
    h, w = im.shape[:2]; X, Y = np.meshgrid(np.arange(w) - cx, np.arange(h) - cy); u, v = (X * np.cos(a) + Y * np.sin(a)) / lado + .5, (-X * np.sin(a) + Y * np.cos(a)) / lado + .5; o = muestras(r, u * 256 - .5, v * 256 - .5); f = (u < 0) | (v < 0) | (u > 1) | (v > 1); o[f] = [1, 0, 0, 0, 0, 0]; return o
