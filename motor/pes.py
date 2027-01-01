"""Paquetes de cara de PES 21: mallas, texturas y huesos."""
import collections, functools, os, struct
import numpy as np
from . import ajustes
from . import modelo as N
from . import dds

WIN = "#Win/face.fpk"


class Paquete:
    """Cara de un jugador: cara (face_high), pelo (hair_high) y acceso a sus texturas."""
    def __init__(s, carpeta, liviano=False):
        s.carpeta = str(carpeta)
        s.archivo = N.abrir_fpk(open(os.path.join(s.carpeta, WIN), "rb").read()); e = s.archivo.entries
        s.pelo = (N.Liviano if liviano else N.Modelo)(e["hair_high.fmdl"]); s.huesos = np.frombuffer(bytes(e["face_diff.bin"]), "<f4").copy()
        s.cuero = next((i for i, m in enumerate(s.pelo.meshes) if m.materialInstance.name.startswith("fox_skin")), None)

    # el modelo de la cara se abre recien cuando hace falta (para probar peinados no se usa)
    @functools.cached_property
    def cara(s): return N.Modelo(s.archivo.entries["face_high.fmdl"])

    @functools.cached_property
    def nombres(s): return [m.materialInstance.name for m in s.cara.meshes]

    @functools.cached_property
    def piel(s): return [i for i, n in enumerate(s.nombres) if n.startswith("fox_skin")]

    def textura(s, nombre):
        """Ruta del .ftex (por ejemplo 'face_bsm_alp'), donde sea que el paquete la guarde."""
        for m in ("pelo", "cara"):
            modelo = getattr(s, m)
            for mat, rol, id_, rel in modelo.local_textures():
                if os.path.basename(rel).lower() == nombre.lower() + ".ftex":
                    p = os.path.join(s.carpeta, str(rel))
                    if os.path.exists(p): return p
        for raiz, _, fs in os.walk(s.carpeta):
            for f in fs:
                if f.lower() == nombre.lower() + ".ftex": return os.path.join(raiz, f)
        return None


def ftex_crudo(p):
    return N.sin_comprimir(open(p, "rb").read())


def ftex_a_imagen(p, canales="rgba", lado=None):
    """Abre una textura del juego. lado: usar la version reducida que ya trae el archivo."""
    a = dds.abrir(N.ftex_a_dds(open(p, "rb").read()), lado); return np.ascontiguousarray(a[..., :len(canales)])


def relieve_a_imagen(p):
    """Textura de relieve como (x, y, 0, 1). Hay dos formatos: x en el rojo, o rojo en 1 y x en la transparencia; en los dos vale rojo * transparencia."""
    q = ftex_a_imagen(p); return np.stack([q[..., 0] * q[..., 3], q[..., 1], np.zeros_like(q[..., 0]), np.ones_like(q[..., 0])], -1)


def ftex_chica(p, lado): return ftex_a_imagen(p, lado=lado)


def borde(p, f):
    """Indices de los puntos que estan en un borde abierto de la malla."""
    k = {}; w = np.array([k.setdefault(tuple(v), i) for i, v in enumerate(np.round(p, 5))]); c = collections.Counter()
    for a, b, d in w[f]:
        for e in ((a, b), (b, d), (d, a)):
            if e[0] != e[1]: c[tuple(sorted(e))] += 1
    return np.unique([i for e, n in c.items() if n == 1 for i in e])


def distancia(a, b):
    return np.sqrt(((a[:, None] - b[None]) ** 2).sum(2)).min(1)


def soldar(p):
    """Para cada punto, el primero que esta en el mismo lugar (a menos de una centesima de mm)."""
    p = np.asarray(p, float); r = np.arange(len(p)); g = [np.unique(np.round(p + c, 5), axis=0, return_inverse=True)[1].ravel() for c in (0., 5e-6)]      # dos grillas corridas: con una sola, dos puntos iguales pueden caer a los dos lados de un redondeo
    for _ in range(4):
        for k in g: m = np.full(k.max() + 1, len(p)); np.minimum.at(m, k, r); r = m[k]
    return r


def normales(P, F, sold=None):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); o = np.zeros_like(P); w = np.arange(len(P)) if sold is None else sold
    for c in range(3): np.add.at(o, w[F[:, c]], n)
    o = o[w]; o = o / (np.linalg.norm(o, axis=1, keepdims=True) + 1e-12)
    return -o if o[np.argmax(P[:, 2]), 2] < 0 else o


def campo(blob, modelo, i, tipo=2):
    """Vista editable de un campo por vertice (2 = normal) dentro de los bytes del fmdl."""
    F = N.FmdlFile; desc, = struct.unpack_from("<Q", blob, 8); n0, n1, _, _, base1, _ = struct.unpack_from("<6I", blob, 32); sp = {}
    for q in range(n1): b, o, _t = struct.unpack_from("<III", blob, desc + n0 * 8 + q * 12); sp[b] = base1 + o
    fm = F.parseMeshFormatAssignments(modelo.container, F.parseBufferOffsets(modelo.container)); f, = struct.unpack_from("<H", modelo.container.segment0Blocks[3][i], 8)
    off, paso = next((o, st) for t, e, o, st in fm[f] if t == tipo)
    return np.ndarray((len(modelo.positions[i]), 4), "<f2", buffer=blob, offset=sp[2] + off, strides=(paso, 2))
