"""Archivos de cara del juego: paquetes .fpk, modelos .fmdl y texturas .ftex.
Los formatos los interpretan pes-file-tools y pes-fmdl-blender (ver NOTICE.md); aca esta lo que hace falta para editarlos."""
import io, json, os, re, struct, sys, types
import numpy as np
from . import ajustes

if not hasattr(os.path, "isreserved"): os.path.isreserved = lambda p: False      # solo existe en Windows
sys.path.insert(0, ajustes.TERCEROS)
from FmdlFile import FmdlContainer, FmdlFile
from pes_file_tools import fpk, ftex
from pes_file_tools import zlib as wesys

CARA = re.compile(r"(/face/real/)([^/\\]+)", re.I)      # .../face/real/<id>/...
POS, NORMAL, TANGENTE = 0, 2, 14                        # tipos de dato por vertice


def _barra(s): return s.replace("\\", "/")


def sin_comprimir(b): return bytes(wesys.tryDecompress(b))


def como_estaba(nuevo, original):
    """Comprime 'nuevo' solo si el original venia comprimido."""
    return wesys.compress(nuevo) if wesys.isCompressed(original) else bytes(nuevo)


def abrir_fpk(b):
    """Paquete con .entries (nombre -> bytes) y .write()."""
    b = sin_comprimir(b)
    if b[:6] != b"foxfpk": raise ValueError("No es un paquete de cara del juego.")
    f = fpk.FpkFile(); f.read(b); return f


def ftex_a_dds(b): return bytes(ftex.ftexToDdsBuffer(sin_comprimir(b)))


def dds_a_ftex(d, espacio): return bytes(ftex.ddsToFtexBuffer(d, espacio))


class _Comun:
    """Lo que comparten las dos formas de abrir un modelo."""
    def _texturas_propias(s):
        """(material, uso, id, ruta relativa del .ftex) de las texturas que viven en la carpeta de la cara."""
        for m in s.materials:
            for uso, t in m.textures:
                d = _barra(t.directory); e = CARA.search(d)
                if e: yield m, uso, e[2], os.path.join(*[x for x in d[e.end():].split("/") if x], "#windx11", os.path.splitext(t.filename)[0] + ".ftex")

    def local_textures(s): return s._texturas_propias()

    def _formatos(s): return FmdlFile.parseMeshFormatAssignments(s.container, FmdlFile.parseBufferOffsets(s.container))

    def _formato_de(s, i): return struct.unpack_from("<H", s.container.segment0Blocks[3][i], 8)[0]


class Liviano(_Comun):
    """Solo puntos, coordenadas de textura, triangulos y materiales. Para probar miles de cortes sin abrirlos enteros."""
    def __init__(s, raw):
        F = FmdlFile; D, K = F.FmdlVertexDatumType, F.FmdlVertexDatumFormat; c = s.container = FmdlContainer(); c.readStream(io.BytesIO(bytes(raw))); s.strings, _ = F.parseStrings(c); s.materials = F.parseMaterialInstances(c, s.strings); off = F.parseBufferOffsets(c); fm = F.parseMeshFormatAssignments(c, off); tramos = F.parseFaceIndices(c); b = bytes(c.segment1Blocks[2]); s.meshes, s.positions, s.uvs, s.faces = [], [], [], []
        for d in c.segment0Blocks[3]:
            _, _, mat, _, fid, n, primero, _, entrada = struct.unpack("<BB2xHHHH4xIIQ16x", d); campos = {t: (f, o, p) for t, f, o, p in fm[fid]}; ini, largo = tramos[entrada]; _, o, p = campos[D.position]; s.positions.append(np.ndarray((n, 3), "<f4", b, o, (p, 4)).astype(float))
            if D.uv0 in campos: f, o, p = campos[D.uv0]; t, z = ("<f2", 2) if f == K.doubleFloat16 else ("<f4", 4); s.uvs.append(np.ndarray((n, 2), t, b, o, (p, z)).astype(float))
            else: s.uvs.append(np.zeros((n, 2)))
            s.faces.append(np.frombuffer(b, "<u2", largo, off[2] + 2 * (primero + ini)).astype(np.int32).reshape(-1, 3)); s.meshes.append(types.SimpleNamespace(materialInstance=s.materials[mat]))


class Modelo(Liviano):
    """Modelo completo, con huesos, normales y todo lo necesario para escribirlo de nuevo."""
    def __init__(s, raw):
        s.raw = bytes(raw); Liviano.__init__(s, s.raw); F = FmdlFile; c = s.container; s.strings, ext = F.parseStrings(c); s.bounds = F.parseBoundingBoxes(c); s.bones = F.parseBones(c, s.strings, s.bounds); s.meshes = F.parseMeshes(c, s.bones, s.materials, ext); s.groups = F.parseMeshGroups(c, s.strings, s.bounds, s.meshes, ext)
        if not s.meshes: raise ValueError("El modelo no tiene mallas.")
        for p, u, f in zip(s.positions, s.uvs, s.faces):
            if not (np.isfinite(p).all() and np.isfinite(u).all()) or (len(f) and f.max() >= len(p)): raise ValueError("El modelo tiene puntos o triangulos invalidos.")

    def _bloques(s, b):
        """Donde esta cada bloque del archivo: {numero: inicio} de los dos segmentos, y donde figura el largo de los del segundo."""
        tabla, = struct.unpack_from("<Q", b, 8); n0, n1, base0, _, base1, _ = struct.unpack_from("<6I", b, 32); uno = {}; dos = {}; largo = {}
        for i in range(n0): q, _, o = struct.unpack_from("<HHI", b, tabla + 8 * i); uno[q] = base0 + o
        for i in range(n1): e = tabla + 8 * n0 + 12 * i; q, o, _ = struct.unpack_from("<III", b, e); dos[q] = base1 + o; largo[q] = e + 8
        return uno, dos, largo, base1

    def editado(s, id_, puntos=None):
        """El mismo archivo con los puntos movidos y apuntando a la carpeta de otro jugador."""
        b = bytearray(s.raw); uno, dos, largo, base1 = s._bloques(b)
        if puntos is not None:
            fm = s._formatos()
            for i, (viejo, nuevo) in enumerate(zip(s.positions, puntos)):
                nuevo = np.asarray(nuevo, float); assert nuevo.shape == viejo.shape and np.isfinite(nuevo).all(), "puntos invalidos"; movio = abs(nuevo - viejo).max() > 1e-8
                for tipo, _, o, paso in fm[s._formato_de(i)]:
                    if tipo == POS: np.ndarray(viejo.shape, "<f4", b, dos[2] + o, (paso, 4))[:] = nuevo
                    elif tipo in (NORMAL, TANGENTE) and movio and len(s.faces[i]): v = np.ndarray((len(viejo), 4), "<f2", b, dos[2] + o, (paso, 2)); v[:, :3] = _acompañar(v[:, :3].astype(float), viejo, nuevo, s.faces[i])
            for g in s.groups:      # la caja que usa el juego para saber si algo esta en pantalla
                if g.meshes and g.boundingBox is not None: p = np.vstack([puntos[s.meshes.index(m)] for m in g.meshes]); q = np.ndarray(8, "<f4", b, uno[13] + 32 * s.bounds.index(g.boundingBox)); q[:3] = np.maximum(q[:3], p.max(0)); q[4:7] = np.minimum(q[4:7], p.min(0))
        cola = bytearray(); fin = len(b) - dos[3]
        for i, t in enumerate(s.strings):      # los textos con la ruta nueva van al final, y se cambia a donde apunta cada uno
            n = CARA.sub(lambda e: e[1] + str(id_), _barra(t)) if CARA.search(_barra(t)) else t
            if n != t: struct.pack_into("<HHI", b, uno[12] + 8 * i, 3, len(n.encode()), fin + len(cola)); cola += n.encode() + b"\0"
        if cola: assert max(dos.values()) == dos[3], "orden de bloques desconocido"; b += cola; struct.pack_into("<I", b, largo[3], len(b) - dos[3]); struct.pack_into("<I", b, 52, len(b) - base1)
        return bytes(b)


def _acompañar(v, viejo, nuevo, F):
    """Gira direcciones guardadas por vertice lo mismo que giro la superficie en ese lugar."""
    def normal(P):
        n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); o = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(P)) for k in range(3)], 1); return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
    a, b = normal(viejo), normal(nuevo); eje = np.cross(a, b); cos = (a * b).sum(1, keepdims=True); w = np.cross(eje, v); return v + w + np.cross(eje, w) / np.maximum(1 + cos, .01)


def validar(carpeta, id_):
    """Revisa que la carpeta de una cara este completa y que todo lo que nombra exista. Tira ValueError si algo esta mal."""
    c = str(carpeta); f = os.path.join(c, "#Win", "face.fpk")
    if not os.path.isfile(f): raise ValueError("Falta #Win/face.fpk.")
    e = abrir_fpk(open(f, "rb").read()).entries; usadas = set(); modelos = 0
    if "face_high.fmdl" not in e or "hair_high.fmdl" not in e: raise ValueError("Al paquete le faltan modelos.")
    if bytes(e.get("face_diff.bin", b""))[:4] != b"FACE": raise ValueError("face_diff.bin no es valido.")
    for n, d in e.items():
        if n.lower().endswith(".fmdl"):
            m = Modelo(d); modelos += 1
            for mat, uso, de, r in m.local_textures():
                if de != str(id_) or not os.path.isfile(os.path.join(c, r)): raise ValueError(f"Falta la textura {r} (material {mat.name}).")
                usadas.add(r)
    for raiz, _, fs in os.walk(c):
        for n in fs:
            if n.lower().endswith(".ftex"): ftex_a_dds(open(os.path.join(raiz, n), "rb").read())
    return dict(jugador=str(id_), modelos=modelos, texturas=len(usadas))
