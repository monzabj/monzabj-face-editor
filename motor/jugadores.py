"""Lista de jugadores del juego (ID, nombre, equipo) y buscador. No usa numpy: lo usa la ventana directamente."""
import glob, os, struct, sys, unicodedata
from . import ajustes

INDICE = os.path.join(ajustes.DEL_JUEGO, "jugadores.tsv")
_TXT = lambda b: b.split(b"\0")[0].decode("utf8", "replace").strip()


def _sin_acentos(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c))


def armar_indice(aviso=lambda t: None):
    """Lee la base mas nueva de download/*.cpk. Tarda un par de segundos; se hace una sola vez por version del juego."""
    sys.path.insert(0, ajustes.TERCEROS)
    from pes_file_tools.cpk import CpkReader
    from pes_file_tools import zlib as wesys
    juego = ajustes.leer()["juego"]; datos = {}
    for cpk in sorted(glob.glob(os.path.join(juego, "download", "data_*.cpk")), key=lambda p: (len(os.path.basename(p)), p)):   # la ultima pisa a las anteriores
        r = CpkReader()
        try:
            r.open(cpk)
            for e in r.files:
                n = e.name.rsplit("/", 1)[-1]
                if "pesdb" in e.name and n in ("Player.bin", "Team.bin", "PlayerAssignment.bin"): datos[n] = bytes(wesys.tryDecompress(r.readFile(e)))
        finally: r.close()
    if "Player.bin" not in datos: raise RuntimeError(f"No encontré la base de jugadores en {juego}/download")
    b, t, a = datos["Player.bin"], datos.get("Team.bin", b""), datos.get("PlayerAssignment.bin", b""); equipo, de = {}, {}
    for i in range(0, len(t) - 1531, 1532): equipo[struct.unpack_from("<I", t, i + 8)[0]] = _TXT(t[i + 368:i + 438])
    for i in range(0, len(a) - 15, 16):
        _, jug, eq, _ = struct.unpack_from("<4I", a, i); de.setdefault(jug, []).append(equipo.get(eq, ""))
    os.makedirs(ajustes.DEL_JUEGO, exist_ok=True)
    with open(INDICE + ".tmp", "w", encoding="utf8") as f:
        for i in range(0, len(b) - 311, 312):
            id_ = struct.unpack_from("<I", b, i + 8)[0]; n = _TXT(b[i + 68:i + 129]) or _TXT(b[i + 129:i + 190])
            f.write(f"{id_}\t{n}\t{', '.join(dict.fromkeys(x for x in de.get(id_, []) if x))}\n")
    os.replace(INDICE + ".tmp", INDICE)


class Lista:
    def __init__(s):
        if not os.path.exists(INDICE): armar_indice()
        s.todos = {}
        for l in open(INDICE, encoding="utf8"):
            id_, n, e = l.rstrip("\n").split("\t"); s.todos[id_] = (n, e)
        s._claves = {i: _sin_acentos(f"{n} {e}") for i, (n, e) in s.todos.items()}
        s._nombres = {i: _sin_acentos(n) for i, (n, _) in s.todos.items()}

    def nombre(s, id_):
        id_ = str(id_); a = ajustes.leer()["apodos"].get(id_); n = s.todos.get(id_, ("", ""))[0]
        return f"{a} ({n})" if a and n else a or n

    def buscar(s, texto, tope=200):
        """Por ID (completo o el principio) o por palabras del nombre, apellido o equipo, sin importar acentos ni orden."""
        q = _sin_acentos(texto).split(); ap = {i: _sin_acentos(a) for i, a in ajustes.leer()["apodos"].items()}
        if not q: return []
        r = []
        for i in s._claves.keys() | ap.keys():
            c = s._claves.get(i, "") + " " + ap.get(i, "")
            if len(q) == 1 and q[0].isdigit():
                if i.startswith(q[0]): r.append((i != q[0], len(i), i))
            elif all(p in c for p in q):
                n = (ap.get(i, "") + " " + s._nombres.get(i, "")).split()
                en_nombre = sum(any(w == p for w in n) * 2 + any(w.startswith(p) for w in n) for p in q)   # primero los que coinciden en nombre o apellido
                r.append((i not in ap, -en_nombre, s._nombres.get(i, "")+i, i))
        return [(x[-1], s.nombre(x[-1]), s.todos.get(x[-1], ("", ""))[1]) for x in sorted(r)[:tope]]
