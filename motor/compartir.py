"""Pasar una cara a otra persona en un .zip, e instalar las que nos pasan (hechas con esta app o caras sueltas de internet)."""
import io, json, os, re, shutil, tempfile, zipfile
import numpy as np
from . import ajustes, modelo, paquete

SIRVE = re.compile(r"^(#Win/face\.fpkd?|sourceimages/#windx11/[\w.\- ]+\.ftex)$", re.I)      # lo unico que se saca de un .zip ajeno
TOPE = 120 << 20


def guardar(archivo, carpeta, id_, nombre, mini, muestra):
    """muestra: imagen (h, w, 3) u1 para mostrar antes de instalar."""
    from PIL import Image
    with zipfile.ZipFile(archivo + ".tmp", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for raiz, _, fs in os.walk(carpeta):
            for f in sorted(fs): r = os.path.join(raiz, f); z.write(r, f"{id_}/" + os.path.relpath(r, carpeta).replace(os.sep, "/"))
        if mini is not None: z.writestr("mini.dds", mini)
        b = io.BytesIO(); Image.fromarray(muestra).save(b, "JPEG", quality=88); z.writestr("muestra.jpg", b.getvalue()); z.writestr("cara.json", json.dumps(dict(formato=1, nombre=nombre, app="Monzabj Face Editor " + ajustes.version()), ensure_ascii=False))
    os.replace(archivo + ".tmp", archivo)


def _abrir(z):
    """(prefijo de la carpeta de la cara, nombres que sirven). Acepta el .zip de la app o cualquiera que tenga una cara adentro."""
    n = [i for i in z.infolist() if not i.is_dir()]; q = [i.filename for i in n if re.search(r"(^|/)#Win/face\.fpk$", i.filename.replace("\\", "/"), re.I)]
    if not q: raise ValueError("Ese archivo no tiene ninguna cara de PES adentro.")
    if len(q) > 1: raise ValueError(f"Ese archivo trae {len(q)} caras. Tiene que tener una sola.")
    p = q[0].replace("\\", "/")[:-len("#Win/face.fpk")]; s = {i.filename: i.filename.replace("\\", "/")[len(p):] for i in n if i.filename.replace("\\", "/").startswith(p) and SIRVE.match(i.filename.replace("\\", "/")[len(p):])}
    if sum(z.getinfo(x).file_size for x in s) > TOPE: raise ValueError("Ese archivo es demasiado grande para ser una cara.")
    return p, s


def mirar(archivo):
    """Nombre, imagen de muestra (o None) y ID original, sin instalar nada."""
    with zipfile.ZipFile(archivo) as z:
        p, s = _abrir(z); n = set(z.namelist()); d = {}
        if "cara.json" in n and z.getinfo("cara.json").file_size < 5000:
            try: d = json.loads(z.read("cara.json"))
            except ValueError: pass
        im = z.read("muestra.jpg") if "muestra.jpg" in n and z.getinfo("muestra.jpg").file_size < 2 << 20 else None; i = p.strip("/").split("/")[-1]; return dict(nombre=str(d.get("nombre") or "")[:60], id=i if i.isdigit() else "", muestra=im, mini="mini.dds" in n)


def cambiar_id(carpeta, id_):
    """Hace que una cara apunte a la carpeta de otro jugador."""
    f = os.path.join(carpeta, "#Win", "face.fpk")
    with open(f, "rb") as x: b = x.read()
    a = modelo.abrir_fpk(b)
    for n in list(a.entries):
        if n.lower().endswith(".fmdl"): a.entries[n] = modelo.Modelo(a.entries[n]).editado(id_)
    with open(f, "wb") as x: x.write(modelo.como_estaba(a.write(False), b))


def instalar(archivo, id_):
    id_ = str(int(id_)); t = tempfile.mkdtemp(prefix="cara-", dir=ajustes.CASA)
    try:
        c = os.path.join(t, id_); m = None
        with zipfile.ZipFile(archivo) as z:
            _, s = _abrir(z)
            for de, a in s.items():
                r = re.fullmatch(r"(?i)(#win|sourceimages/#windx11)/([^/]+)", a); d = os.path.join(c, "#Win" if r[1].lower() == "#win" else os.path.join("sourceimages", "#windx11"), r[2]); os.makedirs(os.path.dirname(d), exist_ok=True)
                with z.open(de) as x, open(d, "wb") as y: shutil.copyfileobj(x, y)
            if "mini.dds" in z.namelist() and z.getinfo("mini.dds").file_size < 1 << 20: m = z.read("mini.dds"); m = m if m[:4] == b"DDS " else None
        cambiar_id(c, id_); modelo.validar(c, id_); return paquete.instalar(c, id_, m), m is not None
    finally: shutil.rmtree(t, ignore_errors=True)
