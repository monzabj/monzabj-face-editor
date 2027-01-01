"""Una persona = una carpeta en proyectos/. proyecto.json guarda todo lo que se elige en la ventana."""
import json, os, re, shutil, time
from . import ajustes

FOTOS = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp", ".tif", ".tiff", ".avif")
VIDEOS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".3gp")
NUEVO = dict(nombre="", id="", base="", sin_barba=True, barba="auto", esfuerzo="normal", hasta="08:00", fotos=[], sliders={}, tirones=[], mini="foto", mini_foto="", mini_imagen="", mini_ajustes={}, instalar="todo", pelo=dict(modo="base", arriba="", costados="", nuca="", flequillo=0, volumen=0), version="Principal", versiones={})


class Proyecto:
    def __init__(s, carpeta):
        s.carpeta = carpeta; s.archivo = os.path.join(carpeta, "proyecto.json"); s.d = json.loads(json.dumps(NUEVO)); s.d["base"] = ajustes.leer()["base"]
        try: s.d.update(json.load(open(s.archivo)))
        except (OSError, ValueError): pass
        if s.d["version"] not in s.d["versiones"]: s.d["versiones"][s.d["version"]] = {k: s.d[k] for k in ("base", "pelo", "sliders", "tirones")}
        if s.d["mini"] == "no": s.d.update(mini="foto", instalar="cara")      # hasta la 1.2 era "No cambiarla"
        for c in ("fotos", "salida"): os.makedirs(os.path.join(carpeta, c), exist_ok=True)

    @staticmethod
    def crear(nombre):
        base = re.sub(r"[^\w\- ]", "", nombre).strip() or "cara"; c = base; i = 2
        while os.path.exists(os.path.join(ajustes.PROYECTOS, c)): c = f"{base} {i}"; i += 1
        os.makedirs(os.path.join(ajustes.PROYECTOS, c)); p = Proyecto(os.path.join(ajustes.PROYECTOS, c)); p.d["nombre"] = nombre.strip() or c; p.d["pelo"]["modo"] = "partes"; p.guardar(); return p

    @staticmethod
    def todos():
        if not os.path.isdir(ajustes.PROYECTOS): return []
        l = [os.path.join(ajustes.PROYECTOS, x) for x in os.listdir(ajustes.PROYECTOS) if os.path.exists(os.path.join(ajustes.PROYECTOS, x, "proyecto.json"))]; return sorted(l, key=lambda c: -os.path.getmtime(os.path.join(c, "proyecto.json")))

    def guardar(s):
        t = s.archivo + ".tmp"
        with open(t, "w", encoding="utf8") as f: json.dump(s.d, f, ensure_ascii=False, indent=1)
        os.replace(t, s.archivo)

    def ruta(s, *x): return os.path.join(s.carpeta, *x)

    def miniface(s):
        """De donde sale la miniface y como se acomodo, tal como lo pide el motor."""
        de = s.d["mini"]; a = s.d["mini_imagen"] if de == "imagen" else s.d["mini_foto"] if de == "foto" else ""; f = next((f for f in s.d["fotos"] if f["archivo"] == a), {}) if de == "foto" else {}
        return dict(mini_de=de, mini_foto=a, mini_espejada=bool(f.get("espejada")), mini_ajuste=s.d["mini_ajustes"].get(f"{de}:{a}") or {})

    def ajustar_mini(s, **c): m = s.miniface(); s.d["mini_ajustes"][f"{m['mini_de']}:{m['mini_foto']}"] = {k: v for k, v in dict(m["mini_ajuste"], **c).items() if v not in (None, 0)}

    def imagen_mini(s, archivo):
        """Guarda una imagen ya lista para la miniface. Va aparte de las fotos: no se usa para armar la cara."""
        n = "miniface" + os.path.splitext(archivo)[1].lower()
        if os.path.abspath(archivo) != os.path.abspath(s.ruta(n)): shutil.copy2(archivo, s.ruta(n))
        s.d.update(mini="imagen", mini_imagen=n); s.d["mini_ajustes"].pop(f"imagen:{n}", None); s.guardar()

    def agregar(s, archivos):
        """Copia fotos y videos al proyecto. Devuelve cuantos entraron."""
        n = 0
        for a in archivos:
            if os.path.isdir(a): n += s.agregar([os.path.join(a, x) for x in sorted(os.listdir(a))]); continue
            e = os.path.splitext(a)[1].lower()
            if e not in FOTOS + VIDEOS: continue
            b = os.path.basename(a); d = b; i = 2
            while os.path.exists(s.ruta("fotos", d)):
                if os.path.getsize(s.ruta("fotos", d)) == os.path.getsize(a): d = None; break      # ya estaba
                d = f"{os.path.splitext(b)[0]} ({i}){e}"; i += 1
            if d is None: continue
            shutil.copy2(a, s.ruta("fotos", d)); s.d["fotos"].append(dict(archivo=d, usar=True, espejada=False, video=e in VIDEOS)); n += 1
        s.guardar(); return n

    def sacar(s, archivo):
        s.d["fotos"] = [f for f in s.d["fotos"] if f["archivo"] != archivo]
        try: os.remove(s.ruta("fotos", archivo))
        except OSError: pass
        s.guardar()
