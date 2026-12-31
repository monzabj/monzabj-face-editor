"""Una persona = una carpeta en proyectos/. proyecto.json guarda todo lo que se elige en la ventana."""
import json, os, re, shutil, time
from . import ajustes

FOTOS = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp", ".tif", ".tiff", ".avif")
VIDEOS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".3gp")
NUEVO = dict(nombre="", id="", base="", sin_barba=True, barba="auto", esfuerzo="normal", hasta="08:00", fotos=[], sliders={}, tirones=[], mini="foto", mini_foto="", pelo=dict(modo="base", arriba="", costados="", nuca="", flequillo=0, volumen=0), version="Principal", versiones={})


class Proyecto:
    def __init__(s, carpeta):
        s.carpeta = carpeta; s.archivo = os.path.join(carpeta, "proyecto.json"); s.d = json.loads(json.dumps(NUEVO)); s.d["base"] = ajustes.leer()["base"]
        try: s.d.update(json.load(open(s.archivo)))
        except (OSError, ValueError): pass
        if s.d["version"] not in s.d["versiones"]: s.d["versiones"][s.d["version"]] = {k: s.d[k] for k in ("base", "pelo", "sliders", "tirones")}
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
