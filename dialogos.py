"""Ventanas secundarias: ayuda, preguntas, eleccion de cabeza y de corte, y la preparacion de la primera vez."""
import json, os, subprocess, sys, threading
import tkinter as tk
from tkinter import filedialog, ttk
from motor import ajustes, juego

PARTES = (("arriba", "Adelante y arriba"), ("costados", "Costados"), ("nuca", "Nuca"))


def imagen(r, datos): return tk.PhotoImage(data=b"P6 %d %d 255\n" % (r["w"], r["h"]) + datos)


def rueda(w, f):
    """Rueda del mouse: en Tk 9 y Windows llega como MouseWheel; en Tk 8 de Linux, como botones 4 y 5. f(1) o f(-1)."""
    def g(n): return lambda e: f(n)
    w.bind("<Button-4>", g(1)); w.bind("<Button-5>", g(-1)); w.bind("<MouseWheel>", lambda e: f(1 if e.delta > 0 else -1))


class Ayuda:
    """Cartelito al dejar el mouse quieto."""
    def __init__(s, w, texto): s.w, s.t, s.v, s.id = w, texto, None, None; w.bind("<Enter>", s.entrar, "+"); w.bind("<Leave>", s.salir, "+"); w.bind("<ButtonPress>", s.salir, "+")
    def entrar(s, e): s.id = s.w.after(600, s.mostrar)

    def mostrar(s):
        s.v = tk.Toplevel(s.w); s.v.wm_overrideredirect(True); s.v.wm_geometry(f"+{s.w.winfo_rootx() + 10}+{s.w.winfo_rooty() + s.w.winfo_height() + 4}"); tk.Label(s.v, text=s.t, bg="#ffffe0", fg="black", relief="solid", bd=1, justify="left", padx=4, pady=2, wraplength=360).pack()

    def salir(s, e=None):
        if s.id: s.w.after_cancel(s.id); s.id = None
        if s.v: s.v.destroy(); s.v = None


# ---------- preguntas cortas ----------
def _dialogo(app, titulo, texto):
    v = tk.Toplevel(app); v.title(titulo); v.transient(app); v.resizable(False, False); f = ttk.Frame(v, padding=12); f.pack(); ttk.Label(f, text=texto, wraplength=380).pack(anchor="w"); v.wm_geometry(f"+{app.winfo_rootx() + 200}+{app.winfo_rooty() + 150}"); return v, f


def _esperar(app, v, f, aceptar):
    b = ttk.Frame(f); b.pack(fill="x", pady=(10, 0)); ttk.Button(b, text="Cancelar", command=v.destroy).pack(side="right"); ttk.Button(b, text="Aceptar", command=aceptar).pack(side="right", padx=4); v.bind("<Return>", lambda e: aceptar()); v.bind("<Escape>", lambda e: v.destroy()); v.wait_visibility(); v.grab_set(); app.wait_window(v)


def preguntar(app, titulo, texto, valor=""):
    r = []; v, f = _dialogo(app, titulo, texto); e = ttk.Entry(f, width=40); e.insert(0, valor); e.pack(pady=(6, 0)); e.focus_set(); _esperar(app, v, f, lambda: (r.append(e.get().strip()), v.destroy())); return r[0] if r else None


def elegir(app, titulo, texto, opciones):
    r = []; v, f = _dialogo(app, titulo, texto); l = tk.Listbox(f, width=40, height=min(10, len(opciones)), exportselection=False); l.pack(pady=(6, 0)); [l.insert("end", o) for o in opciones]; l.selection_set(0); l.focus_set(); _esperar(app, v, f, lambda: (r.append(l.curselection()[0]) if l.curselection() else None, v.destroy())); return r[0] if r else None


# ---------- elegir el corte mirando ----------
class ElegirCorte(tk.Toplevel):
    """Varios cortes puestos en la cara de la persona, al lado de su foto. Se elige uno entero o se arma con partes de varios."""
    N, W, H = 8, 204, 222
    VISTAS = (("Frente", (0,)), ("3/4", (40, -40)), ("Perfil", (90, -90)), ("Atrás", (180, 140, -140)))

    def __init__(s, app):
        super().__init__(app); s.app = app; s.title("Elegir el corte"); s.transient(app); s.resizable(False, False); s.im = {}; s.op = []; s.vistos = []; s.elegida = None; s.turno = 0; s.con_foto = []; s.giro = 0; d = app.p.d["pelo"]; s.va = {k: d.get(k) for k in ("arriba", "costados", "nuca", "flequillo", "volumen")} if d["modo"] == "partes" and d.get("arriba") else None; b = os.path.basename(str(app.p.d["base"])); s.cambio = False
        if s.va is None and b.isdigit(): s.va = dict(arriba=b, costados=b, nuca=b, flequillo=0, volumen=0)      # hoy lleva el corte de la cabeza
        a = ttk.Frame(s, padding=(8, 8, 8, 4)); a.pack(fill="x"); ttk.Label(a, text="Mirar de:").pack(side="left"); s.lado = tk.StringVar(value="Frente")
        for n, _ in s.VISTAS: ttk.Radiobutton(a, text=n, value=n, variable=s.lado, command=s.cambio_lado).pack(side="left", padx=4)
        ttk.Label(a, text="Un clic elige, doble clic lo pone entero.").pack(side="right")
        c = ttk.Frame(s, padding=(8, 0)); c.pack(); iz = ttk.Frame(c); iz.grid(row=0, column=0, sticky="n", padx=(0, 10)); vacia = s.im["vacia"] = tk.PhotoImage(width=s.W, height=s.H)
        ttk.Label(iz, text="La foto").pack(anchor="w"); s.l_foto = tk.Label(iz, image=vacia, bg="#525252", fg="white", compound="center", bd=2); s.l_foto.pack(); s.t_como = ttk.Label(iz, text="Como está ahora"); s.t_como.pack(anchor="w", pady=(6, 0)); s.l_va = tk.Label(iz, image=vacia, bg="#525252", fg="white", compound="center", bd=2, text="" if s.va else "Todavía nada"); s.l_va.pack(); s.t_va = ttk.Label(iz, text="", width=30, wraplength=s.W, justify="left"); s.t_va.pack(anchor="w")
        g = ttk.Frame(c); g.grid(row=0, column=1, sticky="n"); s.cu = []
        for i in range(s.N):
            f = ttk.Frame(g); f.grid(row=i // 4, column=i % 4, padx=3, pady=(0, 4)); l = tk.Label(f, image=vacia, bg="#525252", fg="white", compound="center", bd=0, highlightthickness=3, highlightbackground="#525252", cursor="hand2"); l.pack(); t = ttk.Label(f, text="", width=27, anchor="center"); t.pack(); s.cu.append((l, t)); l.bind("<Button-1>", lambda e, i=i: s.elegir(i)); l.bind("<Double-Button-1>", lambda e, i=i: (s.elegir(i), s.poner("todo")))
            s.bind(str(i + 1), lambda e, i=i: s.elegir(i))
        b = ttk.Frame(s, padding=8); b.pack(fill="x"); s.b_como = ttk.Button(b, text="Más parecidos al elegido", command=s.como, state="disabled"); s.b_como.pack(side="left"); ttk.Button(b, text="Otras opciones", command=s.mas).pack(side="left", padx=4); ttk.Button(b, text="Las primeras", command=s.primeras).pack(side="left"); ttk.Label(b, text="      Del elegido, poner:").pack(side="left"); s.b_poner = []
        for k, n in (("todo", "Todo"), ("arriba", "Arriba"), ("costados", "Costados"), ("nuca", "Nuca")): w = ttk.Button(b, text=n, width=9, command=lambda k=k: s.poner(k), state="disabled"); w.pack(side="left", padx=2); s.b_poner.append(w)
        ttk.Button(b, text="Cancelar", command=s.destroy).pack(side="right"); s.b_usar = ttk.Button(b, text="Usar", command=s.usar, state="disabled"); s.b_usar.pack(side="right", padx=4); s.bind("<Escape>", lambda e: s.destroy()); s.bind("<Return>", lambda e: s.usar()); s.primeras()

    # ---- pedir opciones ----
    def _datos(s): d = s.app.datos_vista(); return dict(sliders=d["sliders"], tirones=d["tirones"], w=s.W, h=s.H, giro=s.giro)

    def _pedir(s, **k):
        s.turno += 1; t = s.turno; [(l.config(image=s.im["vacia"], text="...", highlightbackground="#525252"), n.config(text="")) for l, n in s.cu]; s.elegida = None; s._botones(); s.app.motor.pedir("opciones", lambda r, _: s.llegaron(r, t), n=s.N, **k)

    def primeras(s): s.vistos = []; s._pedir()
    def mas(s): s._pedir(ya=s.vistos)
    def como(s): s.elegida is not None and s._pedir(como=s.op[s.elegida]["arriba"], ya=[])

    def llegaron(s, r, t):
        if not s.winfo_exists() or t != s.turno: return
        if r.get("error"): s.cu[0][0].config(text=""); s.app.estado(r["error"]); return s.destroy()
        s.op = r["opciones"]; s.con_foto = r["vistas"]; s.vistos += [o["arriba"] for o in s.op if not o.get("mezcla")]
        for i, (l, n) in enumerate(s.cu):
            if i >= len(s.op): l.config(text="", image=s.im["vacia"]); continue
            o = s.op[i]; n.config(text="La mejor mezcla" if o.get("mezcla") else s.nombre(o["arriba"]))
        s.cambio_lado()

    def nombre(s, i): n = s.app.lista.nombre(i) if s.app.lista else ""; return (n[:19] + "…" if len(n) > 20 else n) + f"  {i}" if n else str(i)

    # ---- dibujar ----
    def cambio_lado(s):
        g = dict(s.VISTAS)[s.lado.get()]; s.giro = next((x for x in g if x in s.con_foto), g[0]); s.turno += 1; t = s.turno; m = s.app.motor
        if s.giro in s.con_foto: m.pedir("probar_corte", lambda r, d: s.llego(s.l_foto, "foto", r, d, t), foto=True, **s._datos())
        else: s.l_foto.config(image=s.im["vacia"], text="No hay fotos\nde este lado")
        s.dibujar_va(t)
        for i, o in enumerate(s.op): m.pedir("probar_corte", lambda r, d, i=i: s.llego(s.cu[i][0], i, r, d, t), corte=o, **s._datos())

    def llego(s, w, k, r, datos, t):
        if not s.winfo_exists() or t != s.turno: return
        if r.get("error"): return w.config(image=s.im["vacia"], text="No se pudo\ndibujar")
        s.im[k] = imagen(r, datos); w.config(image=s.im[k], text="")

    def dibujar_va(s, t=None):
        if s.va: s.app.motor.pedir("probar_corte", lambda r, d: s.llego(s.l_va, "va", r, d, t or s.turno), corte=s.va, **s._datos()); i = [s.va[z] for z, _ in PARTES]; s.t_va.config(text=s.nombre(i[0]) if len(set(i)) == 1 else "\n".join(f"{n.split()[-1].capitalize()}: {s.nombre(x)}" for (_, n), x in zip(PARTES, i)))

    # ---- elegir ----
    def _botones(s): [b.config(state="normal" if s.elegida is not None else "disabled") for b in s.b_poner + [s.b_como]]

    def elegir(s, i):
        if i >= len(s.op): return
        s.elegida = i; [l.config(highlightbackground="#3daee9" if k == i else "#525252") for k, (l, _) in enumerate(s.cu)]; s._botones()

    def poner(s, que):
        if s.elegida is None: return
        o = s.op[s.elegida]; va = dict(s.va or o)
        for z in [z for z, _ in PARTES] if que == "todo" else [que]: va[z] = o[z]
        if que in ("todo", "arriba"): va["flequillo"] = o.get("flequillo", 0)
        va.setdefault("volumen", 0); va.pop("mezcla", None); s.va = va; s.cambio = True; s.t_como.config(text="Como va quedando"); s.b_usar.config(state="normal"); s.dibujar_va()

    def usar(s):
        if not s.va or not s.cambio: return
        a = s.app; d = dict(modo="partes", **{k: s.va.get(k) or 0 for k in ("arriba", "costados", "nuca", "flequillo", "volumen")}); s.destroy(); a.poner_pelo(d)


# ---------- elegir una cabeza o un jugador puntual ----------
class ElegirBase(tk.Toplevel):
    """Buscar de que jugador sale la cabeza, o una parte del pelo (zona)."""
    def __init__(s, app, zona=None):
        super().__init__(app); s.app = app; s.zona = zona; s.title("Pelo: " + dict(PARTES)[zona].lower() if zona else "Cabeza de base"); s.transient(app); s.geometry("860x480"); s.ids = []; s.hay = juego.ids_con_cara()
        a = ttk.Frame(s, padding=8); a.pack(fill="x"); ttk.Label(a, text="Jugador:").pack(side="left"); s.q = tk.StringVar(); e = ttk.Entry(a, textvariable=s.q, width=32); e.pack(side="left", padx=4); e.focus_set(); s.q.trace_add("write", lambda *_: s.buscar()); ttk.Button(a, text="Cortes parecidos al elegido", command=s.parecidos).pack(side="left", padx=8)
        b = ttk.Frame(s, padding=(8, 0)); b.pack(fill="both", expand=True); s.l = tk.Listbox(b, width=36, exportselection=False); y = ttk.Scrollbar(b, command=s.l.yview); s.l.config(yscrollcommand=y.set); s.l.pack(side="left", fill="y"); y.pack(side="left", fill="y"); s.l.bind("<<ListboxSelect>>", lambda e: s.mostrar()); d = ttk.Frame(b); d.pack(side="left", fill="both", expand=True, padx=8); s.im = tk.Label(d, bg="#525252"); s.im.pack(fill="both", expand=True); s.nota = ttk.Label(d, text="Escribí un nombre o un ID."); s.nota.pack(pady=4)
        c = ttk.Frame(s, padding=8); c.pack(fill="x"); ttk.Button(c, text="Cancelar", command=s.destroy).pack(side="right"); s.ok = ttk.Button(c, text="Usar este", command=s.usar, state="disabled"); s.ok.pack(side="right", padx=4); s.bind("<Escape>", lambda e: s.destroy()); a = app.p.d["pelo"].get(zona) if zona else str(app.p.d["base"]); g = getattr(app, "sugeridos", {}).get(zona, []) if zona else []; s.poner(([a] if a and a not in g else []) + g); s.ids and (s.l.selection_set(s.ids.index(a) if a in s.ids else 0), s.mostrar())

    def poner(s, ids):
        s.ids = ids; s.l.delete(0, "end"); L = s.app.lista
        for i in ids: s.l.insert("end", f" {i}  {L.nombre(i) if L else ''}")

    def buscar(s): q = s.q.get(); q.strip() and s.app.lista and s.poner([i for i, _, _ in s.app.lista.buscar(q, 400) if i in s.hay][:120])
    def actual(s): c = s.l.curselection(); return s.ids[c[0]] if c else None

    def parecidos(s):
        i = s.actual()
        if not i: return s.nota.config(text="Elegí primero uno de la lista.")
        s.nota.config(text="Buscando..."); s.app.motor.pedir("similares", lambda r, _: s.winfo_exists() and (s.nota.config(text=r["error"]) if r.get("error") else (s.poner([i] + r["ids"]), s.l.selection_set(0), s.mostrar())), id=i)

    def mostrar(s): i = s.actual(); i and (s.nota.config(text="Cargando..."), s.app.motor.pedir("ver_base", lambda r, d, i=i: s.llego(i, r, d), id=i, giros=dict(arriba=(0, 55), costados=(55, 100), nuca=(130, 180)).get(s.zona, (0, 55))))

    def llego(s, i, r, datos):
        if not s.winfo_exists() or i != s.actual(): return
        if r.get("error"): s.ok.config(state="disabled"); return s.nota.config(text=r["error"])
        s.foto = imagen(r, datos); s.im.config(image=s.foto); s.ok.config(state="normal" if r["sirve"] else "disabled"); s.nota.config(text=f"{i}  {s.app.lista.nombre(i) if s.app.lista else ''}" if r["sirve"] else "Este no sirve de base: no trae el cuero cabelludo separado.")

    def usar(s):
        i = s.actual(); a = s.app
        if s.zona: a.partes[s.zona].set(i); s.destroy(); return a.cambio_parte(s.zona)
        s.destroy(); a.cambiar_cabeza(i)


# ---------- una cara que nos pasaron ----------
class InstalarArchivo(tk.Toplevel):
    """Muestra la cara de un .zip y pregunta a que jugador reemplaza."""
    def __init__(s, app, archivo):
        super().__init__(app); s.app = app; s.archivo = archivo; s.title("Instalar una cara"); s.transient(app); s.resizable(False, False); s.ids = []; f = ttk.Frame(s, padding=12); f.pack(); s.wm_geometry(f"+{app.winfo_rootx() + 240}+{app.winfo_rooty() + 120}"); s.bind("<Escape>", lambda e: s.destroy())
        from motor import compartir
        try: d = compartir.mirar(archivo)
        except Exception as e: ttk.Label(f, text=str(e) if isinstance(e, ValueError) else "No pude leer ese archivo.", wraplength=420).pack(); ttk.Button(f, text="Cerrar", command=s.destroy).pack(pady=(10, 0)); return
        if d["muestra"]:
            try: import io; from PIL import Image, ImageTk; s.im = ImageTk.PhotoImage(Image.open(io.BytesIO(d["muestra"])).convert("RGB").resize((520, 320)), master=s); tk.Label(f, image=s.im).pack()
            except Exception: pass
        s.mini = d["mini"]; ttk.Label(f, text=(f"{d['nombre']}. " if d["nombre"] else "") + "¿A qué jugador reemplaza? Escribí nombre, equipo o ID:").pack(anchor="w", pady=(8, 2)); s.q = tk.StringVar(value=d["id"] if d["id"] not in ("", "1") else ""); e = ttk.Entry(f, textvariable=s.q, width=50); e.pack(fill="x"); s.l = tk.Listbox(f, height=6, exportselection=False); s.l.pack(fill="x", pady=4); b = ttk.Frame(f); b.pack(fill="x", pady=(6, 0)); ttk.Button(b, text="Cancelar", command=s.destroy).pack(side="right"); s.ok = ttk.Button(b, text="Instalar en el juego", command=s.instalar); s.ok.pack(side="right", padx=4); s.t = ttk.Label(b, text=""); s.t.pack(side="left"); s.q.trace_add("write", lambda *_: s.buscar()); e.bind("<Return>", lambda e: s.instalar()); s.buscar(); e.focus_set()

    def buscar(s):
        q = s.q.get().strip(); L = s.app.lista; s.l.delete(0, "end"); s.ids = [(i, n, e) for i, n, e in (L.buscar(q, 60) if L and q else [])]
        for i, n, e in s.ids: s.l.insert("end", f" {i:>7}   {n}" + (f"   —   {e}" if e else ""))
        if s.ids: s.l.selection_set(0)
        elif q.isdigit(): s.ids = [(q, "", "")]; s.l.insert("end", f" {q:>7}   (ese ID)"); s.l.selection_set(0)

    def instalar(s):
        c = s.l.curselection()
        if not c or not s.ids: return s.t.config(text="Elegí un jugador de la lista.")
        i = s.ids[c[0]][0]; s.ok.config(state="disabled"); s.t.config(text="Instalando..."); s.app.motor.pedir("instalar_archivo", lambda r, _: s.listo(r, i), archivo=s.archivo, id=i)

    def listo(s, r, i):
        if r.get("error"): return s.winfo_exists() and (s.ok.config(state="normal"), s.t.config(text=r["error"][:70]))
        s.app.estado(f"Instalada en el ID {i}" + (" con miniface." if r["mini"] else ".") + " Ya podés abrir el juego."); s.winfo_exists() and s.destroy()


# ---------- miniface ----------
class EditarMini(tk.Toplevel):
    """De donde sale la miniface y como queda, al lado de la que hay hoy en el juego."""
    LADO = 352

    def __init__(s, app):
        super().__init__(app); s.app = app; s.p = app.p; s.title("Miniface"); s.transient(app); s.resizable(False, False); s.im = {}; s.pide = s.falta = False; s.xy = None; d = s.p.d; f = ttk.Frame(s, padding=10); f.pack(); s.wm_geometry(f"+{app.winfo_rootx() + 260}+{app.winfo_rooty() + 90}"); iz = ttk.Frame(f); iz.pack(side="left", anchor="n"); de = ttk.Frame(f, padding=(12, 0, 0, 0)); de.pack(side="left", fill="both", anchor="n")
        s.cv = tk.Canvas(iz, width=s.LADO, height=s.LADO, bg="#666", highlightthickness=0, cursor="fleur"); s.cv.pack(); ttk.Label(iz, text="Arrastrá para mover. Rueda: más chica o más grande.").pack(anchor="w", pady=(4, 0)); s.cv.bind("<ButtonPress-1>", lambda e: setattr(s, "xy", (e.x, e.y))); s.cv.bind("<B1-Motion>", s.mover); s.cv.bind("<ButtonRelease-1>", lambda e: s.p.guardar()); rueda(s.cv, lambda n: s.zoom.set(max(-60, min(100, s.zoom.get() + 4 * n))))
        g = ttk.LabelFrame(de, text="Sale de", padding=6); g.pack(fill="x"); g.columnconfigure(1, weight=1); s.de = tk.StringVar(value=d["mini"])
        ttk.Radiobutton(g, text="Una foto", value="foto", variable=s.de, command=s.cambio).grid(row=0, column=0, sticky="w"); s.foto = ttk.Combobox(g, state="readonly", width=20, values=app.fotos_mini()); s.foto.set(d["mini_foto"]); s.foto.grid(row=0, column=1, sticky="ew", padx=(6, 0)); s.foto.bind("<<ComboboxSelected>>", lambda e: (s.de.set("foto"), s.cambio()))
        ttk.Radiobutton(g, text="Una imagen", value="imagen", variable=s.de, command=s.cambio).grid(row=1, column=0, sticky="w"); w = ttk.Button(g, text="Elegir...", command=s.elegir); w.grid(row=1, column=1, sticky="w", padx=(6, 0), pady=2); Ayuda(w, "Una imagen ya lista, por ejemplo hecha con otro programa. Si tiene el fondo transparente se respeta; si no, la app lo saca. También podés pegarla con Ctrl+V.")
        w = ttk.Radiobutton(g, text="El modelo 3D", value="modelo", variable=s.de, command=s.cambio); w.grid(row=2, column=0, columnspan=2, sticky="w"); w.config(state="normal" if app.hay else "disabled")
        g = ttk.LabelFrame(de, text="Retoque", padding=6); g.pack(fill="x", pady=(8, 0)); g.columnconfigure(1, weight=1); s.zoom, s.luz, s.ropa = tk.DoubleVar(), tk.DoubleVar(), tk.BooleanVar(value=True)
        for i, (n, v, a, b) in enumerate((("Tamaño", s.zoom, -60, 100), ("Luz", s.luz, -100, 100))): ttk.Label(g, text=n).grid(row=i, column=0, sticky="w"); e = ttk.Scale(g, from_=a, to=b, variable=v); e.grid(row=i, column=1, sticky="ew", padx=(6, 0)); e.bind("<Double-Button-1>", lambda e, v=v: (v.set(0), "break")[1]); e.bind("<ButtonRelease-1>", lambda e: s.p.guardar()); v.trace_add("write", lambda *_: s.retoco())
        s.b_ropa = ttk.Checkbutton(g, text="Que se vea la ropa", variable=s.ropa, command=s.retoco); s.b_ropa.grid(row=2, column=0, columnspan=2, sticky="w"); ttk.Button(g, text="Como estaba", command=s.a_cero).grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        g = ttk.LabelFrame(de, text="Hoy en el juego", padding=6); g.pack(fill="x", pady=(8, 0)); s.l_hoy = tk.Label(g, width=112, height=112, bg="#666", image=s._vacia()); s.l_hoy.pack(side="left"); s.t_hoy = ttk.Label(g, text="Elegí primero a qué jugador reemplaza.", wraplength=150); s.t_hoy.pack(side="left", padx=8)
        b = ttk.Frame(de); b.pack(fill="x", pady=(10, 0)); s.ok = ttk.Button(b, text="Instalar solo la miniface", command=s.instalar); s.ok.pack(side="left"); ttk.Button(b, text="Cerrar", command=s.cerrar).pack(side="right", padx=(6, 0)); s.t = ttk.Label(de, text="", wraplength=300); s.t.pack(fill="x", pady=(6, 0))
        s.bind("<Escape>", lambda e: s.cerrar()); s.bind("<Control-v>", s.pegar); s.protocol("WM_DELETE_WINDOW", s.cerrar); s.cambio(); s.hoy()

    def _vacia(s): s.im["vacia"] = tk.PhotoImage(master=s, width=112, height=112); return s.im["vacia"]
    def cerrar(s): s.p.guardar(); s.destroy(); s.app.p is s.p and s.app.pedir_mini()

    def cambio(s):
        """Otra foto u otro origen: cada uno se acuerda de como se acomodo."""
        d = s.p.d
        if s.de.get() == "imagen" and not d["mini_imagen"]: s.de.set(d["mini"]); return s.elegir()
        d["mini"] = s.de.get(); d["mini_foto"] = s.foto.get(); s.p.guardar(); a = s.p.miniface()["mini_ajuste"]; s.quieto = True; s.zoom.set((a.get("zoom") or 1) * 100 - 100); s.luz.set(a.get("luz") or 0); s.ropa.set(a.get("ropa") is not False); s.quieto = False; s.b_ropa.config(state="normal" if d["mini"] != "modelo" else "disabled"); s.ver()

    def retoco(s):
        if s.quieto: return
        z = s.zoom.get(); s.p.ajustar_mini(zoom=None if abs(z) < 1 else round(1 + z / 100, 3), luz=round(s.luz.get()), ropa=None if s.ropa.get() else False); s.ver()

    def a_cero(s): s.p.ajustar_mini(x=0, y=0, zoom=None, luz=0, ropa=None); s.cambio()

    def mover(s, e):
        a = s.p.miniface()["mini_ajuste"]; z = a.get("zoom") or 1; n = {k: round(max(-1, min(1, (a.get(k) or 0) + d / s.LADO / z)), 4) for k, d in (("x", e.x - s.xy[0]), ("y", e.y - s.xy[1]))}; s.xy = (e.x, e.y); s.p.ajustar_mini(**n); s.ver()

    def elegir(s):
        a = filedialog.askopenfilename(parent=s, title="Elegí la imagen", initialdir=getattr(s.app, "ultima_carpeta", os.path.expanduser("~")), filetypes=[("Imágenes", "*.png *.webp *.jpg *.jpeg *.heic *.avif *.PNG *.JPG"), ("Todo", "*")])
        if a: s.app.ultima_carpeta = os.path.dirname(a); s.usar(a)

    def pegar(s, e=None):
        a = s.app.pegada(); s.usar(a) if a else s.t.config(text="No hay ninguna imagen copiada."); return "break"

    def usar(s, a): s.p.imagen_mini(a); s.de.set("imagen"); s.cambio()

    def ver(s):
        """Un pedido por vez: mientras se arrastra solo importa el ultimo."""
        if s.pide: s.falta = True; return
        m = s.p.miniface(); d = s.app.datos_vista() if s.app.hay else dict(sliders={}, tirones=[]); s.pide = True; s.app.motor.pedir("mini", s.llego, lado=s.LADO, de=m["mini_de"], archivo=m["mini_foto"], espejada=m["mini_espejada"], ajuste=m["mini_ajuste"], sliders=d["sliders"], tirones=d["tirones"])

    def llego(s, r, datos):
        if not s.winfo_exists(): return
        s.pide = False; s.cv.delete("all"); s.t.config(text=r.get("error", ""))
        if not r.get("error"): s.im["nueva"] = tk.PhotoImage(master=s, data=b"P6 %d %d 255\n" % (r["w"], r["h"]) + datos); s.cv.create_image(0, 0, image=s.im["nueva"], anchor="nw")
        s.ok.config(state="disabled" if r.get("error") else "normal"); s.b_ropa.config(state="disabled" if r.get("recortada") or s.p.d["mini"] == "modelo" else "normal")
        if s.falta: s.falta = False; s.ver()

    def hoy(s):
        i = s.p.d["id"]
        if i: s.t_hoy.config(text="Buscando..."); s.app.aparte("mini_actual", s.llego_hoy, id=i, lado=112)

    def llego_hoy(s, r, datos):
        if not s.winfo_exists(): return
        if r.get("error") or not r["w"]: s.l_hoy.config(image=s._vacia()); return s.t_hoy.config(text=r.get("error") or "Ese jugador no tiene miniface.")
        s.im["hoy"] = tk.PhotoImage(master=s, data=b"P6 %d %d 255\n" % (r["w"], r["h"]) + datos); s.l_hoy.config(image=s.im["hoy"]); s.t_hoy.config(text={"instalada": "La que instalaste.", "la que trae el juego": "La que trae el juego."}.get(r["de"]) or f"Del mod “{r['de']}”.")

    def instalar(s):
        if s.app.instalar("mini"): s.app.motor.pedir("mini_actual", s.llego_hoy, id=s.p.d["id"], lado=112)


# ---------- primera vez ----------
class Asistente(tk.Toplevel):
    """Encontrar el juego y sacarle lo que hace falta. Al terminar llama a luego()."""
    def __init__(s, app, luego):
        super().__init__(app); s.app = app; s.luego = luego; s.title("Buscar el juego"); s.transient(app); s.resizable(False, False); s.protocol("WM_DELETE_WINDOW", s.cerrar); s.trabajo = None; f = ttk.Frame(s, padding=14); f.pack(); s.t = ttk.Label(f, text="Buscando PES 2021 o Football Life en esta computadora...", wraplength=460, justify="left"); s.t.pack(anchor="w"); s.l = tk.Listbox(f, width=64, height=4, exportselection=False); s.l.pack(pady=8, fill="x"); s.barra = ttk.Progressbar(f, maximum=1.); s.barra.pack(fill="x"); s.av = ttk.Label(f, text=""); s.av.pack(anchor="w"); b = ttk.Frame(f); b.pack(fill="x", pady=(10, 0)); ttk.Button(b, text="Buscar la carpeta a mano...", command=s.a_mano).pack(side="left"); ttk.Button(b, text="Más tarde", command=s.cerrar).pack(side="right"); s.ok = ttk.Button(b, text="Continuar", command=s.seguir, state="disabled"); s.ok.pack(side="right", padx=4); s.carpetas = []; s.wm_geometry(f"+{app.winfo_rootx() + 260}+{app.winfo_rooty() + 160}")
        def f_():
            try: r = juego.buscar()
            except Exception: r = []
            app.eventos.put((s.encontrados, r))
        threading.Thread(target=f_, daemon=True).start()

    def encontrados(s, r):
        a = ajustes.leer()["juego"]; r = ([a] if a and os.path.isdir(a) and a not in r else []) + r
        for c in r: c not in s.carpetas and (s.carpetas.append(c), s.l.insert("end", c))
        if s.carpetas: s.l.selection_clear(0, "end"); s.l.selection_set(len(s.carpetas) - 1 if r and r[0] == s.carpetas[-1] else 0); s.ok.config(state="normal"); s.t.config(text="¿Es este el juego donde querés poner las caras?")
        else: s.t.config(text="No lo encontré solo. Buscá a mano la carpeta que tiene FL_2027.exe (o el .exe de tu versión).")

    def a_mano(s):
        l = s.app.elegir_archivos(True)
        if l: s.carpetas, x = [], l[0]; s.l.delete(0, "end"); s.encontrados([x])

    def seguir(s):
        c = s.l.curselection()
        if not c: return
        falta = juego.elegir(s.carpetas[c[0]])
        if falta == "sider":
            s.t.config(text="Ese juego no tiene Sider adentro. Elegí la carpeta donde está sider.ini (Football Life lo trae; en PES 2021 se instala aparte)."); l = s.app.elegir_archivos(True)
            if not l or not os.path.isfile(os.path.join(l[0], "sider.ini")): return s.av.config(text="Ahí no hay ningún sider.ini.")
            ajustes.cambiar(sider=l[0])
        s.ok.config(state="disabled"); s.t.config(text="Preparando la app con tu juego. Es solo esta vez y tarda menos de un minuto."); s.trabajo = subprocess.Popen([sys.executable, "-m", "motor.juego"], cwd=ajustes.RAIZ, stdout=subprocess.PIPE, stderr=open(os.path.join(ajustes.CASA, "motor.log"), "a"), text=True)

        def leer(p):
            for l in p.stdout:
                try: s.app.eventos.put((s.avance, json.loads(l)))
                except ValueError: pass
        threading.Thread(target=leer, args=(s.trabajo,), daemon=True).start()

    def avance(s, d):
        if not s.winfo_exists(): return
        s.av.config(text=d["texto"]); s.barra.config(value=d.get("avance") or 0)
        if d.get("error"): s.ok.config(state="normal"); s.t.config(text="No se pudo preparar. Fijate que sea la carpeta correcta y probá de nuevo.")
        elif d.get("fin"): s.destroy(); s.luego()

    def cerrar(s): s.trabajo and s.trabajo.poll() is None and s.trabajo.terminate(); s.destroy(); s.app.estado("Falta elegir la carpeta del juego: menú Juego.")


class BajarMotor(tk.Toplevel):
    """Baja el motor de detalle. Se puede cerrar y seguir otro dia: lo que ya bajo no se pierde."""
    TEXTO = ("El motor de detalle (HRN) mira las fotos y arma la cara de adentro en 3D: ojos, nariz, boca y mejillas. La app la limpia y la une con la cabeza del juego.\n\n"
             "Lo hicieron Biwen Lei y otros, de Alibaba. No viene con la app: se baja de las páginas de sus autores, una sola vez. Son 1 GB de descarga y 2 GB en el disco. Anda con el procesador, no hace falta placa de video.\n\n"
             "Usa el Basel Face Model, que es solo para uso personal y de investigación. Si vas a cobrar por las caras, no lo uses.")

    def __init__(s, app):
        super().__init__(app); s.app = app; s.title("Motor de detalle"); s.transient(app); s.resizable(False, False); s.protocol("WM_DELETE_WINDOW", s.cerrar); s.trabajo = None; f = ttk.Frame(s, padding=14); f.pack(); ttk.Label(f, text=s.TEXTO, wraplength=460, justify="left").pack(anchor="w")
        s.barra = ttk.Progressbar(f, maximum=1.); s.barra.pack(fill="x", pady=(12, 4)); s.av = ttk.Label(f, text="", wraplength=460, justify="left"); s.av.pack(anchor="w"); b = ttk.Frame(f); b.pack(fill="x", pady=(10, 0)); s.ok = ttk.Button(b, text="Bajar", command=s.bajar); s.ok.pack(side="right"); ttk.Button(b, text="Cerrar", command=s.cerrar).pack(side="right", padx=6)

    def bajar(s):
        s.ok.config(state="disabled"); s.av.config(text="Empezando..."); s.trabajo = subprocess.Popen([sys.executable, "-m", "motor.detalle", "instalar"], cwd=ajustes.RAIZ, stdout=subprocess.PIPE, stderr=open(os.path.join(ajustes.CASA, "motor.log"), "a"), text=True)

        def leer(p):
            for l in p.stdout:
                try: s.app.eventos.put((s.avance, json.loads(l)))
                except ValueError: pass
            p.wait() and s.app.eventos.put((s.avance, dict(corte=True)))
        threading.Thread(target=leer, args=(s.trabajo,), daemon=True).start()

    def avance(s, d):
        if not s.winfo_exists(): return
        if d.get("fin"): s.trabajo = None; s.app.con_motor.set(True); s.app.guardar_opciones(); s.app.estado("Motor de detalle listo. Tocá “Armar cara” para usarlo."); return s.destroy()
        if d.get("error") or d.get("corte"): s.ok.config(state="normal", text="Probar de nuevo"); s.av.config(text=d["error"]) if d.get("error") else s.av.cget("text").startswith("No") or s.av.config(text="Se cortó. Probá de nuevo: sigue desde donde quedó."); return
        s.av.config(text=d["texto"]); s.barra.config(value=d["avance"])

    def cerrar(s): s.trabajo and s.trabajo.poll() is None and s.trabajo.terminate(); s.destroy()
