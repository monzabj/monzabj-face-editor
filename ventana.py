#!/usr/bin/env python3
"""Monzabj Face Editor: arma la cara de una persona para PES 2021 y Football Life a partir de fotos o un video.
Esta es la ventana principal; el trabajo esta en motor/ y las ventanas secundarias en dialogos.py."""
import copy, json, os, queue, shutil, subprocess, sys, threading, time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

RAIZ = os.path.dirname(os.path.abspath(__file__)); os.chdir(RAIZ); sys.path.insert(0, RAIZ)
import actualizar
from dialogos import PARTES, Asistente, Ayuda, BajarMotor, EditarMini, ElegirBase, ElegirCorte, InstalarArchivo, elegir, imagen, preguntar, rueda
from motor import ajustes, juego
from motor.jugadores import Lista, armar_indice
from motor.proyecto import FOTOS, VIDEOS, Proyecto

NOMBRE = "Monzabj Face Editor"
QUE = (("todo", "Cara y miniface"), ("cara", "Solo la cara"), ("mini", "Solo la miniface"))


def abrir_afuera(ruta):
    """Abre un archivo, carpeta o pagina con el programa del sistema."""
    os.startfile(ruta) if os.name == "nt" else subprocess.Popen(["xdg-open", ruta], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _portapapeles(w):
    """(archivos copiados, imagen copiada en png). Prueba con Wayland, con X11 y con lo que ve Tk."""
    from urllib.parse import unquote, urlparse
    def corre(*c):
        try: r = subprocess.run(c, capture_output=True, timeout=4); return r.stdout if r.returncode == 0 else b""
        except (OSError, subprocess.TimeoutExpired): return b""
    if shutil.which("wl-paste") and os.environ.get("WAYLAND_DISPLAY"): tipos = corre("wl-paste", "-l").decode(errors="replace"); dar = lambda t: corre("wl-paste", "-n", "-t", t)
    elif shutil.which("xclip"): tipos = corre("xclip", "-selection", "clipboard", "-o", "-t", "TARGETS").decode(errors="replace"); dar = lambda t: corre("xclip", "-selection", "clipboard", "-o", "-t", t)
    else:
        def dar(t):
            try: x = w.clipboard_get(type=t)
            except tk.TclError: return b""
            return bytes(int(h, 16) & 255 for h in x.split()) if t == "image/png" and x.startswith("0x") else x.encode("utf8", "surrogateescape")
        try: tipos = w.clipboard_get(type="TARGETS")
        except tk.TclError: tipos = ""
    if "text/uri-list" in tipos: return [p for l in dar("text/uri-list").decode(errors="replace").splitlines() if l.startswith("file:") and os.path.exists(p := unquote(urlparse(l.strip()).path))], None
    if "image/png" in tipos: b = dar("image/png"); return [], b if b[:4] == b"\x89PNG" else None
    return [], None


class Motor(threading.Thread):
    """Habla con motor/servidor.py en otro hilo. Las vistas atrasadas se saltean: solo importa la ultima."""
    def __init__(s, avisar):
        super().__init__(daemon=True); s.avisar = avisar; s.cola = queue.Queue(); s.vista = None; s.candado = threading.Lock(); s.p = None; s.start()

    def pedir(s, orden, luego=None, **d):
        if orden == "vista":
            with s.candado: ya = s.vista is not None; s.vista = (d, luego)
            if not ya: s.cola.put(("vista", None, None))
        else: s.cola.put((orden, d, luego))

    def run(s):
        while True:
            orden, d, luego = s.cola.get()
            if orden == "salir": break
            if orden == "vista":
                with s.candado: d, luego = s.vista; s.vista = None
            try: r, datos = s._mandar(dict(d, orden=orden))
            except Exception as e: s.p = None; r, datos = dict(error=f"El motor se cerró ({e}). Probá de nuevo."), b""
            if luego: s.avisar(luego, r, datos)
        if s.p: s.p.stdin.close()

    def _mandar(s, d):
        if s.p is None or s.p.poll() is not None: s.p = subprocess.Popen([sys.executable, "-m", "motor.servidor"], cwd=RAIZ, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.join(ajustes.CASA, "motor.log"), "a"))
        s.p.stdin.write((json.dumps(d) + "\n").encode()); s.p.stdin.flush(); l = s.p.stdout.readline()
        if not l: raise RuntimeError("mirá motor.log")
        r = json.loads(l); n = r.pop("bytes", 0); return r, s.p.stdout.read(n) if n else b""


def _castellano(w):
    """Los botones de los avisos (Si, No, Aceptar) en castellano, tenga el sistema el idioma que tenga."""
    try: w.tk.eval("package require msgcat; ::msgcat::mclocale es; ::msgcat::mcload [file join $::tk_library msgs]")
    except tk.TclError: return
    for a, b in (("&Yes", "&Sí"), ("&No", "&No"), ("&OK", "&Aceptar"), ("&Cancel", "&Cancelar"), ("Yes", "Sí"), ("OK", "Aceptar"), ("Cancel", "Cancelar")): w.tk.call("namespace", "eval", "::tk", f"::msgcat::mcset es {{{a}}} {{{b}}}")


class App(tk.Tk):
    def __init__(s):
        super().__init__(className="monzabj-face-editor"); _castellano(s); s.title(NOMBRE); s.geometry("1440x860"); s.minsize(1240, 700); s.protocol("WM_DELETE_WINDOW", s.cerrar)
        ttk.Style(s).theme_use("clam"); s.eventos = queue.Queue(); s.p = None; s.trabajo = None; s.hay = False; s.deshacer_, s.rehacer_ = [], []; s.vista = dict(giro=0, cabeceo=0, zoom=1., corrido=[0, 0]); s.linea = None; s.im = {}; s.t_guardar = None; s.cargando = False; s.lista = None; s.fotos_modelo = []; s.busqueda = []
        os.makedirs(ajustes.PROYECTOS, exist_ok=True); s.icono(); s.motor = Motor(lambda *a: s.eventos.put(a)); s.menus(); s.armar_ventana(); s.after(30, s.atender)
        t = Proyecto.todos(); s.refrescar_personas()
        if t: s.abrir(t[0])
        else: s.estado("Empezá con “Nueva persona”.")
        if juego.listo(): s.after(300, lambda: Asistente(s, s.juego_listo))
        else: threading.Thread(target=s.cargar_lista, daemon=True).start()
        if actualizar.toca_buscar(): threading.Thread(target=s.buscar_version, daemon=True).start()

    def icono(s):
        f = os.path.join(RAIZ, "icono.png")
        if os.path.exists(f): s.im["icono"] = tk.PhotoImage(file=f); s.iconphoto(True, s.im["icono"])

    def juego_listo(s):
        """Ya se sabe donde esta el juego y se le saco lo que hacia falta."""
        s.estado("Listo. " + (f"{len(juego.ids_con_cara())} cabezas y cortes para usar.")); threading.Thread(target=s.cargar_lista, daemon=True).start(); s.p and s.pedir_abrir()

    # ---------- version nueva ----------
    def buscar_version(s, avisar=False):
        v = actualizar.hay_nueva(); ajustes.cambiar(ultima_busqueda=time.time())
        if v: s.eventos.put((s.hay_version, v))
        elif avisar: s.eventos.put((lambda: messagebox.showinfo("Actualizar", f"Tenés la última versión ({ajustes.version()})."),))

    def hay_version(s, v): s.b_version.config(text=f"Actualizar a la {v}", command=lambda: s.actualizar(v)); s.b_version.pack(side="right", padx=8)

    def actualizar(s, v):
        if s.trabajo: return messagebox.showinfo("Actualizar", "Esperá a que termine de armar la cara.")
        if not actualizar.instalada(): return abrir_afuera(actualizar.PAGINA + "/releases/latest")
        if not messagebox.askokcancel("Actualizar", f"Se baja la versión {v} y se vuelve a abrir la app.\nTus personas y respaldos no se tocan."): return
        s.guardar(); s.b_version.config(state="disabled")

        def f():
            e = actualizar.actualizar(lambda t: s.eventos.put((s.estado, t))); s.eventos.put((s.actualizada, e))
        threading.Thread(target=f, daemon=True).start()

    def actualizada(s, error):
        s.b_version.config(state="normal")
        if error: s.estado(""); return messagebox.showerror("Actualizar", f"No se pudo actualizar y todo quedó como estaba.\n\n{error}")
        s.guardar(); s.motor.pedir("salir"); s.destroy(); actualizar.reabrir()

    # ---------- ventana ----------
    def menus(s):
        m = tk.Menu(s); a = tk.Menu(m, tearoff=0); m.add_cascade(label="Archivo", menu=a)
        a.add_command(label="Nueva persona...", accelerator="Ctrl+N", command=s.nueva); a.add_command(label="Agregar fotos o videos...", accelerator="Ctrl+O", command=s.agregar); a.add_command(label="Agregar una carpeta...", command=s.agregar_carpeta); a.add_command(label="Pegar fotos copiadas", accelerator="Ctrl+V", command=s.pegar); a.add_separator(); a.add_command(label="Compartir esta cara...", command=s.compartir); a.add_separator(); a.add_command(label="Guardar captura de la vista...", command=s.captura); a.add_command(label="Abrir la carpeta de esta persona", command=lambda: s.p and abrir_afuera(s.p.carpeta)); a.add_command(label="Borrar esta persona...", command=s.borrar); a.add_separator(); a.add_command(label="Salir", accelerator="Ctrl+Q", command=s.cerrar)
        e = tk.Menu(m, tearoff=0); m.add_cascade(label="Editar", menu=e); e.add_command(label="Deshacer", accelerator="Ctrl+Z", command=s.deshacer); e.add_command(label="Rehacer", accelerator="Ctrl+Y", command=s.rehacer); e.add_separator(); e.add_command(label="Sliders a cero", command=s.a_cero); e.add_command(label="Sacar los puntos corridos a mano", command=s.sin_tirones); e.add_separator(); e.add_command(label="Duplicar esta versión...", command=s.duplicar_version); e.add_command(label="Borrar esta versión", command=s.borrar_version)
        j = tk.Menu(m, tearoff=0); m.add_cascade(label="Juego", menu=j); j.add_command(label="Instalar en el juego", command=s.instalar); j.add_command(label="Instalar solo la cara", command=lambda: s.instalar("cara")); j.add_command(label="Instalar solo la miniface", command=lambda: s.instalar("mini")); j.add_command(label="Editar la miniface...", command=s.editar_mini); j.add_separator(); j.add_command(label="Volver a la anterior...", command=s.restaurar); j.add_command(label="Instalar una cara que me pasaron...", command=s.instalar_archivo); j.add_command(label="Instalar de nuevo todas las personas...", command=s.instalar_todas); j.add_separator(); j.add_command(label="Carpeta del juego...", command=s.carpeta_juego); j.add_command(label="Releer la lista de jugadores", command=s.releer); j.add_command(label="Ponerle un apodo a este ID...", command=s.apodo)
        h = tk.Menu(m, tearoff=0); m.add_cascade(label="Ayuda", menu=h); h.add_command(label="Qué fotos sacar", command=lambda: messagebox.showinfo("Qué fotos sacar", FOTOS_AYUDA)); h.add_command(label="Atajos", command=lambda: messagebox.showinfo("Atajos", ATAJOS)); h.add_separator(); h.add_command(label="Buscar versión nueva", command=lambda: threading.Thread(target=s.buscar_version, args=(True,), daemon=True).start()); h.add_command(label="Página de la app", command=lambda: abrir_afuera(actualizar.PAGINA)); h.add_command(label="Avisar de un problema...", command=s.problema); h.add_separator(); h.add_command(label="Acerca de", command=lambda: messagebox.showinfo(NOMBRE, f"{NOMBRE} {ajustes.version()}\n\nCaras para PES 2021 y Football Life con fotos o un video.\n{actualizar.PAGINA}")); s.config(menu=m)
        for c in ("TEntry", "TCombobox", "TSpinbox"): s.bind_class(c, "<Control-a>", lambda e: (e.widget.select_range(0, "end"), e.widget.icursor("end"), "break")[-1])
        for t, f in (("<Control-n>", s.nueva), ("<Control-o>", s.agregar), ("<Control-q>", s.cerrar), ("<Control-v>", s.pegar), ("<Control-d>", s.duplicar_version), ("<Control-z>", s.deshacer), ("<Control-y>", s.rehacer), ("<Control-Shift-Z>", s.rehacer)): s.bind(t, lambda e, f=f: f())

    def armar_ventana(s):
        ar = ttk.Frame(s, padding=(8, 6)); ar.pack(fill="x"); ttk.Label(ar, text="Persona:").pack(side="left"); s.persona = ttk.Combobox(ar, state="readonly", width=22); s.persona.pack(side="left", padx=4); s.persona.bind("<<ComboboxSelected>>", lambda e: s.abrir(s.rutas[s.persona.current()])); ttk.Button(ar, text="Nueva...", command=s.nueva).pack(side="left"); ttk.Label(ar, text="  Versión:").pack(side="left"); s.version = ttk.Combobox(ar, state="readonly", width=15); s.version.pack(side="left", padx=4); s.version.bind("<<ComboboxSelected>>", lambda e: s.cambiar_version(s.version.get())); w = ttk.Button(ar, text="Duplicar...", command=s.duplicar_version); w.pack(side="left"); Ayuda(w, "Hace otra versión de esta persona para probar otro pelo u otros retoques sin perder la que tenés. Abajo se pueden mirar las dos juntas.")
        ttk.Separator(ar, orient="vertical").pack(side="left", fill="y", padx=12); ttk.Label(ar, text="Reemplaza a:").pack(side="left"); s.buscar = tk.StringVar(); s.e_buscar = ttk.Entry(ar, textvariable=s.buscar, width=30); s.e_buscar.pack(side="left", padx=4); Ayuda(s.e_buscar, "Escribí nombre, apellido, equipo o ID del jugador."); s.jugador = ttk.Label(ar, text=""); s.jugador.pack(side="left", padx=8)
        s.buscar.trace_add("write", lambda *a: s.buscar_jugador()); s.e_buscar.bind("<Return>", lambda e: s.elegir_jugador(0)); s.e_buscar.bind("<Down>", lambda e: s.l_buscar.focus_set() or s.l_buscar.selection_set(0) if s.v_buscar else None); s.e_buscar.bind("<Escape>", lambda e: s.cerrar_busqueda()); s.e_buscar.bind("<FocusOut>", lambda e: s.after(150, s.cerrar_si_afuera)); s.v_buscar = None
        pie = ttk.Frame(s, padding=(8, 3)); pie.pack(fill="x", side="bottom"); s.l_estado = ttk.Label(pie, text=""); s.l_estado.pack(side="left"); s.l_medida = ttk.Label(pie, text=""); s.l_medida.pack(side="right"); s.b_version = ttk.Button(pie)
        cu = ttk.Panedwindow(s, orient="horizontal"); cu.pack(fill="both", expand=True, padx=6); iz, ce, de = ttk.Frame(cu, width=300), ttk.Frame(cu), ttk.Frame(cu, width=310); cu.add(iz, weight=0); cu.add(ce, weight=1); cu.add(de, weight=0); s.col_fotos(iz); s.col_vista(ce); s.col_sliders(de)

    def col_fotos(s, c):
        f = ttk.LabelFrame(c, text="Fotos y videos", padding=5); fotos = f; b = ttk.Frame(f); b.pack(fill="x", side="bottom", pady=(4, 0)); ttk.Button(b, text="Agregar...", command=s.agregar).pack(side="left"); ttk.Button(b, text="Sacar", command=s.sacar).pack(side="left", padx=4); s.espejada = tk.BooleanVar(); q = ttk.Checkbutton(b, text="Es de espejo", variable=s.espejada, command=s.cambiar_espejo); q.pack(side="left", padx=4); Ayuda(q, "Marcala si la foto está sacada a un espejo (los textos salen al revés).")
        t = ttk.Treeview(f, columns=("usar", "angulo", "nota"), selectmode="extended", height=4); s.tabla = t; t.heading("#0", text="Archivo"); t.heading("usar", text="Usar"); t.heading("angulo", text="Ángulo"); t.heading("nota", text=""); t.column("#0", width=104, stretch=True); t.column("usar", width=46, anchor="center", stretch=False); t.column("angulo", width=70, anchor="center", stretch=False); t.column("nota", width=74, stretch=False); y = ttk.Scrollbar(f, command=t.yview); t.config(yscrollcommand=y.set); y.pack(side="right", fill="y"); t.pack(fill="both", expand=True); t.bind("<<TreeviewSelect>>", lambda e: s.foto_elegida()); t.bind("<ButtonRelease-1>", s.clic_tabla); t.bind("<Delete>", lambda e: s.sacar()); t.bind("<Double-1>", lambda e: s.ver_archivo())
        a = ttk.LabelFrame(c, text="Armar la cara", padding=6); armar = a; s.esfuerzo = tk.StringVar(value="normal")
        for v, n, h in (("rapido", "Rápido (1 minuto)", "Para ver si las fotos sirven."), ("normal", "Normal (1 a 3 minutos)", "Lo recomendado. Con un video dando la vuelta tarda más. Compara el resultado con las fotos y corrige."), ("fondo", "A fondo (1 a 10 minutos)", "Usa más fotos y además sigue cada detalle de la piel de una foto a otra para medir profundidad."), ("noche", "Toda la noche, hasta las", "Como A fondo pero con todas las fotos y todos los cuadros de los videos, y sigue corrigiendo hasta que no mejora más o llega la hora. La diferencia con A fondo suele ser chica.")):
            r = ttk.Frame(a); r.pack(fill="x"); w = ttk.Radiobutton(r, text=n, value=v, variable=s.esfuerzo, command=s.guardar_opciones); w.pack(side="left"); Ayuda(w, h)
            if v == "noche": s.hasta = ttk.Spinbox(r, values=[f"{i:02d}:{j:02d}" for i in range(24) for j in (0, 30)], width=6, wrap=True, command=s.guardar_opciones); s.hasta.pack(side="left"); s.hasta.bind("<FocusOut>", lambda e: s.guardar_opciones())
        r = ttk.Frame(a); r.pack(fill="x", pady=(6, 0)); ttk.Label(r, text="Barba:").pack(side="left"); s.barba = ttk.Combobox(r, values=["Detectar sola", "Sí", "No"], state="readonly", width=12); s.barba.pack(side="left", padx=4); s.barba.bind("<<ComboboxSelected>>", lambda e: s.guardar_opciones())
        s.con_motor = tk.BooleanVar(); w = ttk.Checkbutton(r, text="Motor de detalle", variable=s.con_motor, command=s.cambio_motor); w.pack(side="left", padx=(4, 0)); Ayuda(w, "Un programa aparte que arma la cara de adentro en 3D a partir de las fotos. Se parece mucho más. Suma un minuto o dos y se baja una sola vez (1 GB).")
        r = ttk.Frame(a); r.pack(fill="x", pady=(6, 0)); s.b_armar = ttk.Button(r, text="Armar cara", command=s.armar); s.b_armar.pack(side="left"); s.b_parar = ttk.Button(r, text="Parar", command=s.parar, state="disabled"); s.b_parar.pack(side="left", padx=4); Ayuda(s.b_parar, "Termina con lo mejor que tenga hasta ahora."); s.barra = ttk.Progressbar(a, maximum=1.); s.barra.pack(fill="x", pady=(6, 0)); s.l_avance = ttk.Label(a, text="", wraplength=280); s.l_avance.pack(fill="x")
        a = ttk.LabelFrame(c, text="Pelo", padding=6); r = ttk.Frame(a); r.pack(fill="x"); w = ttk.Label(r, text="Cabeza de:"); w.pack(side="left"); Ayuda(w, "El cráneo, las orejas y el cuello salen de un jugador del juego."); s.l_base = ttk.Label(r, text="", width=16); s.l_base.pack(side="left", padx=4); ttk.Button(r, text="Elegir...", command=s.elegir_base).pack(side="right")
        s.pelo_modo = tk.StringVar(value="base"); ttk.Radiobutton(a, text="Con el corte de ese jugador", value="base", variable=s.pelo_modo, command=s.cambio_pelo).pack(anchor="w", pady=(4, 0)); w = ttk.Radiobutton(a, text="Corte armado por partes:", value="partes", variable=s.pelo_modo, command=s.cambio_pelo); w.pack(anchor="w"); Ayuda(w, "Cada parte sale de un jugador distinto. Lo de arriba cae encima de los costados para que no se note la unión.")
        g = ttk.Frame(a); g.pack(fill="x", padx=(18, 0)); g.columnconfigure(1, weight=1); s.partes = {}
        for i, (z, n) in enumerate(PARTES):
            ttk.Label(g, text=n).grid(row=i, column=0, sticky="w"); w = ttk.Combobox(g, width=15); w.grid(row=i, column=1, sticky="ew", padx=4, pady=1); s.partes[z] = w; w.bind("<<ComboboxSelected>>", lambda e, z=z: s.cambio_parte(z)); w.bind("<Return>", lambda e, z=z: s.cambio_parte(z)); ttk.Button(g, text="Ver...", width=5, command=lambda z=z: s.p and ElegirBase(s, z)).grid(row=i, column=2)
        s.retoque = {}
        for i, (k, n, tope, h) in enumerate((("flequillo", "Flequillo", 25, "Más corto o más largo sobre la frente, en milímetros."), ("volumen", "Volumen", 50, "Más bajo o más alto arriba, en por ciento."))):
            w = ttk.Label(g, text=n); w.grid(row=3 + i, column=0, sticky="w"); Ayuda(w, h); v = tk.DoubleVar(); s.retoque[k] = v; e = ttk.Scale(g, from_=-tope, to=tope, variable=v); e.grid(row=3 + i, column=1, sticky="ew", padx=4, pady=1); t = ttk.Label(g, text="0", width=4, anchor="e"); t.grid(row=3 + i, column=2); v.trace_add("write", lambda *_, v=v, t=t: t.config(text=f"{v.get():.0f}")); e.bind("<ButtonRelease-1>", lambda e: s.cambio_retoque()); e.bind("<Double-Button-1>", lambda e, v=v: (v.set(0), s.cambio_retoque()))
        r = ttk.Frame(a); r.pack(fill="x", pady=(4, 0)); w = ttk.Button(r, text="Elegir el corte mirando...", command=s.elegir_corte); w.pack(side="left"); Ayuda(w, "Muestra varios cortes puestos en esta cara, al lado de la foto, para elegir el que más se parece o combinar partes de varios."); w = ttk.Button(r, text="Automático", command=s.buscar_pelo); w.pack(side="left", padx=4); Ayuda(w, "Pone la mejor combinación que encontró la app comparando con las fotos o el video.")
        s.sin_barba = tk.BooleanVar(value=True); ttk.Checkbutton(a, text="Sacarle la chivita al jugador base", variable=s.sin_barba, command=s.guardar_opciones).pack(anchor="w", pady=(4, 0))
        for x in (a, armar): x.pack(fill="x", side="bottom", pady=(6, 0))      # si la ventana es baja, se achica la lista y no los botones
        fotos.pack(fill="both", expand=True)

    def col_vista(s, c):
        b = ttk.Frame(c, padding=(4, 0)); b.pack(fill="x"); s.modo = tk.StringVar(value="foto"); ttk.Radiobutton(b, text="Comparar con foto", value="foto", variable=s.modo, command=s.ver).pack(side="left"); ttk.Button(b, text="◀", width=2, command=lambda: s.pasar_foto(-1)).pack(side="left"); s.foto = ttk.Combobox(b, state="readonly", width=24); s.foto.pack(side="left"); s.foto.bind("<<ComboboxSelected>>", lambda e: (s.modo.set("foto"), s.ver())); ttk.Button(b, text="▶", width=2, command=lambda: s.pasar_foto(1)).pack(side="left"); s.otra = ttk.Combobox(b, state="readonly", width=13); s.otra.pack(side="right"); s.otra.bind("<<ComboboxSelected>>", lambda e: (s.modo.set("contra"), s.ver())); w = ttk.Radiobutton(b, text="Con otra versión", value="contra", variable=s.modo, command=s.comparar_version); w.pack(side="right", padx=4); Ayuda(w, "Dos versiones de la misma persona, una al lado de la otra. Se giran juntas."); b = ttk.Frame(c, padding=(4, 4, 4, 0)); b.pack(fill="x"); ttk.Radiobutton(b, text="Girar libre", value="libre", variable=s.modo, command=s.ver).pack(side="left")
        for n, g in (("Frente", 0), ("3/4 izq", -45), ("3/4 der", 45), ("Perfil izq", -90), ("Perfil der", 90)): ttk.Button(b, text=n, width=9, command=lambda g=g: s.poner_giro(g)).pack(side="left", padx=1)
        s.cv = tk.Canvas(c, bg="#525252", highlightthickness=0, cursor="crosshair"); s.cv.pack(fill="both", expand=True, padx=4, pady=4); s.cv.bind("<Configure>", lambda e: s.ver()); s.cv.bind("<ButtonPress-1>", s.raton_baja); s.cv.bind("<B1-Motion>", s.raton_mueve); s.cv.bind("<ButtonRelease-1>", s.raton_sube); s.cv.bind("<Motion>", s.raton_pasa); s.cv.bind("<Leave>", lambda e: s.cv.delete("mira")); s.cv.bind("<ButtonPress-3>", s.raton_baja); s.cv.bind("<B3-Motion>", s.mover_vista); s.cv.bind("<Double-Button-3>", lambda e: s.vista_normal()); rueda(s.cv, lambda n: s.acercar(1.12 ** n))
        b = ttk.Frame(c, padding=(4, 0)); b.pack(fill="x"); ttk.Label(b, text="Mouse:").pack(side="left"); s.herr = tk.StringVar(value="girar")
        for v, n, h in (("girar", "Girar", "Arrastrá para girar. Rueda: acercar. Botón derecho: mover."), ("punto", "Correr un punto", "Agarrá un punto del modelo y llevalo a donde tiene que ir. Mientras tanto la cruz te muestra el mismo lugar en la foto."), ("linea", "Línea", "Trazá una línea: aparece en el mismo lugar en la foto y en el modelo, para comparar. Un clic suelto la borra.")): w = ttk.Radiobutton(b, text=n, value=v, variable=s.herr, command=s.ver); w.pack(side="left", padx=(4, 0)); Ayuda(w, h)
        ttk.Label(b, text="  Zona:").pack(side="left"); s.radio = ttk.Combobox(b, values=["Chica", "Mediana", "Grande"], state="readonly", width=8); s.radio.current(1); s.radio.pack(side="left"); s.espejo = tk.BooleanVar(value=True); w = ttk.Checkbutton(b, text="De los dos lados", variable=s.espejo); w.pack(side="left", padx=6); Ayuda(w, "El mismo cambio en el otro lado de la cara."); b = ttk.Frame(c, padding=(4, 4)); b.pack(fill="x"); ttk.Label(b, text="Superponer la foto").pack(side="left"); s.mezcla = ttk.Scale(b, from_=0, to=1, length=150, command=lambda v: s.ver()); s.mezcla.pack(side="left", padx=6); s.contorno, s.con_pelo, s.liso = tk.BooleanVar(), tk.BooleanVar(value=True), tk.BooleanVar()
        for n, v, h in (("Contorno en la foto", s.contorno, "Dibuja en rojo, sobre la foto, el borde y los rasgos del modelo."), ("Pelo", s.con_pelo, "Mostrar el pelo."), ("Solo forma", s.liso, "Sin pintura, para ver el volumen.")): w = ttk.Checkbutton(b, text=n, variable=v, command=s.ver); w.pack(side="left", padx=6); Ayuda(w, h)

    def col_sliders(s, c):
        from motor_sliders import LISTA, PIEL      # solo los nombres, sin numpy
        mi = ttk.LabelFrame(c, text="Instalar", padding=6); mi.pack(fill="x", side="bottom", pady=(6, 0)); iz = ttk.Frame(mi); iz.pack(side="left", padx=(0, 8)); s.l_mini = tk.Label(iz, width=128, height=128, bg="#666", image=s._vacia(128), cursor="hand2"); s.l_mini.pack(); s.l_mini.bind("<Button-1>", lambda e: s.editar_mini()); ttk.Label(iz, text="Miniface").pack(); de = ttk.Frame(mi); de.pack(side="left", fill="both", expand=True)
        w = ttk.Button(de, text="Editar la miniface...", command=s.editar_mini); w.pack(fill="x"); Ayuda(w, "Elegir de dónde sale (una foto, el modelo 3D o una imagen tuya) y acomodarla. No hace falta tener la cara armada."); ttk.Label(de, text="Qué instalar:").pack(anchor="w", pady=(6, 0)); s.que = ttk.Combobox(de, state="readonly", width=17, values=[n for _, n in QUE]); s.que.pack(fill="x", pady=(0, 6)); s.que.bind("<<ComboboxSelected>>", lambda e: s.cambio_que()); Ayuda(s.que, "Lo que no elijas queda en el juego como está.")
        s.b_inst = ttk.Button(de, text="Instalar en el juego", command=s.instalar); s.b_inst.pack(fill="x", pady=(0, 2)); ttk.Button(de, text="Volver a la anterior...", command=s.restaurar).pack(fill="x")
        b = ttk.Frame(c); b.pack(fill="x", side="bottom", pady=(4, 0)); ttk.Button(b, text="Deshacer", command=s.deshacer).pack(side="left"); ttk.Button(b, text="Rehacer", command=s.rehacer).pack(side="left", padx=4); ttk.Button(b, text="Todo a cero", command=s.a_cero).pack(side="right"); s.sl = {}; grupos = {}
        for x in LISTA + PIEL: grupos.setdefault(x[1], []).append(x)
        ma = ttk.Frame(c); ma.pack(fill="both", expand=True); cv = tk.Canvas(ma, highlightthickness=0, width=300, bg=ttk.Style(s).lookup("TFrame", "background")); y = ttk.Scrollbar(ma, command=cv.yview); y.pack(side="right", fill="y"); cv.pack(side="left", fill="both", expand=True); cv.config(yscrollcommand=y.set); f = ttk.Frame(cv); cv.create_window(0, 0, window=f, anchor="nw", tags="f"); f.bind("<Configure>", lambda e: cv.config(scrollregion=cv.bbox("all"))); cv.bind("<Configure>", lambda e: cv.itemconfig("f", width=e.width))
        ma.bind("<Enter>", lambda e: (s.bind_all("<Button-4>", lambda e: s._rueda(e, cv, -2)), s.bind_all("<Button-5>", lambda e: s._rueda(e, cv, 2)), s.bind_all("<MouseWheel>", lambda e: s._rueda(e, cv, -2 if e.delta > 0 else 2))))
        for g, xs in grupos.items():
            q = ttk.LabelFrame(f, text=g, padding=(6, 2)); q.pack(fill="x", padx=2, pady=3); q.columnconfigure(1, weight=1)
            for i, (k, _, nombre, menos, mas, tope) in enumerate(xs):
                v = tk.DoubleVar(); s.sl[k] = v; w = ttk.Label(q, text=nombre); w.grid(row=i, column=0, sticky="w"); e = ttk.Scale(q, from_=-tope, to=tope, variable=v, command=lambda _, k=k: s.movio(k)); e.grid(row=i, column=1, sticky="ew", padx=4); n = ttk.Label(q, width=5, anchor="e"); n.grid(row=i, column=2); v.trace_add("write", lambda *a, v=v, n=n: n.config(text=f"{v.get():+.1f}" if abs(v.get()) > .05 else "0")); n.config(text="0")
                e.bind("<ButtonPress-1>", lambda e: s.marca()); e.bind("<ButtonRelease-1>", lambda e: s.guardar_luego()); e.bind("<Double-Button-1>", lambda e, k=k: s.cero(k)); w.bind("<Double-Button-1>", lambda e, k=k: (s.marca(), s.cero(k))); rueda(e, lambda n, k=k, t=tope: s.pasito(k, n * t / 40)); Ayuda(w, f"Izquierda: {menos}. Derecha: {mas}.\nDoble clic: vuelve a cero. Rueda: de a poquito.")

    def _vacia(s, n): s.im["vacia"] = tk.PhotoImage(width=n, height=n); return s.im["vacia"]

    def _rueda(s, e, cv, n):
        w = s.winfo_containing(e.x_root, e.y_root)
        if w and str(w).startswith(str(cv)) and not isinstance(w, ttk.Scale): cv.yview_scroll(n, "units")

    # ---------- avisos del motor ----------
    def atender(s):
        try:
            while True:
                f, *a = s.eventos.get_nowait()
                try: f(*a)
                except tk.TclError: pass
        except queue.Empty: pass
        s.after(15, s.atender)

    def estado(s, t): s.l_estado.config(text=t)

    def cargar_lista(s):
        try: l = Lista(); s.eventos.put((lambda: (setattr(s, "lista", l), s.p and s.mostrar_pelo(), s.p and s.sugeridos and [w.config(values=[s._con_nombre(i) for i in s.sugeridos.get(z, [])]) for z, w in s.partes.items()], s.mostrar_jugador()),))
        except Exception as e: s.eventos.put((lambda e=e: s.estado(f"No pude leer la lista de jugadores: {e}"),))

    # ---------- personas ----------
    def refrescar_personas(s): s.rutas = Proyecto.todos(); s.persona.config(values=[Proyecto(c).d["nombre"] for c in s.rutas])

    def nueva(s):
        n = preguntar(s, "Nueva persona", "Nombre:")
        if n: p = Proyecto.crear(n); s.refrescar_personas(); s.abrir(p.carpeta); s.agregar()

    def abrir(s, carpeta):
        s.guardar(); s.p = Proyecto(carpeta); s.deshacer_, s.rehacer_ = [], []; d = s.p.d; s.cargando = True
        s.sugeridos = {}; s.fleq = {}; [w.config(values=[]) for w in s.partes.values()]
        if carpeta in s.rutas: s.persona.current(s.rutas.index(carpeta))
        s.esfuerzo.set(d["esfuerzo"]); s.hasta.set(d["hasta"]); s.barba.current({"auto": 0, "si": 1, "no": 2}[d.get("barba", "auto")]); s.sin_barba.set(d["sin_barba"]); s.con_motor.set(d.get("motor", True) and s.motor_puesto()); s.buscar.set(""); s.poner_sliders(d["sliders"]); s.cargando = False; s.mostrar_versiones(); s.mostrar_base(); s.mostrar_jugador(); s.llenar_tabla(); s.l_avance.config(text=""); s.barra["value"] = 0; s.linea = None; s.pedir_abrir()

    def pedir_abrir(s): s.hay = False; s.cv.delete("all"); s.estado("Abriendo..."); s.motor.pedir("abrir", s.abierto, carpeta=s.p.carpeta)

    def abierto(s, r, _):
        if r.get("error"): return s.estado(r["error"])
        s.hay = r["hay"]; s.fotos_modelo = [f["archivo"] for f in r.get("fotos", [])]; s.foto.config(values=s.fotos_modelo); s.llenar_tabla()
        if not s.hay: s.im.pop("vista", None); s.cv.delete("all"); s.cv.create_text(s.cv.winfo_width() / 2, s.cv.winfo_height() / 2, fill="white", justify="center", text="La cara se armó con una versión anterior. Tocá “Armar cara” para rehacerla." if r.get("viejo") else "Agregá fotos y tocá “Armar cara”.\n\nLo ideal: 15 o más, de frente, de 3/4 y de perfil de los dos lados.\n\nPara cambiar solo la miniface alcanza con una."); s.estado(""); s.pedir_mini(); return
        s.foto.current(0); s.estado("Listo."); s.ver(); s.pedir_mini()
        if r.get("cortes"):
            s.poner_sugeridos(r)
            if s.p.d["pelo"]["modo"] == "partes" and not s.p.d["pelo"].get("arriba"): s.buscar_pelo()      # persona nueva: el corte se elige solo
        e = [x for x in r.get("espejadas") or [] if s._foto(x) and not s._foto(x)["espejada"] and x not in s.p.d.get("no_espejo", [])]
        if e: s.after(400, lambda p=s.p: s.p is p and s.preguntar_espejo(e))

    def preguntar_espejo(s, e):
        """La app se da cuenta de cuales estan sacadas a un espejo: las otras fotos no cierran si no se dan vuelta."""
        if messagebox.askyesno("Fotos de espejo", ("Esta foto parece sacada" if len(e) == 1 else "Estas fotos parecen sacadas") + " a un espejo:\n\n" + "\n".join(e[:8]) + "\n\n¿Las marco? Después conviene armar la cara de nuevo."): [s._foto(x).update(espejada=True) for x in e]; s.llenar_tabla(); s.estado("Marcadas. Tocá “Armar cara” para que las use bien.")
        else: s.p.d.setdefault("no_espejo", []).extend(e)
        s.p.guardar()

    # ---------- versiones ----------
    def _estado_version(s): return copy.deepcopy(dict(base=s.p.d["base"], pelo=s.p.d["pelo"], sliders=s.p.d["sliders"], tirones=s.p.d["tirones"]))

    def mostrar_versiones(s):
        v = s.p.d["versiones"]; a = s.p.d["version"]; o = [x for x in v if x != a]; s.version.config(values=list(v)); s.version.set(a); s.otra.config(values=o); s.otra.get() in o or s.otra.set(o[0] if o else "")

    def duplicar_version(s):
        if not s.p: return
        n = 2
        while f"{'Prueba'} {n}" in s.p.d["versiones"]: n += 1
        n = preguntar(s, "Duplicar la versión", "Nombre de la versión nueva (arranca igual a la que estás viendo):", f"Prueba {n}")
        if not n: return
        if n in s.p.d["versiones"]: return s.estado("Ya hay una versión con ese nombre.")
        s.guardar(); s.p.d["versiones"][n] = s._estado_version(); s.p.d["version"] = n; s.guardar(); s.mostrar_versiones(); s.estado(f"Estás en “{n}”. Lo que cambies no toca las otras versiones.")

    def cambiar_version(s, n):
        if not s.p or n not in s.p.d["versiones"]: return
        s.guardar(); antes = s.p.d["version"]; v = copy.deepcopy(s.p.d["versiones"][n]); s.p.d.update(version=n, **v); s.cargando = True; s.poner_sliders(v["sliders"]); s.cargando = False; s.deshacer_, s.rehacer_ = [], []; s.p.guardar(); s.mostrar_versiones(); s.mostrar_base(); s.cv.focus_set(); p = s.p
        if not s.hay: return
        s.otra.get() == n or s.otra.set(antes if s.modo.get() == "contra" else s.otra.get()); s.estado("Cambiando de versión...")

        def llego(r, _):
            if s.p is not p: return
            s.estado(r.get("error") or f"Versión “{n}”."); s.ver(); s.pedir_mini()
        s.motor.pedir("base", llego, id=v["base"], pelo=v["pelo"])

    def borrar_version(s):
        if not s.p: return
        n = s.p.d["version"]; o = [x for x in s.p.d["versiones"] if x != n]
        if not o: return messagebox.showinfo("Borrar la versión", "Es la única que hay.")
        if messagebox.askyesno("Borrar la versión", f"¿Borrar la versión “{n}”?"): s.cambiar_version(o[0]); s.p.d["versiones"].pop(n, None); s.p.guardar(); s.mostrar_versiones()

    def comparar_version(s):
        if not s.p: return
        s.mostrar_versiones()
        if not s.otra.get(): s.modo.set("libre"); s.estado("Hay una sola versión. Tocá “Duplicar...” arriba para hacer otra y compararlas.")
        s.ver()

    # ---------- compartir ----------
    def compartir(s):
        if not s.p or not s.hay: return messagebox.showinfo("Compartir", "Primero armá la cara.")
        a = filedialog.asksaveasfilename(title="Compartir esta cara", defaultextension=".zip", initialdir=getattr(s, "ultima_carpeta", os.path.expanduser("~")), initialfile=f"{s.p.d['nombre']}.zip", filetypes=[("Cara para compartir", "*.zip")])
        if not a: return
        s.guardar(); d = s.datos_vista(); s.estado("Preparando el archivo..."); s.motor.pedir("compartir", lambda r, _: s.estado(r["error"]) if r.get("error") else (s.estado(f"Guardada en {a}"), messagebox.showinfo("Compartir", "Listo. La otra persona la instala desde el menú Juego, “Instalar una cara que me pasaron”.\n\nEl archivo lleva la cara armada y la miniface, no tus fotos.")), archivo=a, nombre=s.p.d["nombre"], id=s.p.d["id"] or 1, sliders=d["sliders"], tirones=d["tirones"], que="cara" if s.p.d["instalar"] == "cara" else "todo", **s.p.miniface())

    def instalar_archivo(s, archivo=None):
        if juego.listo(): return Asistente(s, s.juego_listo)
        a = archivo or filedialog.askopenfilename(title="Elegí el archivo de la cara", initialdir=getattr(s, "ultima_carpeta", os.path.expanduser("~")), filetypes=[("Caras", "*.zip"), ("Todo", "*")])
        if a: s.ultima_carpeta = os.path.dirname(a); InstalarArchivo(s, a)

    # ---------- pegar ----------
    def pegar(s):
        """Ctrl+V: archivos copiados en el explorador o una imagen copiada de cualquier lado."""
        if isinstance(s.focus_get(), (tk.Entry, ttk.Entry)): return
        if not s.p: return s.estado("Primero creá una persona.")
        import tempfile; l, im = _portapapeles(s)
        if im:
            t = tempfile.mkdtemp(); a = os.path.join(t, time.strftime("pegada_%H%M%S") + ".png")
            with open(a, "wb") as f: f.write(im)
            l = [a]
        n = s.p.agregar(l) if l else 0; s.llenar_tabla(); s.estado(f"Entraron {n} archivo(s)." if n else "No hay fotos ni videos copiados."); s.pedir_mini()
        if im: shutil.rmtree(t, ignore_errors=True)

    def borrar(s):
        if s.p and messagebox.askyesno("Borrar", f"¿Borrar a “{s.p.d['nombre']}” con sus fotos y su cara armada?\nLo que ya instalaste en el juego no se toca."): c = s.p.carpeta; s.p = None; shutil.rmtree(c, ignore_errors=True); s.refrescar_personas(); s.persona.set(""); s.rutas and s.abrir(s.rutas[0])

    def guardar(s):
        if not s.p or not os.path.isdir(s.p.carpeta): return
        s.p.d["sliders"] = {k: round(v.get(), 2) for k, v in s.sl.items() if abs(v.get()) > .04}; s.p.d["versiones"][s.p.d["version"]] = s._estado_version(); s.p.guardar()

    def guardar_luego(s):
        if s.t_guardar: s.after_cancel(s.t_guardar)
        s.t_guardar = s.after(500, s.guardar)

    def guardar_opciones(s):
        if s.cargando or not s.p: return
        d = s.p.d; d["esfuerzo"] = s.esfuerzo.get(); h = s.hasta.get().strip(); d["hasta"] = h if len(h) == 5 and h[2] == ":" and h.replace(":", "").isdigit() and int(h[:2]) < 24 and int(h[3:]) < 60 else "08:00"; d["barba"] = ["auto", "si", "no"][max(s.barba.current(), 0)]; d["sin_barba"] = s.sin_barba.get(); d["motor"] = s.con_motor.get() or not s.motor_puesto(); s.p.guardar()

    # ---------- fotos ----------
    def elegir_archivos(s, carpeta=False):
        """El selector de KDE es mejor que el de Tk; si no esta, se usa el de Tk."""
        ini = getattr(s, "ultima_carpeta", os.path.expanduser("~"))
        if shutil.which("kdialog"):
            q = ["kdialog", "--getexistingdirectory", ini] if carpeta else ["kdialog", "--multiple", "--separate-output", "--getopenfilename", ini, "Fotos y videos (" + " ".join(f"*{x} *{x.upper()}" for x in FOTOS + VIDEOS) + ")"]; r = subprocess.run(q, capture_output=True, text=True); l = [x for x in r.stdout.split("\n") if x]
        else: l = [filedialog.askdirectory(initialdir=ini)] if carpeta else list(filedialog.askopenfilenames(initialdir=ini)); l = [x for x in l if x]
        if l: s.ultima_carpeta = os.path.dirname(l[0])
        return l

    def agregar(s, carpeta=False):
        if not s.p: return s.nueva()
        l = s.elegir_archivos(carpeta)
        if l: n = s.p.agregar(l); s.llenar_tabla(); s.estado(f"Entraron {n} archivo(s)." if n else "No había nada nuevo para agregar."); s.pedir_mini()

    def agregar_carpeta(s): s.agregar(True)

    def llenar_tabla(s):
        try: info = json.load(open(s.p.ruta("salida", "fotos.json")))
        except (OSError, ValueError): info = {}
        y = s.tabla.yview()[0]; s.tabla.delete(*s.tabla.get_children())
        for f in s.p.d["fotos"]:
            i = info.get(f["archivo"], {}); g = i.get("giro"); a = "" if g is None else "frente" if abs(g) < 15 else f"{'3/4' if abs(g) < 55 else 'perfil'} {'der' if g > 0 else 'izq'}"; n = "video" if f.get("video") else "sin cara" if i.get("error") else "muy chica" if i.get("chica") else "borrosa" if i and not i["sirve"] else "usada" if i.get("usada") else ""
            s.tabla.insert("", "end", iid=f["archivo"], text=f["archivo"], values=("✓" if f["usar"] else "", a, n + (" (esp.)" if f["espejada"] else "")))
        s.tabla.yview_moveto(y)

    def _foto(s, n): return next((f for f in s.p.d["fotos"] if f["archivo"] == n), None)

    def foto_elegida(s):
        e = s.tabla.selection()
        if e: f = s._foto(e[0]); s.espejada.set(bool(f and f["espejada"]))
        if len(e) == 1 and e[0] in s.fotos_modelo: s.foto.set(e[0]); s.modo.set("foto"); s.ver()

    def clic_tabla(s, e):
        if s.tabla.identify_column(e.x) == "#1" and (n := s.tabla.identify_row(e.y)): f = s._foto(n); f["usar"] = not f["usar"]; s.p.guardar(); s.llenar_tabla()

    def cambiar_espejo(s):
        for n in s.tabla.selection(): s._foto(n)["espejada"] = s.espejada.get()
        e = s.tabla.selection(); s.p.guardar(); s.llenar_tabla(); s.tabla.selection_set(e); s.estado("Volvé a armar la cara para que tome el cambio.")

    def sacar(s):
        e = s.tabla.selection()
        if e and messagebox.askyesno("Sacar fotos", f"¿Sacar {len(e)} archivo(s) de esta persona?\nTus originales no se tocan."): [s.p.sacar(n) for n in e]; s.llenar_tabla(); s.pedir_mini()

    def ver_archivo(s):
        if s.tabla.selection(): abrir_afuera(s.p.ruta("fotos", s.tabla.selection()[0]))

    # ---------- jugador ----------
    def buscar_jugador(s):
        q = s.buscar.get().strip()
        if not s.lista or not q: return s.cerrar_busqueda()
        s.busqueda = s.lista.buscar(q, 60)
        if s.v_buscar is None:
            s.v_buscar = v = tk.Toplevel(s); v.wm_overrideredirect(True); v.transient(s); s.l_buscar = tk.Listbox(v, width=64, height=12, activestyle="none", exportselection=False); b = ttk.Scrollbar(v, command=s.l_buscar.yview); s.l_buscar.config(yscrollcommand=b.set); s.l_buscar.pack(side="left", fill="both"); b.pack(side="left", fill="y")
            s.l_buscar.bind("<ButtonRelease-1>", lambda e: s.elegir_jugador(s.l_buscar.nearest(e.y))); s.l_buscar.bind("<Return>", lambda e: s.elegir_jugador((s.l_buscar.curselection() or [0])[0])); s.l_buscar.bind("<Escape>", lambda e: s.cerrar_busqueda())
        s.v_buscar.wm_geometry(f"+{s.e_buscar.winfo_rootx()}+{s.e_buscar.winfo_rooty() + s.e_buscar.winfo_height() + 1}"); s.l_buscar.delete(0, "end"); [s.l_buscar.insert("end", f" {i:>7}   {n}" + (f"   —   {e}" if e else "")) for i, n, e in s.busqueda]
        if not s.busqueda: s.l_buscar.insert("end", " No hay ninguno con ese nombre." + (" Enter para usar ese ID igual." if q.isdigit() else ""))

    def cerrar_busqueda(s):
        if s.v_buscar: s.v_buscar.destroy(); s.v_buscar = None

    def cerrar_si_afuera(s):
        if s.v_buscar and s.focus_get() not in (s.e_buscar, getattr(s, "l_buscar", None)): s.cerrar_busqueda()

    def elegir_jugador(s, i):
        q = s.buscar.get().strip(); id_ = s.busqueda[i][0] if i < len(s.busqueda) else q if q.isdigit() and int(q) else None
        if not id_ or not s.p: return
        s.p.d["id"] = id_; s.p.guardar(); s.cerrar_busqueda(); s.buscar.set(""); s.mostrar_jugador(); s.cv.focus_set()

    def mostrar_jugador(s):
        if not s.p: return
        i = s.p.d["id"]; s.jugador.config(text=f"ID {i}  —  {s.lista.nombre(i) if s.lista else ''}" + (f"  —  {s.lista.todos[i][1]}" if s.lista and i in s.lista.todos and s.lista.todos[i][1] else "") if i else "(elegí a quién reemplaza)")

    def apodo(s):
        if not s.p or not s.p.d["id"]: return messagebox.showinfo("Apodo", "Primero elegí a qué jugador reemplaza.")
        n = preguntar(s, "Apodo", f"Nombre para el ID {s.p.d['id']} (sirve si le cambiaste el nombre en el juego):")
        if n is not None: a = ajustes.leer(); a["apodos"].pop(s.p.d["id"], None); a["apodos"].update({s.p.d["id"]: n} if n else {}); ajustes.guardar(a); s.mostrar_jugador()

    def releer(s):
        s.estado("Leyendo la lista de jugadores...")

        def f():
            try: armar_indice(); l = Lista(); s.eventos.put((lambda: (setattr(s, "lista", l), s.p and s.mostrar_pelo(), s.p and s.sugeridos and [w.config(values=[s._con_nombre(i) for i in s.sugeridos.get(z, [])]) for z, w in s.partes.items()], s.mostrar_jugador(), s.estado(f"{len(l.todos)} jugadores.")),))
            except Exception as e: s.eventos.put((lambda e=e: messagebox.showerror("Lista de jugadores", str(e)),))
        threading.Thread(target=f, daemon=True).start()

    def carpeta_juego(s): Asistente(s, s.juego_listo)

    # ---------- base (pelo) ----------
    def mostrar_base(s):
        s.mostrar_pelo(); b = str(s.p.d["base"]); s.l_base.config(text=os.path.basename(b) if os.path.isdir(b) else b)
    def elegir_base(s): s.p and ElegirBase(s)

    def mostrar_pelo(s):
        """Pasa a la ventana lo que dice el proyecto."""
        d = s.p.d["pelo"]; s.pelo_modo.set(d["modo"])
        for z, w in s.partes.items(): w.set(s._con_nombre(d.get(z)))
        for k, v in s.retoque.items(): v.set(d.get(k) or 0)

    def _con_nombre(s, i): return f"{i}  {s.lista.nombre(i) if s.lista else ''}".strip() if i else ""

    def cambio_pelo(s):
        """Entre el corte del jugador base y el armado por partes."""
        if not s.p: return
        d = s.p.d["pelo"]
        if s.pelo_modo.get() == "partes" and not all(d.get(z) for z, _ in PARTES): return s.buscar_pelo()
        s.poner_pelo(dict(d, modo=s.pelo_modo.get()))

    def cambio_retoque(s):
        """Largo del flequillo o volumen."""
        if not s.p: return
        d = s.p.d["pelo"]; n = {k: round(v.get()) for k, v in s.retoque.items()}
        if d["modo"] != "partes": s.mostrar_pelo(); return s.estado("Eso es para el corte armado por partes.")
        if any(n[k] != round(d.get(k) or 0) for k in n): s.poner_pelo(dict(d, **n))

    def cambio_parte(s, z):
        i = (s.partes[z].get().split() or [""])[0]
        if not s.p or not i.isdigit(): return s.p and s.mostrar_pelo()
        d = dict(s.p.d["pelo"], modo="partes"); d[z] = i
        for q, _ in PARTES: d[q] = d.get(q) or i      # las que falten, del mismo
        if z == "arriba": d["flequillo"] = getattr(s, "fleq", {}).get(i, 0)      # el largo con que ese corte calza en la frente de la persona
        s.poner_pelo(d)

    def poner_pelo(s, d):
        antes = s.p.d["pelo"]; s.p.d["pelo"] = d; s.p.guardar(); s.mostrar_pelo(); p = s.p
        if not s.hay: return
        s.estado("Armando el corte..." if d["modo"] == "partes" else "Cambiando el pelo...")

        def llego(r, _):
            if s.p is not p: return
            if r.get("error"): p.d["pelo"] = antes; p.guardar(); s.mostrar_pelo(); return s.estado(r["error"])
            s.estado("Listo."); s.ver(); s.pedir_mini()
        s.motor.pedir("base", llego, pelo=d)

    def elegir_corte(s):
        if not s.p: return
        if not s.hay: return s.estado("Primero armá la cara: los cortes se prueban sobre ella.")
        ElegirCorte(s)

    def cambiar_cabeza(s, i):
        """Otro jugador pone el craneo, las orejas y el cuello."""
        antes = s.p.d["base"]; s.p.d["base"] = i; s.p.guardar(); s.mostrar_base(); p = s.p
        if not s.hay: return
        s.estado("Cambiando la cabeza...")

        def llego(r, _):
            if s.p is not p: return
            if r.get("error"): p.d["base"] = antes; p.guardar(); s.mostrar_base(); return s.estado(r["error"])
            s.estado("Listo."); s.ver(); s.pedir_mini()
        s.motor.pedir("base", llego, id=i)

    def problema(s):
        """Junta lo necesario para entender una falla, sin fotos ni nombres."""
        f = os.path.join(ajustes.CASA, "motor.log"); t = ""
        try:
            with open(f, encoding="utf8", errors="replace") as x: t = x.read()[-3500:]
        except OSError: pass
        t = t.replace(os.path.expanduser("~"), "~"); s.clipboard_clear(); s.clipboard_append(f"Versión {ajustes.version()} · Python {sys.version.split()[0]} · {sys.platform}\n\n```\n{t.strip() or 'sin errores anotados'}\n```"); messagebox.showinfo("Avisar de un problema", "Copié los detalles técnicos (sin tus fotos ni nombres). Se abre la página de avisos: contá qué estabas haciendo y pegalos ahí."); abrir_afuera(actualizar.PAGINA + "/issues/new")

    def poner_sugeridos(s, r):
        """Llena las listas de cada parte con los cortes encontrados."""
        s.sugeridos = r["cortes"]; s.fleq = r.get("flequillos", {})
        for z, w in s.partes.items(): w.config(values=[s._con_nombre(i) for i in r["cortes"][z]])

    def buscar_pelo(s):
        if not s.p: return
        if not s.hay: s.pelo_modo.set(s.p.d["pelo"]["modo"]); return s.estado("Primero armá la cara: de ahí sale cómo es el pelo.")
        s.estado("Buscando cortes parecidos..."); p = s.p

        def llego(r, _):
            if s.p is not p: return
            if r.get("error"): s.mostrar_pelo(); return s.estado(r["error"])
            s.poner_sugeridos(r); s.poner_pelo(dict(modo="partes", volumen=0, flequillo=s.fleq.get(r["cortes"]["arriba"][0], 0), **{z: r["cortes"][z][0] for z, _ in PARTES})); s.falta_ver = [n.lower() for z, n in PARTES if r["visto"][z] < .15]
            if s.falta_ver: s.l_avance.config(text="No se ve bien en las fotos: " + ", ".join(s.falta_ver) + ". Esa parte la elegí por el resto del corte.")
        s.motor.pedir("parecidos", llego)

    # ---------- motor de detalle ----------
    def motor_puesto(s): return ajustes.motor_puesto()

    def cambio_motor(s):
        if s.con_motor.get() and not s.motor_puesto(): s.con_motor.set(False); return BajarMotor(s)
        s.guardar_opciones()

    # ---------- armar ----------
    def armar(s):
        if not s.p or s.trabajo: return
        if not s.p.d["fotos"]: return messagebox.showinfo("Faltan fotos", "Agregá fotos o un video primero.")
        s.guardar_opciones(); s.guardar(); s.b_armar.config(state="disabled"); s.b_parar.config(state="normal"); s.barra["value"] = 0; carpeta = s.p.carpeta; noche = s.p.d["esfuerzo"] in ("fondo", "noche"); s.trabajo = subprocess.Popen((["nice", "-n", "10"] if noche else []) + (["systemd-inhibit", "--what=sleep:idle", "--why=Monzabj Face Editor está armando una cara"] if noche and shutil.which("systemd-inhibit") else []) + [sys.executable, "-m", "motor.trabajo", carpeta], cwd=RAIZ, stdout=subprocess.PIPE, stderr=open(os.path.join(RAIZ, "motor.log"), "a"), text=True)

        def leer(t):
            fin = {}
            for l in t.stdout:
                try: d = json.loads(l)
                except ValueError: continue
                fin = d; s.eventos.put((s.avance, d))
            t.wait(); s.eventos.put((s.termino, carpeta, fin))
        threading.Thread(target=leer, args=(s.trabajo,), daemon=True).start()

    def avance(s, d):
        s.l_avance.config(text=d["texto"])
        if d.get("avance") is not None: s.barra["value"] = d["avance"]

    def parar(s):
        if s.trabajo and s.p: open(s.p.ruta("parar"), "w").close(); s.l_avance.config(text="Terminando con lo que hay..."); s.b_parar.config(state="disabled")

    def termino(s, carpeta, d):
        s.trabajo = None; s.b_armar.config(state="normal"); s.b_parar.config(state="disabled")
        if d.get("fin"):
            m, seg = divmod(d["segundos"], 60); s.l_avance.config(text=f"Lista en {f'{m} min ' if m else ''}{seg} s, con {d['fotos']} fotos." + (f" Diferencia con tus fotos: {d['despues']:.1f} mm." if d.get("despues") else "")); shutil.which("notify-send") and subprocess.Popen(["notify-send", "-a", NOMBRE, "Cara lista", os.path.basename(carpeta)])
            if d.get("vuelta"): s.l_avance.config(text=s.l_avance.cget("text") + f" Usé el video entero, también de atrás ({d['vuelta']}).")
            if s.p and s.p.carpeta == carpeta: s.pedir_abrir()
        else: s.barra["value"] = 0; t = d.get("texto") if d.get("error") else "Se cortó. El detalle está en motor.log."; s.l_avance.config(text=t); messagebox.showerror("No se pudo armar", t); s.llenar_tabla()

    # ---------- vista ----------
    def datos_vista(s):
        w, h = s.cv.winfo_width(), s.cv.winfo_height(); foto = s.modo.get() == "foto" and s.foto.get(); d = dict(w=max(w // 2 if foto else w, 50), h=max(h, 50), sliders={k: v.get() for k, v in s.sl.items() if abs(v.get()) > .04}, tirones=s.p.d["tirones"], con_pelo=s.con_pelo.get() and not s.liso.get(), liso=s.liso.get(), zoom=s.vista["zoom"], corrido=s.vista["corrido"])
        v = s.p.d["versiones"].get(s.otra.get()) if s.modo.get() == "contra" else None
        if v: d.update(contra=v, w=max(w // 2, 50))
        if foto: d.update(foto=foto, mezcla=round(s.mezcla.get(), 2), contorno=s.contorno.get())
        else: d.update(giro=s.vista["giro"], cabeceo=s.vista["cabeceo"])
        return d

    def ver(s, *a):
        if s.hay and s.p and s.cv.winfo_width() > 60: s.motor.pedir("vista", s.mostrar, **s.datos_vista())

    def mostrar(s, r, datos):
        if r.get("error"): return s.estado(r["error"])
        s.im["vista"] = imagen(r, datos); s.cv.delete("vista"); s.cv.create_image(0, 0, image=s.im["vista"], anchor="nw", tags="vista"); s.cv.tag_lower("vista"); s.cv.delete("borde"); m = s.mitad(); m and s.cv.create_line(m, 0, m, s.cv.winfo_height(), fill="#222", tags="borde")
        if m and s.modo.get() == "contra": [s.cv.create_text(x + 10, 10, text=t, anchor="nw", fill="white", tags="borde") for x, t in ((0, s.otra.get()), (m, s.p.d["version"]))]
        s.dibujar_linea()

    def pasar_foto(s, n):
        if s.fotos_modelo: i = s.fotos_modelo.index(s.foto.get()) if s.foto.get() in s.fotos_modelo else 0; s.foto.current((i + n) % len(s.fotos_modelo)); s.modo.set("foto"); s.ver()

    def poner_giro(s, g): s.vista.update(giro=g, cabeceo=0); s.modo.get() == "contra" or s.modo.set("libre"); s.ver()
    def vista_normal(s): s.vista.update(zoom=1., corrido=[0, 0]); s.ver()
    def acercar(s, k): s.vista["zoom"] = min(8., max(.4, s.vista["zoom"] * k)); s.vista["corrido"] = [c * k for c in s.vista["corrido"]]; s.ver()

    def mitad(s): return s.cv.winfo_width() // 2 if s.modo.get() == "foto" or s.modo.get() == "contra" and s.otra.get() else 0      # donde empieza el modelo que se esta retocando

    def raton_baja(s, e): s.x0, s.y0 = s.xa, s.ya = e.x, e.y; s.cv.focus_set()

    def raton_mueve(s, e):
        h = s.herr.get(); m = s.mitad()
        if h == "girar":
            if s.modo.get() == "foto": s.mover_vista(e); return
            s.vista["giro"] = (s.vista["giro"] - (e.x - s.xa) * .5 + 180) % 360 - 180; s.vista["cabeceo"] = max(-60, min(60, s.vista["cabeceo"] + (e.y - s.ya) * .4)); s.xa, s.ya = e.x, e.y; s.ver()
        elif h == "punto": s.cv.delete("tiron"); s.cv.create_line(s.x0, s.y0, e.x, e.y, fill="yellow", width=2, arrow="last", tags="tiron"); m and s.cruz(e.x, e.y)
        else: s.linea = ((s.x0 % m if m else s.x0), s.y0, (s.x0 % m if m else s.x0) + e.x - s.x0, e.y); s.dibujar_linea()

    def raton_sube(s, e):
        if s.herr.get() == "linea" and abs(e.x - s.x0) + abs(e.y - s.y0) < 3: return s.borrar_linea()
        if s.herr.get() != "punto" or not s.hay: return
        s.cv.delete("tiron"); m = s.mitad()
        if abs(e.x - s.x0) + abs(e.y - s.y0) < 3: return
        if m and s.x0 < m: return s.estado("Agarrá el punto en el modelo, que está a la derecha.")
        s.motor.pedir("tirar", s.tirado, x0=s.x0 - m, y0=s.y0, x1=e.x - m, y1=e.y, radio=[6, 12, 22][s.radio.current()], espejo=s.espejo.get())

    def tirado(s, r, _):
        if r.get("error"): return s.estado(r["error"])
        s.marca(); s.p.d["tirones"].append(r["tiron"]); s.guardar(); s.estado("Corriste un punto %.1f mm. Ctrl+Z lo deshace." % sum(x * x for x in r["tiron"]["mm"]) ** .5); s.ver()

    def raton_pasa(s, e):
        if s.mitad() and s.herr.get() != "girar": s.cruz(e.x, e.y)

    def cruz(s, x, y):
        """La misma posicion en la otra mitad."""
        m = s.cv.winfo_width() // 2; o = x - m if x >= m else x + m; s.cv.delete("mira"); s.cv.create_line(o - 9, y, o + 10, y, fill="yellow", tags="mira"); s.cv.create_line(o, y - 9, o, y + 10, fill="yellow", tags="mira")

    def mover_vista(s, e): s.vista["corrido"] = [s.vista["corrido"][0] - (e.x - s.xa), s.vista["corrido"][1] - (e.y - s.ya)]; s.xa, s.ya = e.x, e.y; s.ver()

    def dibujar_linea(s):
        s.cv.delete("linea")
        if s.linea:
            x0, y0, x1, y1 = s.linea
            for m in {0, s.mitad()}: s.cv.create_line(x0 + m, y0, x1 + m, y1, fill="red", width=2, tags="linea")

    def borrar_linea(s): s.linea = None; s.cv.delete("linea")

    def captura(s):
        if not s.hay: return
        a = filedialog.asksaveasfilename(defaultextension=".jpg", initialfile=f"{s.p.d['nombre']}.jpg", filetypes=[("Imagen", "*.jpg *.png")])
        if a: s.motor.pedir("guardar_foto", lambda r, _: s.estado(r.get("error") or f"Guardada en {a}"), archivo=a, **s.datos_vista())

    # ---------- sliders ----------
    def poner_sliders(s, d):
        for k, v in s.sl.items(): v.set(d.get(k, 0))

    def movio(s, k): s.cargando or (s.ver(), s.guardar_luego())
    def marca(s): s.deshacer_.append(s._foto_estado()); s.rehacer_.clear(); del s.deshacer_[:-200]
    def _foto_estado(s): return {k: v.get() for k, v in s.sl.items()}, copy.deepcopy(s.p.d["tirones"]) if s.p else []
    def cero(s, k): s.sl[k].set(0); s.ver(); s.guardar_luego(); return "break"

    def pasito(s, k, d):
        if time.time() - getattr(s, "t_pasito", 0) > 1: s.marca()
        s.t_pasito = time.time(); s.sl[k].set(s.sl[k].get() + d); s.ver(); s.guardar_luego(); return "break"

    def _volver(s, de, a):
        if not de or not s.p: return
        a.append(s._foto_estado()); v, t = de.pop(); s.poner_sliders(v); s.p.d["tirones"] = t; s.guardar(); s.ver()

    def deshacer(s): s._volver(s.deshacer_, s.rehacer_)
    def rehacer(s): s._volver(s.rehacer_, s.deshacer_)
    def a_cero(s): s.p and (s.marca(), s.poner_sliders({}), s.guardar(), s.ver())
    def sin_tirones(s): s.p and (s.marca(), s.p.d.update(tirones=[]), s.guardar(), s.ver())

    # ---------- miniface e instalar ----------
    def cambio_que(s):
        if s.p: s.p.d["instalar"] = QUE[s.que.current()][0]; s.p.guardar()

    def fotos_mini(s):
        """Las fotos que sirven para la miniface: primero las de frente que ya se usaron y despues las demas."""
        f = [x["archivo"] for x in s.p.d["fotos"] if not x.get("video")]; return s.fotos_modelo + [x for x in f if x not in s.fotos_modelo]

    def mostrar_mini_opciones(s):
        """Deja elegida una foto si todavia no hay ninguna."""
        d = s.p.d; f = s.fotos_mini(); s.que.current([k for k, _ in QUE].index(d["instalar"]))
        if d["mini_foto"] not in f: d["mini_foto"] = f[0] if f else ""

    def pedir_mini(s):
        if not s.p: return
        s.mostrar_mini_opciones(); m = s.p.miniface(); p = s.p
        if m["mini_de"] == "modelo" and not s.hay or m["mini_de"] != "modelo" and not m["mini_foto"]: s.im.pop("mini", None); return s.l_mini.config(image=s._vacia(128))
        d = s.datos_vista() if s.hay else dict(sliders={}, tirones=[])

        def llego(r, datos):
            if s.p is not p: return
            if r.get("error"): s.l_mini.config(image=s._vacia(128)); return s.estado(f"Miniface: {r['error']}")
            s.im["mini"] = imagen(r, datos); s.l_mini.config(image=s.im["mini"], width=128, height=128)
        s.motor.pedir("mini", llego, lado=128, de=m["mini_de"], archivo=m["mini_foto"], espejada=m["mini_espejada"], ajuste=m["mini_ajuste"], sliders=d["sliders"], tirones=d["tirones"])

    def editar_mini(s):
        if not s.p: return s.estado("Primero creá una persona.")
        if juego.listo(): return Asistente(s, s.juego_listo)
        s.mostrar_mini_opciones(); EditarMini(s)

    def aparte(s, orden, luego, **d):
        """Un pedido que puede tardar, en otro motor para no frenar lo que se esta moviendo."""
        m = Motor(lambda *a: s.eventos.put(a)); m.pedir(orden, luego, **d); m.pedir("salir")

    def pegada(s):
        """La imagen o el archivo que haya copiado, como ruta. None si no hay."""
        l, im = _portapapeles(s)
        if im:
            a = os.path.join(s.p.carpeta, "salida", "pegada.png")
            with open(a, "wb") as f: f.write(im)
            return a
        return next((x for x in l if x.lower().endswith(FOTOS)), None)

    def instalar(s, que=None):
        """que: todo, cara o mini. Si no se dice, lo elegido en la ventana."""
        if not s.p: return
        que = que or s.p.d["instalar"]; m = s.p.miniface(); i = s.p.d["id"]
        if que != "mini" and not s.hay: return messagebox.showinfo("Instalar", "Primero armá la cara. Si querés cambiar solo la miniface, elegí “Solo la miniface” en “Qué instalar”.")
        if que != "cara" and (not s.hay if m["mini_de"] == "modelo" else not m["mini_foto"]): return messagebox.showinfo("Instalar", "Falta elegir de dónde sale la miniface. Tocá “Editar la miniface...”.")
        if not i: s.e_buscar.focus_set(); return messagebox.showinfo("Instalar", "Elegí arriba a qué jugador reemplaza.")
        n = s.lista.nombre(i) if s.lista else ""; q = {"todo": "la cara y la miniface", "cara": "solo la cara (la miniface queda como está)", "mini": "solo la miniface (la cara queda como está)"}[que]
        if not messagebox.askokcancel("Instalar", f"Se va a reemplazar {q} de:\n\n{n or 'jugador'}  (ID {i})\n\nLo que haya ahora se guarda para poder volver."): return
        s.guardar(); d = s.datos_vista() if s.hay else dict(sliders={}, tirones=[]); s.b_inst.config(state="disabled"); s.estado("Instalando..."); s.motor.pedir("instalar", s.instalada, id=i, sliders=d["sliders"], tirones=d["tirones"], que=que, **m); return True

    def instalada(s, r, _):
        s.b_inst.config(state="normal")
        if r.get("error"): s.estado(""); return messagebox.showerror("No se instaló", r["error"])
        s.estado(("Cara y miniface instaladas" if r["cara"] and r["mini"] else "Cara instalada" if r["cara"] else "Miniface instalada") + f" en el ID {s.p.d['id']}. Ya podés abrir el juego.")

    def instalar_todas(s):
        """Para despues de actualizar el juego o el paquete de caras, que pisan lo instalado."""
        s.guardar(); P = [p for p in map(Proyecto, Proyecto.todos()) if p.d["id"] and (p.d["instalar"] == "mini" or os.path.exists(p.ruta("salida", "resultado.pkl")))]; ids = [str(p.d["id"]) for p in P]; rep = sorted({i for i in ids if ids.count(i) > 1})
        if not P: return messagebox.showinfo("Instalar todas", "Ninguna persona tiene la cara armada y un jugador elegido.")
        if rep: return messagebox.showinfo("Instalar todas", "Hay más de una persona en el mismo ID: " + ", ".join(rep) + ".\nCambiale el jugador a una y volvé a probar.")
        if not messagebox.askokcancel("Instalar todas", "Se van a instalar:\n\n" + "\n".join(f"{p.d['nombre']}  (ID {p.d['id']})" for p in P[:15]) + (f"\ny {len(P) - 15} más" if len(P) > 15 else "") + "\n\nLo que haya ahora se guarda para poder volver."): return
        s.b_inst.config(state="disabled"); s.estado(f"Instalando {len(P)} cara(s). Tarda unos {max(1, round(len(P) / 4))} min...")

        def listo(r, _):
            s.b_inst.config(state="normal"); s.estado(r.get("error") or f"Instaladas: {len(r['bien'])}.")
            if r.get("mal"): messagebox.showwarning("Instalar todas", "Estas no se pudieron instalar:\n\n" + "\n".join(r["mal"][:10]))
        s.motor.pedir("instalar_todas", listo, carpetas=[p.carpeta for p in P])

    def restaurar(s):
        i = s.p and s.p.d["id"]; d = os.path.join(ajustes.RESPALDOS, str(i)); l = sorted((x for x in os.listdir(d) if os.path.exists(os.path.join(d, x, "info.json"))), reverse=True) if i and os.path.isdir(d) else []
        if not l: return messagebox.showinfo("Volver", "Con este programa todavía no instalaste nada en ese ID.")
        def que(x):
            try: p = json.load(open(os.path.join(d, x, "info.json")))["puso"]
            except (OSError, ValueError, KeyError): return ""
            return "   cara y miniface" if len(p) > 1 else "   solo la miniface" if p == ["mini"] else "   solo la cara"
        n = elegir(s, "Volver a la anterior", f"Dejar el ID {i} como estaba antes de instalar:", [x.replace("_", "  ").replace("-", "/", 2).replace("-", ":") + que(x) for x in l])
        if n is None: return
        r = subprocess.run([sys.executable, "-c", "import sys; from motor import paquete; paquete.restaurar(sys.argv[1], sys.argv[2])", str(i), l[n]], cwd=RAIZ, capture_output=True, text=True); messagebox.showinfo("Volver", "Listo, quedó como antes.") if r.returncode == 0 else messagebox.showerror("Volver", (r.stderr.strip().split("\n") or ["Falló"])[-1].replace("RuntimeError: ", ""))

    def cerrar(s):
        if s.trabajo and not messagebox.askyesno("Salir", "Se está armando una cara. ¿Salir igual? (se corta y no se guarda)"): return
        s.guardar(); s.trabajo and s.trabajo.terminate(); s.motor.pedir("salir"); s.destroy()


FOTOS_AYUDA = """Mejor pocas buenas que muchas malas. Con 10 o 15 alcanza.

- De frente: 4 o 5, serio, con los ojos abiertos y la boca cerrada.
- De 3/4 (girado a medias): 2 o 3 de cada lado.
- De perfil: 1 o 2 de cada lado.
- Una con el pelo levantado, que se vea toda la frente.
- Que no sean todas selfies: algunas sacadas por otro, desde uno o dos metros. De muy cerca la cara se deforma.
- Luz pareja, sin sol fuerte de un lado, sin filtros ni anteojos.

También sirve un video: girando la cabeza despacio de un lado al otro, con buena luz.

Lo mejor de todo: un video dando la vuelta completa a la cabeza.
- Que alguien camine despacio alrededor tuyo (o girá vos en una silla), unos 20 o 30 segundos, a un metro.
- Empezá y terminá de frente. Que entre toda la cabeza, del cuello para arriba.
- Quieto, serio y sin hablar. De ahí salen también la nuca, los costados y el largo del pelo."""
ATAJOS = """Ctrl+N  persona nueva
Ctrl+O  agregar fotos
Ctrl+Z / Ctrl+Y  deshacer / rehacer

En la vista:
Rueda  acercar
Arrastrar  girar, correr un punto o trazar una línea, según lo elegido abajo
Botón derecho  mover la imagen
Doble clic derecho  volver al encuadre normal

En un slider:
Rueda  de a poquito
Doble clic  a cero"""



if __name__ == "__main__":
    if "--version" in sys.argv: print(ajustes.version())
    else: App().mainloop()
