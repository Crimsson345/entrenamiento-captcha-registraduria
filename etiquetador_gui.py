"""
╔══════════════════════════════════════════════════════════════════╗
║       ETIQUETADOR MANUAL DE CAPTCHAS — Registraduría v1.0       ║
║  Uso: python 1_etiquetador_gui.py                               ║
║  Fuente: carpetas captcha_ok/ y captcha_fails/                  ║
║  Salida: labels.csv  (ruta_imagen, texto_real)                  ║
╚══════════════════════════════════════════════════════════════════╝

Controles:
  Enter / botón Confirmar → guarda etiqueta y avanza
  ← / → flechas           → retrocede / avanza sin guardar
  Escape                  → salta imagen (marca como 'SKIP')
  Ctrl+Z                  → deshace última etiqueta guardada
  Ctrl+S                  → guarda CSV ahora mismo
  Barra espacial          → limpia el campo de texto
"""

import os
import csv
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk, ImageEnhance
import glob
import json
from datetime import datetime

# ──────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ──────────────────────────────────────────────────────────────────
CARPETAS_FUENTE  = ["captcha_dataset"]
LABELS_CSV       = "labels.csv"
EXTENSIONES      = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
ZOOM_FACTOR      = 5          # ampliación del captcha en la GUI
LONGITUD_CAPTCHA = 5
CHARSET          = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")

# ──────────────────────────────────────────────────────────────────
# CARGA DE IMÁGENES
# ──────────────────────────────────────────────────────────────────

def cargar_imagenes(carpetas):
    imagenes = []
    for carpeta in carpetas:
        if not os.path.isdir(carpeta):
            continue
        for ext in EXTENSIONES:
            imagenes.extend(glob.glob(os.path.join(carpeta, ext)))
    imagenes = sorted(set(imagenes))
    return imagenes


def cargar_labels_existentes(csv_path):
    labels = {}
    if not os.path.exists(csv_path):
        return labels
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                labels[row[0]] = row[1]
    return labels


# ──────────────────────────────────────────────────────────────────
# INTERFAZ
# ──────────────────────────────────────────────────────────────────

class Etiquetador:
    def __init__(self, root):
        self.root = root
        self.root.title("Etiquetador Captchas — Registraduría")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(True, True)

        # Estado
        self.imagenes  = cargar_imagenes(CARPETAS_FUENTE)
        self.labels    = cargar_labels_existentes(LABELS_CSV)
        self.historial = []   # para Ctrl+Z
        self.idx       = 0
        self.zoom      = ZOOM_FACTOR
        self.contraste = 1.0
        self._ui_lista = False  # ← FLAG: UI aún no construida

        if not self.imagenes:
            messagebox.showerror(
                "Sin imágenes",
                f"No se encontraron imágenes en: {CARPETAS_FUENTE}\n"
                "Ejecuta el script desde la carpeta raíz del proyecto."
            )
            root.destroy()
            return

        # Avanzar al primer sin etiquetar
        self._ir_al_primer_pendiente()
        self._build_ui()
        self._ui_lista = True  # ← UI ya construida, ahora es seguro llamar _mostrar_imagen
        self._mostrar_imagen()
        self._actualizar_stats()

    # ── UI ──────────────────────────────────────────────────────
    def _build_ui(self):
        root = self.root

        # Barra superior
        top = tk.Frame(root, bg="#16213e", pady=8)
        top.pack(fill=tk.X)

        tk.Label(top, text="🔍 ETIQUETADOR DE CAPTCHAS",
                 font=("Courier New", 13, "bold"),
                 fg="#e94560", bg="#16213e").pack(side=tk.LEFT, padx=15)

        self.lbl_stats = tk.Label(top, text="",
                                  font=("Courier New", 10),
                                  fg="#a8dadc", bg="#16213e")
        self.lbl_stats.pack(side=tk.RIGHT, padx=15)

        # Panel central
        centro = tk.Frame(root, bg="#1a1a2e")
        centro.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # Canvas imagen
        canvas_frame = tk.Frame(centro, bg="#0f3460", bd=2, relief=tk.RIDGE)
        canvas_frame.pack(pady=(0, 12))

        self.canvas = tk.Canvas(canvas_frame, width=500, height=120,
                                bg="#0f3460", highlightthickness=0)
        self.canvas.pack(padx=10, pady=10)

        # Controles de zoom y contraste
        ctrl = tk.Frame(centro, bg="#1a1a2e")
        ctrl.pack()

        tk.Label(ctrl, text="Zoom:", fg="#a8dadc", bg="#1a1a2e",
                 font=("Courier New", 9)).grid(row=0, column=0, padx=4)
        self.slider_zoom = ttk.Scale(ctrl, from_=1, to=10, orient=tk.HORIZONTAL,
                                     length=120, command=self._on_zoom)
        self.slider_zoom.set(self.zoom)
        self.slider_zoom.grid(row=0, column=1, padx=4)

        tk.Label(ctrl, text="Contraste:", fg="#a8dadc", bg="#1a1a2e",
                 font=("Courier New", 9)).grid(row=0, column=2, padx=8)
        self.slider_cont = ttk.Scale(ctrl, from_=0.5, to=4.0, orient=tk.HORIZONTAL,
                                     length=120, command=self._on_contraste)
        self.slider_cont.set(1.0)
        self.slider_cont.grid(row=0, column=3, padx=4)

        # Nombre archivo
        self.lbl_archivo = tk.Label(centro, text="",
                                    font=("Courier New", 9),
                                    fg="#555577", bg="#1a1a2e")
        self.lbl_archivo.pack(pady=(8, 0))

        # Campo de texto captcha
        input_frame = tk.Frame(centro, bg="#1a1a2e")
        input_frame.pack(pady=8)

        tk.Label(input_frame, text="Captcha (5 chars):",
                 font=("Courier New", 11, "bold"),
                 fg="#e94560", bg="#1a1a2e").grid(row=0, column=0, padx=8)

        self.var_texto = tk.StringVar()
        self.var_texto.trace_add("write", self._on_texto_cambio)
        self.entry = tk.Entry(input_frame, textvariable=self.var_texto,
                              font=("Courier New", 22, "bold"),
                              width=7, justify="center",
                              bg="#0f3460", fg="#e2e2e2",
                              insertbackground="#e94560",
                              relief=tk.FLAT, bd=4)
        self.entry.grid(row=0, column=1, padx=8)
        self.entry.focus_set()

        self.lbl_valido = tk.Label(input_frame, text="",
                                   font=("Courier New", 10),
                                   bg="#1a1a2e")
        self.lbl_valido.grid(row=0, column=2, padx=8)

        # Botones
        btn_frame = tk.Frame(centro, bg="#1a1a2e")
        btn_frame.pack(pady=8)

        btn_cfg = {"font": ("Courier New", 10, "bold"), "relief": tk.FLAT,
                   "padx": 14, "pady": 6, "cursor": "hand2"}

        tk.Button(btn_frame, text="← PREV",
                  command=self._anterior, bg="#0f3460", fg="#a8dadc",
                  **btn_cfg).grid(row=0, column=0, padx=5)

        tk.Button(btn_frame, text="✓ CONFIRMAR [Enter]",
                  command=self._confirmar, bg="#e94560", fg="white",
                  **btn_cfg).grid(row=0, column=1, padx=5)

        tk.Button(btn_frame, text="SKIP [Esc]",
                  command=self._saltar, bg="#333355", fg="#888888",
                  **btn_cfg).grid(row=0, column=2, padx=5)

        tk.Button(btn_frame, text="NEXT →",
                  command=self._siguiente, bg="#0f3460", fg="#a8dadc",
                  **btn_cfg).grid(row=0, column=3, padx=5)

        # Barra de progreso
        prog_frame = tk.Frame(centro, bg="#1a1a2e")
        prog_frame.pack(fill=tk.X, pady=(4, 0))

        self.progress = ttk.Progressbar(prog_frame, mode="determinate",
                                        length=460)
        self.progress.pack()

        # Log de últimas etiquetas
        log_frame = tk.Frame(centro, bg="#1a1a2e")
        log_frame.pack(fill=tk.X, pady=(8, 0))

        tk.Label(log_frame, text="Últimas etiquetas:",
                 font=("Courier New", 9), fg="#555577", bg="#1a1a2e").pack(anchor=tk.W)

        self.log_text = tk.Text(log_frame, height=5, width=65,
                                font=("Courier New", 9),
                                bg="#0a0a1a", fg="#a8dadc",
                                state=tk.DISABLED, relief=tk.FLAT)
        self.log_text.pack(fill=tk.X)

        # Barra inferior con acciones globales
        bot = tk.Frame(root, bg="#16213e", pady=6)
        bot.pack(fill=tk.X)

        tk.Button(bot, text="💾 GUARDAR CSV [Ctrl+S]",
                  command=self._guardar_csv,
                  font=("Courier New", 9), bg="#1a6b3c", fg="white",
                  relief=tk.FLAT, padx=10, cursor="hand2").pack(side=tk.LEFT, padx=10)

        tk.Button(bot, text="↩ DESHACER [Ctrl+Z]",
                  command=self._deshacer,
                  font=("Courier New", 9), bg="#5a3e00", fg="#ffcc44",
                  relief=tk.FLAT, padx=10, cursor="hand2").pack(side=tk.LEFT, padx=5)

        tk.Button(bot, text="📁 Cambiar carpetas",
                  command=self._cambiar_carpetas,
                  font=("Courier New", 9), bg="#333355", fg="#a8dadc",
                  relief=tk.FLAT, padx=10, cursor="hand2").pack(side=tk.RIGHT, padx=10)

        # Keybindings
        root.bind("<Return>",     lambda e: self._confirmar())
        root.bind("<Escape>",     lambda e: self._saltar())
        root.bind("<Left>",       lambda e: self._anterior())
        root.bind("<Right>",      lambda e: self._siguiente())
        root.bind("<Control-z>",  lambda e: self._deshacer())
        root.bind("<Control-s>",  lambda e: self._guardar_csv())
        root.bind("<space>",      lambda e: self._limpiar_campo())
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── IMAGEN ───────────────────────────────────────────────────
    def _mostrar_imagen(self):
        if not self._ui_lista:  # ← GUARD: ignorar llamadas antes de que la UI esté lista
            return

        if self.idx >= len(self.imagenes):
            self._fin()
            return

        path = self.imagenes[self.idx]
        self.lbl_archivo.config(text=os.path.basename(path))

        try:
            img = Image.open(path).convert("RGB")
            # Contraste
            img = ImageEnhance.Contrast(img).enhance(self.contraste)
            # Zoom
            w, h = img.size
            nw, nh = max(1, int(w * self.zoom)), max(1, int(h * self.zoom))
            img = img.resize((nw, nh), Image.NEAREST)

            # Centrar en canvas
            cw, ch = 500, 120
            x0 = max(0, (cw - nw) // 2)
            y0 = max(0, (ch - nh) // 2)

            self.canvas.config(width=max(cw, nw + 20), height=max(ch, nh + 20))
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(x0, y0, anchor=tk.NW, image=self.photo)
        except Exception as e:
            self.canvas.delete("all")
            self.canvas.create_text(250, 60, text=f"Error: {e}",
                                    fill="#e94560", font=("Courier New", 10))

        # Prellenar con etiqueta existente si la hay
        ya = self.labels.get(path, "")
        self.var_texto.set("" if ya in ("SKIP", "") else ya)
        self.entry.focus_set()
        self.entry.icursor(tk.END)
        self._on_texto_cambio()

    def _on_zoom(self, val):
        self.zoom = max(1, float(val))
        self._mostrar_imagen()

    def _on_contraste(self, val):
        self.contraste = float(val)
        self._mostrar_imagen()

    # ── VALIDACIÓN ───────────────────────────────────────────────
    def _on_texto_cambio(self, *_):
        if not self._ui_lista:  # ← GUARD
            return
        txt = self.var_texto.get()
        chars_validos = all(c in CHARSET for c in txt)
        longitud_ok   = len(txt) == LONGITUD_CAPTCHA

        if longitud_ok and chars_validos:
            self.lbl_valido.config(text="✓", fg="#00cc66")
            self.entry.config(fg="#00cc66")
        elif txt == "":
            self.lbl_valido.config(text="", fg="#a8dadc")
            self.entry.config(fg="#e2e2e2")
        else:
            self.lbl_valido.config(text=f"{len(txt)}/5", fg="#ffcc44")
            self.entry.config(fg="#ffcc44")

    def _texto_es_valido(self):
        txt = self.var_texto.get()
        return (len(txt) == LONGITUD_CAPTCHA and
                all(c in CHARSET for c in txt))

    # ── ACCIONES ─────────────────────────────────────────────────
    def _confirmar(self):
        if not self._texto_es_valido():
            self.lbl_valido.config(text="⚠ 5 chars alfanuméricos", fg="#e94560")
            self.entry.config(fg="#e94560")
            return

        path  = self.imagenes[self.idx]
        texto = self.var_texto.get()

        # Guardar historial para deshacer
        anterior = self.labels.get(path)
        self.historial.append((path, anterior))

        self.labels[path] = texto
        self._log(f"✓ [{self.idx+1}/{len(self.imagenes)}] {os.path.basename(path)} → {texto}")
        self._siguiente()
        self._guardar_csv_silencioso()
        self._actualizar_stats()

    def _saltar(self):
        path = self.imagenes[self.idx]
        self.labels[path] = "SKIP"
        self._log(f"⊘ [{self.idx+1}] {os.path.basename(path)} → SKIP")
        self._siguiente()
        self._actualizar_stats()

    def _siguiente(self):
        if self.idx < len(self.imagenes) - 1:
            self.idx += 1
        self._mostrar_imagen()

    def _anterior(self):
        if self.idx > 0:
            self.idx -= 1
        self._mostrar_imagen()

    def _deshacer(self):
        if not self.historial:
            return
        path, valor_ant = self.historial.pop()
        if valor_ant is None:
            self.labels.pop(path, None)
        else:
            self.labels[path] = valor_ant
        # Ir a esa imagen
        try:
            self.idx = self.imagenes.index(path)
        except ValueError:
            pass
        self._mostrar_imagen()
        self._actualizar_stats()
        self._log(f"↩ Deshecho: {os.path.basename(path)}")

    def _limpiar_campo(self):
        self.var_texto.set("")
        self.entry.focus_set()

    def _cambiar_carpetas(self):
        nueva = filedialog.askdirectory(title="Selecciona carpeta raíz")
        if nueva:
            global CARPETAS_FUENTE
            CARPETAS_FUENTE = [
                os.path.join(nueva, "captcha_ok"),
                os.path.join(nueva, "captcha_fails"),
                nueva,
            ]
            self.imagenes = cargar_imagenes(CARPETAS_FUENTE)
            self.idx = 0
            self._ir_al_primer_pendiente()
            self._mostrar_imagen()
            self._actualizar_stats()

    # ── CSV ──────────────────────────────────────────────────────
    def _guardar_csv(self, _=None):
        self._guardar_csv_silencioso()
        messagebox.showinfo("Guardado", f"✅ {LABELS_CSV} actualizado\n"
                            f"{len(self.labels)} etiquetas guardadas.")

    def _guardar_csv_silencioso(self):
        with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ruta", "texto"])
            for ruta, txt in sorted(self.labels.items()):
                w.writerow([ruta, txt])

    # ── ESTADÍSTICAS ─────────────────────────────────────────────
    def _actualizar_stats(self):
        total   = len(self.imagenes)
        etiq    = sum(1 for v in self.labels.values() if v != "SKIP")
        skipped = sum(1 for v in self.labels.values() if v == "SKIP")
        pend    = total - len(self.labels)
        pct     = etiq / max(total, 1) * 100

        self.lbl_stats.config(
            text=f"Total:{total}  ✓:{etiq}  ⊘:{skipped}  Pend:{pend}  {pct:.1f}%"
        )
        self.progress["maximum"] = total
        self.progress["value"]   = etiq + skipped

    # ── LOG ──────────────────────────────────────────────────────
    def _log(self, msg):
        self.log_text.config(state=tk.NORMAL)
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"{ts}  {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    # ── NAVEGACIÓN ───────────────────────────────────────────────
    def _ir_al_primer_pendiente(self):
        for i, p in enumerate(self.imagenes):
            if p not in self.labels:
                self.idx = i
                return
        self.idx = 0

    def _fin(self):
        self._guardar_csv_silencioso()
        messagebox.showinfo(
            "¡Completado!",
            f"Todas las imágenes han sido etiquetadas.\n"
            f"CSV guardado en: {LABELS_CSV}"
        )

    def _on_close(self):
        self._guardar_csv_silencioso()
        self.root.destroy()


# ──────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("╔═══════════════════════════════════════════════╗")
    print("║  ETIQUETADOR MANUAL DE CAPTCHAS v1.0          ║")
    print("║  Enter=confirmar  Esc=skip  ←/→=navegar       ║")
    print("║  Ctrl+Z=deshacer  Ctrl+S=guardar              ║")
    print("╚═══════════════════════════════════════════════╝")

    # Verificar dependencias
    try:
        from PIL import Image
    except ImportError:
        print("❌ Falta Pillow: pip install pillow")
        exit(1)

    root = tk.Tk()

    # Estilo ttk oscuro
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("Horizontal.TScale",
                    background="#1a1a2e", troughcolor="#0f3460",
                    sliderrelief="flat")
    style.configure("Horizontal.TProgressbar",
                    background="#e94560", troughcolor="#0f3460")

    app = Etiquetador(root)
    root.mainloop()

    print(f"\n✅ Sesión terminada. Labels en: {LABELS_CSV}")
