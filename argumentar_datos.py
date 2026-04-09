"""
╔══════════════════════════════════════════════════════════════════╗
║     AUGMENTACIÓN DE DATOS — Captchas Registraduría v1.0         ║
║  Uso: python 2_augmentar_datos.py                               ║
║  Entrada: labels.csv  (generado por 1_etiquetador_gui.py)       ║
║  Salida:  dataset/train/  dataset/val/  dataset/labels_aug.csv  ║
╚══════════════════════════════════════════════════════════════════╝

Técnicas de augmentación específicas para este captcha:
  • Rotación leve ±6°
  • Ruido gaussiano y sal/pimienta
  • Desenfoque bilateral y gaussiano
  • Ajuste de brillo/contraste/gamma
  • Escalado horizontal
  • Erosión/dilatación morfológica
  • Adición de línea diagonal sintética (simula el trazo original)
  • Inversión de fondo (claro↔oscuro)
  • Deformación elástica
  • Shear horizontal

Factor de multiplicación: por defecto 10× (2000 → 20000 imágenes)
"""

import os
import csv
import cv2
import numpy as np
import random
import shutil
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ──────────────────────────────────────────────────────────────────
LABELS_CSV      = "labels.csv"
DIR_SALIDA      = "dataset"
FACTOR_AUG      = 10          # cuántas versiones augmentadas por imagen original
SPLIT_VAL       = 0.15        # 15% para validación
ANCHO_STD       = 200         # ancho estándar de redimensionado
ALTO_STD        = 60          # alto estándar de redimensionado
SEED             = 42
INCLUIR_ORIGINAL = True       # incluir original sin augmentar

random.seed(SEED)
np.random.seed(SEED)

# ──────────────────────────────────────────────────────────────────
# TÉCNICAS DE AUGMENTACIÓN
# ──────────────────────────────────────────────────────────────────

def aug_rotar(img, max_deg=6):
    """Rotación leve, característica de este captcha."""
    ang = random.uniform(-max_deg, max_deg)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), ang, 1.0)
    return cv2.warpAffine(img, M, (w, h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def aug_ruido_gaussiano(img, sigma_max=15):
    sigma = random.uniform(2, sigma_max)
    ruido = np.random.normal(0, sigma, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + ruido, 0, 255).astype(np.uint8)


def aug_sal_pimienta(img, p=0.03):
    out = img.copy()
    mask_sal     = np.random.random(img.shape[:2]) < p / 2
    mask_pimienta = np.random.random(img.shape[:2]) < p / 2
    out[mask_sal]     = 255
    out[mask_pimienta] = 0
    return out


def aug_desenfoque(img):
    tipo = random.choice(["gauss", "bilateral", "median"])
    if tipo == "gauss":
        k = random.choice([3, 5])
        return cv2.GaussianBlur(img, (k, k), 0)
    elif tipo == "bilateral":
        return cv2.bilateralFilter(img, 7, 50, 50)
    else:
        return cv2.medianBlur(img, 3)


def aug_brillo_contraste(img):
    alpha = random.uniform(0.7, 1.5)   # contraste
    beta  = random.randint(-30, 30)    # brillo
    return np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)


def aug_gamma(img):
    gamma = random.uniform(0.5, 1.8)
    lut   = np.array([((i/255.0)**gamma)*255 for i in range(256)], np.uint8)
    return cv2.LUT(img, lut)


def aug_escala_horizontal(img, min_s=0.85, max_s=1.15):
    """Estira o comprime horizontalmente."""
    h, w = img.shape[:2]
    s  = random.uniform(min_s, max_s)
    nw = max(10, int(w * s))
    return cv2.resize(img, (nw, h), interpolation=cv2.INTER_LINEAR)


def aug_erosion_dilatacion(img):
    op   = random.choice(["erode", "dilate"])
    k_sz = random.choice([2, 3])
    k    = cv2.getStructuringElement(cv2.MORPH_RECT, (k_sz, k_sz))
    if op == "erode":
        return cv2.erode(img, k, iterations=1)
    else:
        return cv2.dilate(img, k, iterations=1)


def aug_linea_diagonal(img):
    """
    Agrega una línea diagonal sintética similar a la que aparece en el captcha real.
    Importante para que el modelo aprenda a ignorarla.
    """
    out = img.copy()
    h, w = img.shape[:2]
    x1 = random.randint(0, int(w * 0.2))
    y1 = random.randint(int(h * 0.1), int(h * 0.4))
    x2 = random.randint(int(w * 0.8), w - 1)
    y2 = random.randint(int(h * 0.5), int(h * 0.9))
    color = random.randint(80, 180)
    grosor = random.choice([1, 2])
    if len(out.shape) == 2:
        cv2.line(out, (x1, y1), (x2, y2), color, grosor)
    else:
        cv2.line(out, (x1, y1), (x2, y2), (color, color, color), grosor)
    return out


def aug_invertir_fondo(img):
    """Invierte la imagen: simula fondo oscuro ↔ claro."""
    return cv2.bitwise_not(img)


def aug_shear(img, max_shear=0.15):
    """Shear horizontal."""
    h, w = img.shape[:2]
    s = random.uniform(-max_shear, max_shear)
    M = np.float32([[1, s, 0], [0, 1, 0]])
    nw = int(w + abs(s) * h)
    return cv2.warpAffine(img, M, (nw, h),
                          borderMode=cv2.BORDER_REPLICATE)


def aug_deformacion_elastica(img, alpha=8, sigma=3):
    """Deformación elástica leve — simula variación de fuente."""
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur(
        np.random.randn(h, w).astype(np.float32),
        (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(
        np.random.randn(h, w).astype(np.float32),
        (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    mapx = (x + dx).astype(np.float32)
    mapy = (y + dy).astype(np.float32)
    return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def aug_perspectiva(img, max_shift=5):
    """Leve transformación de perspectiva."""
    h, w = img.shape[:2]
    s = max_shift
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst = np.float32([
        [random.randint(0,s), random.randint(0,s)],
        [w - random.randint(0,s), random.randint(0,s)],
        [w - random.randint(0,s), h - random.randint(0,s)],
        [random.randint(0,s), h - random.randint(0,s)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h),
                               borderMode=cv2.BORDER_REPLICATE)


# ──────────────────────────────────────────────────────────────────
# PIPELINE DE AUGMENTACIÓN
# ──────────────────────────────────────────────────────────────────

# Lista de augmentaciones con sus pesos (probabilidad de aplicarse)
AUGMENTACIONES = [
    (aug_rotar,             0.90),
    (aug_ruido_gaussiano,   0.60),
    (aug_sal_pimienta,      0.40),
    (aug_desenfoque,        0.50),
    (aug_brillo_contraste,  0.70),
    (aug_gamma,             0.50),
    (aug_escala_horizontal, 0.40),
    (aug_erosion_dilatacion,0.40),
    (aug_linea_diagonal,    0.70),   # alta proba — es rasgo distintivo del captcha
    (aug_invertir_fondo,    0.30),
    (aug_shear,             0.35),
    (aug_deformacion_elastica, 0.50),
    (aug_perspectiva,       0.30),
]


def augmentar_imagen(img, n_aug=FACTOR_AUG):
    """
    Genera n_aug versiones augmentadas de img.
    Cada versión aplica un subconjunto aleatorio de transformaciones.
    """
    variantes = []
    for _ in range(n_aug):
        out = img.copy()
        # Siempre al menos 2, máximo 5 augmentaciones por imagen
        n_ops = random.randint(2, 5)
        ops_seleccionadas = []
        for fn, prob in AUGMENTACIONES:
            if random.random() < prob:
                ops_seleccionadas.append(fn)
        random.shuffle(ops_seleccionadas)
        for fn in ops_seleccionadas[:n_ops]:
            try:
                out = fn(out)
            except Exception:
                pass
        variantes.append(out)
    return variantes


def normalizar_imagen(img):
    """Redimensiona al tamaño estándar y convierte a escala de grises."""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (ANCHO_STD, ALTO_STD),
                     interpolation=cv2.INTER_LANCZOS4)
    return img


# ──────────────────────────────────────────────────────────────────
# PROCESO PRINCIPAL
# ──────────────────────────────────────────────────────────────────

def cargar_labels(csv_path):
    entradas = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ruta  = row.get("ruta", row.get("path", "")).strip()
            texto = row.get("texto", row.get("label", "")).strip()
            if ruta and texto and texto != "SKIP" and len(texto) == 5:
                entradas.append((ruta, texto))
    return entradas


def procesar(labels_csv=LABELS_CSV, dir_salida=DIR_SALIDA,
             factor=FACTOR_AUG, split_val=SPLIT_VAL):

    print("╔═══════════════════════════════════════════════════╗")
    print("║  AUGMENTACIÓN DE DATOS — Captchas v1.0            ║")
    print("╚═══════════════════════════════════════════════════╝")

    # Cargar etiquetas
    if not os.path.exists(labels_csv):
        print(f"❌ No se encontró {labels_csv}. Ejecuta primero el etiquetador.")
        return

    entradas = cargar_labels(labels_csv)
    print(f"\n  📋 Imágenes etiquetadas cargadas: {len(entradas)}")

    if not entradas:
        print("❌ Sin entradas válidas.")
        return

    # Crear estructura de directorios
    dir_train = os.path.join(dir_salida, "train")
    dir_val   = os.path.join(dir_salida, "val")
    os.makedirs(dir_train, exist_ok=True)
    os.makedirs(dir_val,   exist_ok=True)

    # Split train/val
    random.shuffle(entradas)
    n_val    = max(1, int(len(entradas) * split_val))
    val_set  = set(e[0] for e in entradas[:n_val])
    train_set = set(e[0] for e in entradas[n_val:])

    print(f"  🔀 Train: {len(train_set)} imgs  |  Val: {len(val_set)} imgs")
    print(f"  🔢 Factor augmentación: ×{factor}")
    print(f"  📐 Tamaño normalizado: {ANCHO_STD}×{ALTO_STD}px\n")

    registros_train = []
    registros_val   = []

    total = len(entradas)
    ok    = 0
    err   = 0

    for i, (ruta, texto) in enumerate(entradas):
        if not os.path.exists(ruta):
            print(f"  ⚠️  No existe: {ruta}")
            err += 1
            continue

        img = cv2.imread(ruta)
        if img is None:
            print(f"  ⚠️  No se puede leer: {ruta}")
            err += 1
            continue

        es_val   = ruta in val_set
        dir_dest = dir_val if es_val else dir_train
        registros = registros_val if es_val else registros_train

        # Imagen original normalizada
        if INCLUIR_ORIGINAL:
            img_norm  = normalizar_imagen(img)
            nombre    = f"orig_{i:06d}_{texto}.png"
            dest_path = os.path.join(dir_dest, nombre)
            cv2.imwrite(dest_path, img_norm)
            registros.append((dest_path, texto))

        # Augmentaciones (solo en train para evitar leakage)
        if not es_val:
            variantes = augmentar_imagen(img, n_aug=factor)
            for j, v in enumerate(variantes):
                v_norm    = normalizar_imagen(v)
                nombre    = f"aug_{i:06d}_{j:03d}_{texto}.png"
                dest_path = os.path.join(dir_train, nombre)
                cv2.imwrite(dest_path, v_norm)
                registros_train.append((dest_path, texto))

        ok += 1

        if (i + 1) % 50 == 0 or (i + 1) == total:
            barra = "█" * int((i+1)/total*40)
            print(f"  [{barra:<40}] {i+1}/{total}", end="\r")

    print()

    # Guardar CSVs de train y val
    _guardar_csv(registros_train,
                 os.path.join(dir_salida, "labels_train.csv"))
    _guardar_csv(registros_val,
                 os.path.join(dir_salida, "labels_val.csv"))

    # CSV combinado
    _guardar_csv(registros_train + registros_val,
                 os.path.join(dir_salida, "labels_aug.csv"))

    # Estadísticas de distribución de caracteres
    _estadisticas_distribucion(registros_train + registros_val,
                                dir_salida)

    print(f"\n  ✅ Procesadas: {ok}")
    print(f"  ❌ Errores: {err}")
    print(f"  🖼  Train: {len(registros_train)} imágenes")
    print(f"  🖼  Val:   {len(registros_val)} imágenes")
    print(f"  📁 Salida: {dir_salida}/")
    print(f"  📋 CSVs:   labels_train.csv, labels_val.csv, labels_aug.csv")


def _guardar_csv(registros, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ruta", "texto"])
        for ruta, texto in registros:
            w.writerow([ruta, texto])
    print(f"  💾 {path} ({len(registros)} filas)")


def _estadisticas_distribucion(registros, dir_salida):
    """Genera un reporte de distribución de caracteres."""
    from collections import Counter
    freq = Counter()
    for _, texto in registros:
        for c in texto:
            freq[c] += 1

    rpt_path = os.path.join(dir_salida, "distribucion_chars.txt")
    with open(rpt_path, "w", encoding="utf-8") as f:
        f.write("Distribución de caracteres en el dataset\n")
        f.write("=" * 40 + "\n")
        total = sum(freq.values())
        for char, cnt in sorted(freq.items(), key=lambda x: -x[1]):
            barra = "█" * int(cnt / max(freq.values()) * 30)
            f.write(f"  {char}  {barra:<30}  {cnt:>6}  ({cnt/total*100:.1f}%)\n")
    print(f"  📊 Distribución chars: {rpt_path}")


# ──────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Augmentación de captchas")
    parser.add_argument("--labels",  default=LABELS_CSV,  help="CSV de etiquetas")
    parser.add_argument("--salida",  default=DIR_SALIDA,  help="Carpeta de salida")
    parser.add_argument("--factor",  type=int, default=FACTOR_AUG,
                        help="Factor de multiplicación (default 10)")
    parser.add_argument("--val",     type=float, default=SPLIT_VAL,
                        help="Fracción de validación (default 0.15)")
    args = parser.parse_args()

    procesar(labels_csv=args.labels,
             dir_salida=args.salida,
             factor=args.factor,
             split_val=args.val)