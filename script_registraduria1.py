"""
CONSULTA AUTOMÁTICA REGISTRADURÍA v9.1 — SCRIPT COMPLETO
═══════════════════════════════════════════════════════
CORRECCIONES v9.1 (sobre v9):
  [FIX 1] limpiar_texto: eliminado B→8 (causaba falsos positivos frecuentes)
  [FIX 2] boost dark subido 0.18→0.30, boost especiales 0.05→0.08
  [FIX 3] eliminar_linea_morfo: kernel (25×3)→(35×2) más selectivo
  [FIX 4] CONF_MIN bajado 0.10→0.05
  [FIX 5] for boost en resolver_captcha corregido (estaba fuera de función)
"""

import time
import re
import json
import os
import shutil
import random
import ssl
import urllib3
import math
from datetime import datetime

import cv2
import easyocr
import numpy as np
import openpyxl
import requests
import chromedriver_autoinstaller

from openpyxl.styles import Font, PatternFill
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════
# CONFIGURACIÓN  ←  editar antes de ejecutar
# ══════════════════════════════════════════════════════════════════

URL           = "https://consultasrc.registraduria.gov.co:28080/ProyectoSCCRC/"
EXCEL_PATH    = r"C:\Users\Funcionario\OneDrive - SENA\Escritorio\modelo entrenado captcha\Revision fichas Complementaria v1.xlsx"
HOJA_DATOS    = "AprendicesValidados"
CARPETA_FAILS = "captcha_fails"
CARPETA_OK    = "captcha_ok"

TAMANIO_GRUPO = 10
MAX_INTENTOS  = 4
LIMITE        = None

# [FIX 4] bajado de 0.10 → 0.05
CONF_MIN = 0.05

LONG_MIN_ESPERADA = 5
LONG_MAX_ESPERADA = 7

# ══════════════════════════════════════════════════════════════════
# SETUP
# ══════════════════════════════════════════════════════════════════

ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
os.makedirs(CARPETA_FAILS, exist_ok=True)
os.makedirs(CARPETA_OK,    exist_ok=True)

reader = easyocr.Reader(['en'], gpu=False)

_OK_FILL  = PatternFill("solid", fgColor="C6EFCE")
_NOK_FILL = PatternFill("solid", fgColor="FFEB9C")
_ERR_FILL = PatternFill("solid", fgColor="FFC7CE")
_OK_FONT  = Font(bold=True,  color="276221", name="Arial", size=9)
_NOK_FONT = Font(bold=False, color="9C5700", name="Arial", size=9)
_ERR_FONT = Font(bold=False, color="9C0006", name="Arial", size=9)


# ══════════════════════════════════════════════════════════════════
# LIMPIEZA DE TEXTO
# ══════════════════════════════════════════════════════════════════

def limpiar_texto(texto):
    """
    [FIX 1] Eliminado B→8: causaba falsos positivos frecuentes.
    EasyOCR moderno distingue B de 8 mejor que este reemplazo fijo.
    Se mantienen solo los casos con error casi universal:
      O→0, I→1, l→1, S→5
    Nota: T→7 se maneja en limpiar_resultado_ocr() por contexto.
    """
    reemplazos = {
        "O": "0", "o": "0",
        "I": "1", "l": "1",
        "S": "5", "s": "5",
        # "B": "8", "T": "7"  ← NO: causarían falsos positivos en letras reales
    }
    return "".join(reemplazos.get(c, c) for c in texto)


# ══════════════════════════════════════════════════════════════════
# ESTADÍSTICAS
# ══════════════════════════════════════════════════════════════════

class EstadisticasCaptcha:
    VARIANTES = [
        "full_otsu", "full_gray", "full_bil", "full_clahe",
        "full_sharp", "full_deskew", "full_thick",
        "roi_otsu", "roi_gray", "roi_bil", "roi_t70",
        "roi_clahe", "roi_sharp", "roi_noline", "roi_cc", "roi_thick",
        "dark_gamma", "dark_clahe", "dark_inv_sharp", "dark_adaptive",
    ]

    def __init__(self):
        self.inicio         = datetime.now()
        self.total          = 0
        self.captcha_ok     = 0
        self.captcha_fail   = 0
        self.sin_resultado  = 0
        self.var_hits       = {v: {"ok": 0, "total": 0} for v in self.VARIANTES}
        self.intentos_total = 0
        self.tiempos        = []
        self.grupos         = []
        self._grupo_actual  = self._nuevo_grupo(1)
        self.log            = []

    @staticmethod
    def _nuevo_grupo(numero):
        return {
            "grupo": numero, "inicio": datetime.now().strftime("%H:%M:%S"),
            "total": 0, "captcha_ok": 0, "captcha_fail": 0,
            "sin_resultado": 0, "intentos": 0, "tiempos": [], "estados": {},
        }

    def registrar(self, doc, captcha_leido, variante, captcha_aceptado,
                  tiempo_seg, estado, intentos):
        self.total          += 1
        self.intentos_total += intentos
        if captcha_aceptado:
            self.captcha_ok += 1
            self.tiempos.append(tiempo_seg)
            if variante in self.var_hits:
                self.var_hits[variante]["ok"] += 1
        else:
            self.captcha_fail += 1
        if variante in self.var_hits:
            self.var_hits[variante]["total"] += 1
        if estado == "NO ENCONTRADO":
            self.sin_resultado += 1

        g = self._grupo_actual
        g["total"]          += 1
        g["intentos"]       += intentos
        g["tiempos"].append(tiempo_seg)
        g["estados"][estado] = g["estados"].get(estado, 0) + 1
        if captcha_aceptado: g["captcha_ok"]  += 1
        else:                g["captcha_fail"] += 1
        if estado == "NO ENCONTRADO": g["sin_resultado"] += 1

        self.log.append({
            "ts": datetime.now().strftime("%H:%M:%S"), "grupo": g["grupo"],
            "doc": doc, "captcha": captcha_leido, "variante": variante,
            "captcha_ok": captcha_aceptado, "intentos": intentos,
            "tiempo_seg": round(tiempo_seg, 2), "estado": estado,
        })

    def cerrar_grupo(self):
        g   = self._grupo_actual
        n   = g["total"] or 1
        pct = g["captcha_ok"] / n * 100
        t   = sum(g["tiempos"]) / len(g["tiempos"]) if g["tiempos"] else 0
        print(f"\n  ┌─── RESUMEN GRUPO {g['grupo']:>3}  "
              f"({g['inicio']} → {datetime.now().strftime('%H:%M:%S')}) ───┐")
        print(f"  │  Docs: {g['total']:>3}  │  "
              f"Captcha OK: {pct:5.1f}% ({g['captcha_ok']}/{g['total']})  │  "
              f"Fail: {g['captcha_fail']}")
        print(f"  │  Sin resultado: {g['sin_resultado']}  │  "
              f"Intentos prom: {g['intentos']/n:.2f}  │  "
              f"Tiempo prom: {t:.1f}s")
        print(f"  │  Estados: {g['estados']}")
        print(f"  └──────────────────────────────────────────────────────────┘")
        self.grupos.append({
            "grupo": g["grupo"], "inicio": g["inicio"],
            "fin": datetime.now().strftime("%H:%M:%S"),
            "total": g["total"], "captcha_ok": g["captcha_ok"],
            "captcha_fail": g["captcha_fail"], "tasa_captcha": round(pct, 2),
            "sin_resultado": g["sin_resultado"],
            "intentos_prom": round(g["intentos"] / n, 3),
            "tiempo_prom": round(t, 2), "estados": g["estados"],
        })
        self._grupo_actual = self._nuevo_grupo(g["grupo"] + 1)

    def imprimir_global(self, parcial=False):
        n     = self.total or 1
        min_t = (datetime.now() - self.inicio).seconds // 60
        titulo = "RESUMEN PARCIAL" if parcial else "RESUMEN FINAL"
        print(f"\n{'═'*62}")
        print(f"  {titulo} — {self.total} docs | {min_t} min")
        print(f"{'═'*62}")
        print(f"  Captcha aceptado:     {self.captcha_ok/n*100:5.1f}%")
        print(f"  Captcha rechazado:    {self.captcha_fail/n*100:5.1f}%")
        print(f"  Sin resultado portal: {self.sin_resultado/n*100:5.1f}%")
        print(f"  Intentos promedio:    {self.intentos_total/n:.2f}")
        if self.tiempos:
            print(f"  Tiempo prom. (ok):    "
                  f"{sum(self.tiempos)/len(self.tiempos):.1f}s")
        if self.grupos:
            print(f"\n  Efectividad captcha por grupo:")
            print(f"  {'Grp':>4}  {'Docs':>4}  {'OK%':>6}  "
                  f"{'Fail':>4}  {'Intentos':>8}  {'t(s)':>5}")
            print(f"  {'─'*48}")
            for g in self.grupos:
                print(f"  {g['grupo']:>4}  {g['total']:>4}  "
                      f"{g['tasa_captcha']:>5.1f}%  {g['captcha_fail']:>4}  "
                      f"{g['intentos_prom']:>8.2f}  {g['tiempo_prom']:>5.1f}")
        print(f"\n  Variantes OCR (mejor → peor):")
        for v, d in sorted(self.var_hits.items(),
                           key=lambda x: x[1]["ok"], reverse=True):
            if d["total"] == 0:
                continue
            pct = d["ok"] / d["total"] * 100
            bar = "█" * int(pct / 5)
            tag = (" ← dark" if v.startswith("dark")
                   else " ← roi" if v.startswith("roi") else "")
            print(f"    {v:<18} {bar:<20} {pct:5.1f}%  "
                  f"({d['ok']}/{d['total']}){tag}")
        print(f"{'═'*62}\n")

    def guardar_json(self, path="stats_captcha.json"):
        n = self.total or 1
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "resumen": {
                    "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "total": self.total, "captcha_ok": self.captcha_ok,
                    "captcha_fail": self.captcha_fail,
                    "sin_resultado": self.sin_resultado,
                    "tasa_exito_pct": round(self.captcha_ok / n * 100, 2),
                    "intentos_prom": round(self.intentos_total / n, 3),
                    "tiempo_prom_seg": (round(sum(self.tiempos) /
                                        len(self.tiempos), 2)
                                       if self.tiempos else 0),
                    "var_hits": self.var_hits,
                },
                "grupos": self.grupos,
                "log": self.log,
            }, f, ensure_ascii=False, indent=2)
        print(f"  📊 stats_captcha.json actualizado")


stats = EstadisticasCaptcha()


# ══════════════════════════════════════════════════════════════════
# DESCARGA DE CAPTCHA
# ══════════════════════════════════════════════════════════════════

def descargar_captcha(driver, pausa_extra=0.0):
    if pausa_extra > 0:
        print(f"  ⏳ Pausa anti-bloqueo: {pausa_extra:.1f}s")
        time.sleep(pausa_extra)
    ts  = str(time.time()).replace(".", "")
    url = (f"https://consultasrc.registraduria.gov.co:28080"
           f"/ProyectoSCCRC/kaptcha.jpg?t={ts}")
    session = requests.Session()
    for c in driver.get_cookies():
        session.cookies.set(c["name"], c["value"])
    try:
        r = session.get(url, verify=False, timeout=10, headers={
            "User-Agent":    driver.execute_script("return navigator.userAgent"),
            "Referer":       URL,
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma":        "no-cache",
        })
        if r.status_code == 200 and len(r.content) > 500:
            with open("captcha_original.png", "wb") as f:
                f.write(r.content)
            print(f"  📥 Captcha OK ({len(r.content)} bytes)")
            return True
    except Exception as e:
        print(f"  ❌ Error descarga captcha: {e}")
    return False


# ══════════════════════════════════════════════════════════════════
# UTILIDADES DE IMAGEN
# ══════════════════════════════════════════════════════════════════

def limpiar_ruido(binaria, min_area=200):
    inv = cv2.bitwise_not(binaria)
    n, labels, cv_stats, _ = cv2.connectedComponentsWithStats(
        inv, connectivity=8)
    clean = np.zeros_like(inv)
    for i in range(1, n):
        if cv_stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255
    return cv2.bitwise_not(clean)


def calcular_factor_escala(w, objetivo=1000):
    return max(1, min(5, round(objetivo / max(w, 1))))


def unsharp_mask(gray, strength=1.5):
    blurred   = cv2.GaussianBlur(gray, (3, 3), 1.0)
    sharpened = cv2.addWeighted(gray, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def normalizar_contraste(gray):
    _p2, _p98 = np.percentile(gray, (2, 98))
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return norm


def resaltar_texto_tophat(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return tophat


def eliminar_linea_morfo(img):
    """
    [FIX 3] Kernel (35×3) → (40×3): aún más selectivo para evitar eliminar partes de letras.
    Solo elimina estructuras muy largas y delgadas, pero con más ancho para preservar letras finas.
    """
    kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 3))
    detectar = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    return cv2.subtract(img, detectar)


# ══════════════════════════════════════════════════════════════════
# DETECCIÓN DE FONDO OSCURO
# ══════════════════════════════════════════════════════════════════

def es_fondo_oscuro(gray):
    p5 = float(np.percentile(gray, 5))
    oscuro = p5 < 30
    print(f"  🎨 p5={p5:.0f} → fondo {'OSCURO' if oscuro else 'CLARO'}")
    return oscuro


# ══════════════════════════════════════════════════════════════════
# ELIMINACIÓN DE LÍNEA DIAGONAL
# ══════════════════════════════════════════════════════════════════

def eliminar_linea_diagonal(gray_inv):
    resultado = gray_inv.copy()
    h, w = gray_inv.shape

    n, labels, cv_stats, _ = cv2.connectedComponentsWithStats(
        gray_inv, connectivity=8)

    for i in range(1, n):
        area = cv_stats[i, cv2.CC_STAT_AREA]
        bw   = cv_stats[i, cv2.CC_STAT_WIDTH]
        bh   = cv_stats[i, cv2.CC_STAT_HEIGHT]

        if area == 0:
            continue

        largo = max(bw, bh)
        ancho = min(bw, bh)

        es_linea = (
            largo > w * 0.60 and  # Aumentado de 0.50 a 0.60 para ser más selectivo
            ancho <= 10 and       # Aumentado de 8 a 10 para no eliminar letras finas como 'l' o '1'
            area < largo * 6      # Aumentado de 5 a 6 para mejor relación
        )

        if es_linea:
            resultado[labels == i] = 0
            print(f"  ✂️  Línea eliminada: area={area} largo={largo} ancho={ancho}")

    return resultado


def eliminar_lineas_hough(binaria):
    h, w = binaria.shape
    limpio = binaria.copy()
    inv    = cv2.bitwise_not(binaria)

    # Parámetros MÁS agresivos para detectar todas las líneas de distracción
    lineas = cv2.HoughLinesP(
        inv,
        rho=1, theta=np.pi / 180,
        threshold=int(w * 0.10),      # Aún más sensible: 0.15 → 0.10
        minLineLength=int(w * 0.25),  # Captar líneas muy cortas: 0.30 → 0.25
        maxLineGap=30,                # Permitir gaps mayores: 25 → 30
    )
    if lineas is not None:
        for seg in lineas:
            x1, y1, x2, y2 = seg[0]
            angulo = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            # Detectar líneas en TODOS los ángulos (incluyendo diagonales fuertes)
            es_ruido = True  # Por defecto asumir que es ruido
            # Solo NO eliminar líneasvertical/horizontal muy exactas (±2°)
            if (angulo < 2 or angulo > 88) or abs(angulo - 90) < 2:
                es_ruido = False  # Podría ser parte de letra
            
            if es_ruido:
                cv2.line(limpio, (x1, y1), (x2, y2), 255, 6)  # Ancho: 5 → 6
    return limpio


def eliminar_lineas_hough_agresivo(binaria):
    """
    Segunda pasada aún MÁS agresiva de eliminación de líneas.
    Detecta incluso líneas muy débiles y fragmentadas.
    """
    h, w = binaria.shape
    limpio = binaria.copy()
    inv    = cv2.bitwise_not(binaria)

    lineas = cv2.HoughLinesP(
        inv,
        rho=1, theta=np.pi / 180,
        threshold=int(w * 0.08),      # Extremadamente sensible
        minLineLength=int(w * 0.20),  # Captar líneas muy fragmentadas
        maxLineGap=35,
    )
    if lineas is not None:
        for seg in lineas:
            x1, y1, x2, y2 = seg[0]
            cv2.line(limpio, (x1, y1), (x2, y2), 255, 7)  # Ancho agresivo
    return limpio


def eliminar_componentes_lineales(binaria):
    """Elimina componentes conectados largos que probablemente son líneas de distracción.

    Funciona bien cuando la línea es gruesa o difusa y no se detecta bien con Hough.
    Busca componentes con gran longitud en una dirección y los borra totalmente.
    """
    h, w = binaria.shape
    inv = cv2.bitwise_not(binaria)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    limpio = binaria.copy()

    for i in range(1, n_labels):
        x, y, ww, hh, area = stats[i]
        if area < 1500:
            continue

        # Para ser considerada línea, debe ser larga en una dirección y relativamente delgada.
        longitud = max(ww, hh)
        grosor = min(ww, hh)

        # Requerir que la componente cubra al menos un 60% del ancho o alto de la imagen.
        if longitud < max(w, h) * 0.6:
            continue

        # Descartar componentes demasiado gruesas (posible letra grande).
        if grosor > max(w, h) * 0.2:
            continue

        limpio[labels == i] = 255

    return limpio


# ══════════════════════════════════════════════════════════════════
# DESKEW
# ══════════════════════════════════════════════════════════════════

def deskew(gray):
    _, thresh = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    lineas = cv2.HoughLines(thresh, 1, np.pi / 180, threshold=40)
    if lineas is None:
        return gray

    angulos_cand = []
    for lin in lineas[:40]:
        _, theta = lin[0]
        angulo = math.degrees(theta) - 90
        if abs(angulo) < 15:
            angulos_cand.append(angulo)

    if len(angulos_cand) < 3:
        return gray

    angulo_medio = float(np.median(angulos_cand))

    if abs(angulo_medio) < 3.0:
        return gray

    concordantes = sum(1 for a in angulos_cand
                       if abs(a - angulo_medio) < 5.0)
    if concordantes < 5:
        print(f"  📐 Deskew ignorado: {angulo_medio:.1f}° "
              f"({concordantes} concordantes, mínimo 5)")
        return gray

    angulo_medio = max(-10.0, min(10.0, angulo_medio))
    print(f"  📐 Deskew: {angulo_medio:.1f}° ({concordantes} concordantes)")
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angulo_medio, 1.0)
    return cv2.warpAffine(gray, M, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


# ══════════════════════════════════════════════════════════════════
# ROI DINÁMICO
# ══════════════════════════════════════════════════════════════════

def penalizar_texto_raro(texto):
    penal = 1.0

    # caracteres problemáticos en captcha real
    if "H" in texto:
        penal -= 0.15
    if "I" in texto:
        penal -= 0.15
    if "1" in texto:
        penal -= 0.10

    # combinaciones raras
    if re.search(r"[A-Z]{3,}", texto):  # muchas letras seguidas raras
        penal -= 0.05

    return max(penal, 0.6)

def calcular_roi_dinamico(gray):
    h = gray.shape[0]
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if contornos:
        ys = [cv2.boundingRect(c)[1]
              for c in contornos if cv2.contourArea(c) > 80]
        if ys:
            return max(min(ys) + 12, int(h * 0.20))
    return int(h * 0.28)


# ══════════════════════════════════════════════════════════════════
# VARIANTES PARA FONDO OSCURO
# ══════════════════════════════════════════════════════════════════

def variantes_fondo_oscuro(gray_original, fx, min_area=250):
    variantes = {}

    gray_scaled = cv2.resize(gray_original, None, fx=fx, fy=fx,
                             interpolation=cv2.INTER_CUBIC)
    gray = normalizar_contraste(gray_scaled)

    # ── 1. dark_gamma ─────────────────────────────────────────────
    gray_tophat = resaltar_texto_tophat(gray)
    gamma    = 0.45
    lut      = np.array([((i / 255.0) ** gamma) * 255
                         for i in range(256)], dtype=np.uint8)
    gam      = cv2.LUT(gray_tophat, lut)
    gam_inv  = cv2.bitwise_not(gam)
    _, g_ot  = cv2.threshold(gam_inv, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    g_limpio = limpiar_ruido(g_ot, min_area)
    g_limpio = eliminar_linea_morfo(g_limpio)
    inv_para_morfo = cv2.bitwise_not(g_limpio)
    inv_sin_linea  = eliminar_linea_diagonal(inv_para_morfo)
    variantes["dark_gamma"] = eliminar_lineas_hough(
        cv2.bitwise_not(inv_sin_linea))

    # ── 2. dark_clahe ─────────────────────────────────────────────
    bgr_tmp  = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    lab      = cv2.cvtColor(bgr_tmp, cv2.COLOR_BGR2LAB)
    l, a, b  = cv2.split(lab)
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    l_eq     = clahe.apply(l)
    gray_lab = cv2.cvtColor(
        cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR),
        cv2.COLOR_BGR2GRAY)
    gray_lab_inv = cv2.bitwise_not(gray_lab)
    _, lab_t = cv2.threshold(gray_lab_inv, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lab_t = eliminar_linea_morfo(lab_t)
    variantes["dark_clahe"] = limpiar_ruido(lab_t, min_area)

    # ── 3. dark_inv_sharp ─────────────────────────────────────────
    gray_tophat2 = resaltar_texto_tophat(gray)
    gray_inv     = cv2.bitwise_not(gray_tophat2)
    sharp        = unsharp_mask(gray_inv, strength=2.0)
    _, sh_t      = cv2.threshold(sharp, 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sh_limpio = limpiar_ruido(sh_t, min_area)
    sh_limpio = eliminar_linea_morfo(sh_limpio)
    inv_sh    = cv2.bitwise_not(sh_limpio)
    inv_sh_cl = eliminar_linea_diagonal(inv_sh)
    variantes["dark_inv_sharp"] = eliminar_lineas_hough(
        cv2.bitwise_not(inv_sh_cl))

    # ── 4. dark_adaptive ──────────────────────────────────────────
    gray_inv2 = cv2.bitwise_not(gray)
    adapt     = cv2.adaptiveThreshold(
        gray_inv2, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=4,
    )
    adapt = eliminar_linea_morfo(adapt)
    variantes["dark_adaptive"] = limpiar_ruido(adapt, min_area)

    return variantes


# ══════════════════════════════════════════════════════════════════
# PREPROCESAMIENTO COMPLETO
# ══════════════════════════════════════════════════════════════════

def preprocesar_captcha():
    if not os.path.exists("captcha_original.png"):
        raise ValueError("captcha_original.png no existe")
    if os.path.getsize("captcha_original.png") < 500:
        raise ValueError("captcha_original.png demasiado pequeño")

    img_orig = cv2.imread("captcha_original.png")
    if img_orig is None:
        raise ValueError("No se pudo leer captcha_original.png")

    h, w = img_orig.shape[:2]
    gray_raw = cv2.cvtColor(img_orig, cv2.COLOR_BGR2GRAY)

    fondo_negro = es_fondo_oscuro(gray_raw)
    img_norm = cv2.bitwise_not(img_orig) if fondo_negro else img_orig

    variantes = {}
    clahe_std = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))

    # ── FULL ──────────────────────────────────────────────────────
    fx      = calcular_factor_escala(w, objetivo=1000)
    img_up  = cv2.resize(img_norm, None, fx=fx, fy=fx,
                         interpolation=cv2.INTER_CUBIC)
    gray_up = cv2.cvtColor(img_up, cv2.COLOR_BGR2GRAY)
    print(f"  🔍 Escala ×{fx}  ({w}px → {w*fx}px) | "
          f"{'fondo negro' if fondo_negro else 'fondo claro'}")

    gray_up_norm = normalizar_contraste(gray_up)
    gray_up_th   = resaltar_texto_tophat(gray_up_norm)

    _, otsu = cv2.threshold(gray_up_norm, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    full_otsu = limpiar_ruido(otsu, min_area=400)
    variantes["full_otsu"]  = full_otsu
    variantes["full_gray"]  = gray_up_norm

    # Variante que engrosa letras muy delgadas para facilitar OCR en captchas pequeños
    variantes["full_thick"] = thicken_letters(full_otsu, kernel_size=(2,2), iterations=2)

    bil = cv2.bilateralFilter(gray_up_norm, 9, 75, 75)
    _, bil_t = cv2.threshold(bil, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes["full_bil"]   = limpiar_ruido(bil_t, min_area=400)
    variantes["full_clahe"] = limpiar_ruido(
        clahe_std.apply(gray_up_norm), min_area=400)

    sharp = unsharp_mask(gray_up_th, strength=1.5)
    _, sh_t = cv2.threshold(sharp, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sh_t = eliminar_linea_morfo(sh_t)
    variantes["full_sharp"] = limpiar_ruido(sh_t, min_area=400)

    gray_desk = deskew(gray_up_norm)
    _, desk_t = cv2.threshold(gray_desk, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes["full_deskew"] = limpiar_ruido(desk_t, min_area=400)

    # ── ROI ───────────────────────────────────────────────────────
    gray_norm = cv2.cvtColor(img_norm, cv2.COLOR_BGR2GRAY)
    y0 = calcular_roi_dinamico(gray_norm)
    x0 = int(w * 0.15)
    roi = img_norm[y0:h, x0:w]

    fr     = calcular_factor_escala(roi.shape[1], objetivo=1000)
    roi_up = cv2.resize(roi, None, fx=fr, fy=fr,
                        interpolation=cv2.INTER_CUBIC)
    gr = cv2.cvtColor(roi_up, cv2.COLOR_BGR2GRAY)
    gr = normalizar_contraste(gr)

    _, ro = cv2.threshold(gr, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    roi_otsu = limpiar_ruido(ro, min_area=300)
    variantes["roi_otsu"]  = roi_otsu
    variantes["roi_gray"]  = gr

    # Variante que engrosa letras muy delgadas en ROI
    variantes["roi_thick"] = thicken_letters(roi_otsu, kernel_size=(2,2), iterations=2)

    br = cv2.bilateralFilter(gr, 9, 75, 75)
    _, br_t = cv2.threshold(br, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes["roi_bil"]   = limpiar_ruido(br_t, min_area=300)

    _, t70 = cv2.threshold(gr, 70, 255, cv2.THRESH_BINARY)
    variantes["roi_t70"]   = limpiar_ruido(t70, min_area=300)
    variantes["roi_clahe"] = limpiar_ruido(
        clahe_std.apply(gr), min_area=300)

    sharp_roi = unsharp_mask(gr, strength=1.5)
    _, sharp_roi_t = cv2.threshold(sharp_roi, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    roi_clean = limpiar_ruido(sharp_roi_t, min_area=300)
    roi_clean = eliminar_linea_morfo(roi_clean)

    # Variante enfocada en eliminar líneas largas usando componentes conectados
    roi_cc = eliminar_componentes_lineales(roi_clean)
    variantes["roi_cc"] = roi_cc

    inv_roi   = cv2.bitwise_not(roi_clean)
    inv_roi_c = eliminar_linea_diagonal(inv_roi)
    variantes["roi_sharp"] = eliminar_lineas_hough(
        cv2.bitwise_not(inv_roi_c))

    # ── VARIANTE SIN LÍNEAS (agresiva eliminación Hough) ─────────────────
    roi_noline = gr.copy()
    roi_noline = cv2.bilateralFilter(roi_noline, 9, 75, 75)
    _, roi_noline_t = cv2.threshold(roi_noline, 0, 255,
                                    cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    roi_noline_t = limpiar_ruido(roi_noline_t, min_area=300)
    roi_noline_t = eliminar_lineas_hough(roi_noline_t)  # Primera pasada
    roi_noline_t = eliminar_lineas_hough_agresivo(roi_noline_t)  # Segunda pasada
    variantes["roi_noline"] = roi_noline_t

    # ── VARIANTES DARK ────────────────────────────────────────────
    if fondo_negro:
        print(f"  🌑 Generando 4 variantes dark para fondo negro...")
        gray_roi_orig = cv2.cvtColor(
            img_orig[y0:h, x0:w], cv2.COLOR_BGR2GRAY)
        dark_v = variantes_fondo_oscuro(gray_roi_orig, fx=fr, min_area=250)
        variantes.update(dark_v)

    return variantes


# ══════════════════════════════════════════════════════════════════
# OCR
# ══════════════════════════════════════════════════════════════════

def ocr_sobre(img, nombre):
    candidatos = []
    try:
        res = reader.readtext(
            img, detail=1, paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
            width_ths=0.7,
            height_ths=0.75,
            min_size=8,
        )
        for (_, texto, conf) in res:
            limpio = re.sub(r"[^A-Za-z0-9]", "", texto.upper())
            if limpio and conf >= CONF_MIN:
                candidatos.append((limpio, conf))
                print(f"  [{nombre}] '{limpio}' ({conf:.2f})")
            elif limpio:
                print(f"  [{nombre}] '{limpio}' ({conf:.2f}) "
                      f"← desc (conf<{CONF_MIN})")
    except Exception as e:
        print(f"  [{nombre}] OCR error: {e}")
    return candidatos


def _penalty_longitud(texto):
    # Los captchas casi siempre son de 5 caracteres.
    # Penalizamos longitudes diferentes, pero no demasiado en casos de alta confianza.
    n = len(texto)
    if n == 5:
        return 1.0
    if n == 4:
        return 0.85
    if n == 3:
        return 0.70
    if n == 2:
        return 0.55
    if n == 6:
        return 0.70
    if n == 7:
        return 0.55
    return 0.3


def texto_valido(texto):
    return bool(re.match(r"^[A-Z0-9]{5,7}$", texto))


def limpiar_resultado_ocr(texto):
    """
    Post-procesamiento inteligente: detecta y elimina caracteres espurios de líneas.
    Patrón típico de ruido: caracteres extras al principio/final o duplicados.
    Además corrige confusiones comunes OCR: T↔7, Z↔2, basado en contexto.
    """
    if not texto or len(texto) < 5:
        return texto
    
    original = texto
    
    # PASO 1: Eliminar caracteres de ruido muy probables (extremos)
    ruido_extremos = set('01467dpqbXR')  # X/R suelen corresponder a la línea sobre el captcha
    
    while len(texto) > 5 and texto[0] in ruido_extremos:
        texto = texto[1:]
    while len(texto) > 5 and texto[-1] in ruido_extremos:
        texto = texto[:-1]
    
    # PASO 2: Si el texto es muy largo (>7), intenta reducirlo eliminando duplicados
    if len(texto) > 7:
        nuevo = ""
        for i, c in enumerate(texto):
            if i == 0 or c != texto[i-1]:
                nuevo += c
        if 5 <= len(nuevo) <= 7:
            texto = nuevo
    
    # PASO 3: CORRECCIONES INTELIGENTES DE CONFUSIONES OCR
    # T confundido con 7: si T está seguida o precedida de números, probablemente sea 7
    if 'T' in texto:
        chars = list(texto)
        for i in range(len(chars)):
            if chars[i] == 'T':
                es_probable_numero = False
                if i == 0 and len(chars) > 1 and chars[i+1].isdigit():
                    es_probable_numero = True
                elif i > 0 and chars[i-1].isdigit():
                    es_probable_numero = True
                if es_probable_numero:
                    chars[i] = '7'
        texto = ''.join(chars)

    # Z confundido con 2: si Z está entre números, probablemente sea 2
    if 'Z' in texto:
        chars = list(texto)
        for i in range(len(chars)):
            if chars[i] == 'Z':
                es_probable_numero = False
                if i == 0 and len(chars) > 1 and chars[i+1].isdigit():
                    es_probable_numero = True
                elif i > 0 and chars[i-1].isdigit() and i < len(chars) - 1 and chars[i+1].isdigit():
                    es_probable_numero = True
                if es_probable_numero:
                    chars[i] = '2'
        texto = ''.join(chars)

    # PASO 4: Si el texto es de 6 o 7 caracteres, intenta recortarlo a 5 si parece ruido al inicio/fin
    if len(texto) in (6, 7):
        candidatos = []
        sospechosos = set('Il1T7XR')  # X/R frecuentemente son línea/ruido

        # Prueba recortando el inicio
        if texto[0] in sospechosos:
            candidato = texto[1:]
            if texto_valido(candidato):
                candidatos.append(candidato)

        # Prueba recortando el final
        if texto[-1] in sospechosos:
            candidato = texto[:-1]
            if texto_valido(candidato):
                candidatos.append(candidato)

        # Si hay candidatos válidos, elige el más 'denso' (sin duplicados consecutivos)
        if candidatos:
            def densidad(t):
                return len(t) - sum(1 for i in range(1, len(t)) if t[i] == t[i-1])
            texto = max(candidatos, key=densidad)

    # 2. Agregar detección de X inicial en limpiar_resultado_ocr()
    if len(texto) > 5 and texto[0] in ('X', 'x', 'K', 'k'):
        candidato = texto[1:]
        if texto_valido(limpiar_texto(candidato.upper())):
            texto = candidato

    # PASO 5: Validar longitud final
    if not (5 <= len(texto) <= 7):
        return original
    
    return texto


def thicken_letters(img, kernel_size=(3,3), iterations=2):
    """
    Engrosa las letras delgadas para hacerlas más grandes y reconocibles.
    Aplica dilatación morfológica con kernel más grande y más iteraciones para mejor efecto.
    Ayuda con confusiones como 'f'→'7', '6'→'b', 'l'→'v', '5'→'s', 'g'→'d'.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    return cv2.dilate(img, kernel, iterations=iterations)


def _levenshtein(a: str, b: str) -> int:
    """Distancia de edición entre dos strings. O(n·m) clásico."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    fila_ant = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        fila = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            fila[j] = min(
                fila_ant[j] + 1,          # borrar
                fila[j - 1] + 1,          # insertar
                fila_ant[j - 1] + (ca != cb),  # sustituir
            )
        fila_ant = fila
    return fila_ant[lb]
 
 
# ──────────────────────────────────────────────────────────────────
# FAMILIA DE VARIANTE
# ──────────────────────────────────────────────────────────────────
 
def _familia(nombre_variante: str) -> str:
    """Agrupa variantes en familias para el bonus de diversidad."""
    if nombre_variante.startswith("dark"):
        return "dark"
    if nombre_variante.startswith("roi"):
        return "roi"
    return "full"
 
 
# ──────────────────────────────────────────────────────────────────
# SCORING ORIGINAL (ahora solo como desempate)
# ──────────────────────────────────────────────────────────────────
 
def _score_original(d: dict) -> float:
    media = sum(d["scores"]) / len(d["scores"])
    penal = 0.15 if media < 0.55 else 0.0
    return d["max"] * 0.6 + media * 0.3 + d["n"] * 0.1 - penal
 
 
# ──────────────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL — reemplaza resolver_captcha() en el script
# ──────────────────────────────────────────────────────────────────
 
def resolver_captcha():
    """
    Resuelve el captcha usando votación por consenso entre variantes.
    Requiere que preprocesar_captcha(), ocr_sobre(), texto_valido(),
    limpiar_resultado_ocr() y limpiar_texto() estén definidas en el
    mismo módulo (no cambian respecto a v9.1).
    """
    try:
        variantes = preprocesar_captcha()
    except Exception as e:
        print(f"  ❌ Preprocesamiento: {e}")
        return "", "desconocida"
 
    # ── PASO 1: recolectar candidatos (igual que v9.1) ────────────
    todos = []   # (texto, score_con_boost, nombre_variante)
 
    for nombre, img_v in variantes.items():
 
        # Boosts heredados de v9.1
        if nombre.startswith("dark"):
            boost = 0.30
        elif nombre.startswith("roi"):
            boost = 0.05
        else:
            boost = 0.00
 
        if nombre.startswith("full"):
            boost += 0.10
        if nombre in ("roi_sharp", "dark_gamma", "dark_inv_sharp"):
            boost += 0.08
        if nombre in ("full_thick", "roi_thick", "roi_cc"):
            boost += 0.10
        if nombre == "roi_noline":
            boost += 0.12
        if nombre == "roi_cc":
            boost += 0.11
 
        for texto, conf in ocr_sobre(img_v, nombre):
            texto_limpio = limpiar_resultado_ocr(texto)
            if not texto_valido(texto_limpio):
                continue
 
            # Variantes de recorte (igual que v9.1)
            variantes_texto = {texto_limpio: 1.0}
            if len(texto_limpio) > 5:
                sospechosos = set("Il1T7XR")
                for k, base_w in ((1, 0.80), (2, 0.65)):
                    if len(texto_limpio) - k < 5:
                        continue
                    for candidato, cortado in (
                        (texto_limpio[k:],  texto_limpio[:k]),
                        (texto_limpio[:-k], texto_limpio[-k:]),
                    ):
                        if not texto_valido(candidato):
                            continue
                        peso = base_w
                        if any(c in sospechosos for c in cortado):
                            peso = min(0.95, peso + 0.10)
                        variantes_texto[candidato] = min(
                            variantes_texto.get(candidato, 1.0), peso)
 
            if len(texto_limpio) == 5:
                if texto_limpio[0] in "7Z3SYN":
                    v5 = "5" + texto_limpio[1:]
                    if texto_valido(v5):
                        variantes_texto[v5] = min(variantes_texto.get(v5, 1.0), 0.65)
                if texto_limpio[0] in "YNZ":
                    v7 = "7" + texto_limpio[1:]
                    if texto_valido(v7):
                        variantes_texto[v7] = min(variantes_texto.get(v7, 1.0), 0.65)
                if texto_limpio[0] in "O0DQ":
                    v6 = "6" + texto_limpio[1:]
                    if texto_valido(v6):
                        variantes_texto[v6] = min(variantes_texto.get(v6, 1.0), 0.60)
                if "N" in texto_limpio and "W" not in texto_limpio:
                    vw = texto_limpio.replace("N", "W")
                    if texto_valido(vw):
                        variantes_texto[vw] = min(variantes_texto.get(vw, 1.0), 0.55)

            # 1. Bajar el peso de las variantes de confusión masiva
            confusions = {
                'T': '7', '7': 'T',
                'Z': '2', '2': 'Z',
                'O': '0', '0': 'O',
                'I': '1', '1': 'I', 'l': '1',
                'S': '5', '5': 'S',
                'B': '8', '8': 'B',
                'G': '6', '6': 'G',
                'Q': '0', 'D': '0',
            }
            for original, replacement in confusions.items():
                if original in texto_limpio:
                    variant = texto_limpio.replace(original, replacement)
                    if texto_valido(variant):
                        variantes_texto[variant] = min(variantes_texto.get(variant, 1.0), 0.50)

            pen = _penalty_longitud(texto_limpio)
            for var_texto, peso in variantes_texto.items():
                todos.append((var_texto, (conf + boost) * pen * peso, nombre))
 
    if not todos:
        return "", "desconocida"
 
    # ── PASO 2: acumular votos (estructura enriquecida) ───────────
    # Por cada texto único guardamos:
    #   max, n, variante_top, scores, familias_que_lo_votaron
    votos: dict[str, dict] = {}
 
    for texto, score, variante in todos:
        if texto not in votos:
            votos[texto] = {
                "max":      score,
                "n":        0,
                "variante": variante,
                "scores":   [],
                "familias": set(),
            }
        d = votos[texto]
        d["n"] += 1
        d["scores"].append(score)
        d["familias"].add(_familia(variante))
        if score > d["max"]:
            d["max"]      = score
            d["variante"] = variante
 
    # ── PASO 3: métricas de consenso por texto ───────────────────
    textos = list(votos.keys())
 
    def metricas_consenso(texto: str) -> dict:
        d = votos[texto]
 
        # 3a. Familias distintas que lo votaron (0-3)
        familias_distintas = len(d["familias"])
 
        # 3b. Votos exactos totales
        votos_exactos = d["n"]
 
        # 3c. Votos "casi-exactos": otros textos con Levenshtein ≤ 1
        #     (captchas similares apuntan al mismo carácter real)
        votos_cercanos = 0
        for otro in textos:
            if otro == texto:
                continue
            if _levenshtein(texto, otro) <= 1:
                votos_cercanos += votos[otro]["n"]
 
        return {
            "familias":     familias_distintas,
            "exactos":      votos_exactos,
            "cercanos":     votos_cercanos,
            "score_orig":   _score_original(d),
        }
 
    consensos = {t: metricas_consenso(t) for t in textos}
 
    # ── PASO 4: función de ranking compuesta ─────────────────────
    def ranking(texto: str) -> tuple:
        c = consensos[texto]
        return (
            c["familias"],          # 1.º  familias distintas (0-3)
            c["exactos"],           # 2.º  votos exactos
            c["cercanos"],          # 3.º  apoyo de textos similares
            c["score_orig"],        # 4.º  score numérico (desempate)
        )
 
    mejor_k = max(textos, key=ranking)
    m       = votos[mejor_k]
    c       = consensos[mejor_k]
 
    mejor_k_limpio = limpiar_texto(mejor_k)
    if mejor_k_limpio != mejor_k:
        print(f"  🔧 limpiar_texto: '{mejor_k}' → '{mejor_k_limpio}'")
 
    # ── PASO 5: log enriquecido ───────────────────────────────────
    print(
        f"\n  ✅ '{mejor_k_limpio}' | var={m['variante']}"
        f" | votos={c['exactos']} | familias={c['familias']}"
        f" | cercanos={c['cercanos']} | score={c['score_orig']:.2f}"
    )
 
    # Mostrar top-3 alternativas para diagnóstico
    top3 = sorted(textos, key=ranking, reverse=True)[:4]
    for alt in top3:
        if alt == mejor_k:
            continue
        ca = consensos[alt]
        print(
            f"     alt '{alt}' | votos={ca['exactos']}"
            f" fam={ca['familias']} ~={ca['cercanos']}"
            f" sc={ca['score_orig']:.2f}"
        )
 
    return mejor_k_limpio, m["variante"]


def guardar_captcha_fallido(captcha_leido, intento):
    ts   = datetime.now().strftime("%H%M%S_%f")[:10]
    dest = os.path.join(CARPETA_FAILS,
                        f"fail_{ts}_i{intento}_{captcha_leido}.png")
    try:
        shutil.copy("captcha_original.png", dest)
    except Exception:
        pass


def guardar_captcha_ok(captcha_leido):
    ts   = datetime.now().strftime("%H%M%S_%f")[:10]
    dest = os.path.join(CARPETA_OK, f"ok_{ts}_{captcha_leido}.png")
    try:
        shutil.copy("captcha_original.png", dest)
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════
# SELENIUM — CONSULTA
# ══════════════════════════════════════════════════════════════════

def get_texto(driver, eid):
    try:
        return driver.find_element(By.ID, eid).text.strip()
    except Exception:
        return ""


def esperar(a=2.5, b=5.0):
    t = random.uniform(a, b)
    print(f"  ⏳ {t:.1f}s")
    time.sleep(t)


def consultar(driver, wait, doc):
    ultimo_captcha             = ""
    ultima_variante            = "desconocida"
    captcha_rechazado_anterior = False

    for intento in range(1, MAX_INTENTOS + 1):
        try:
            driver.get(URL)
            esperar()

            btn = wait.until(EC.presence_of_element_located(
                (By.ID, "controlador:consultasId")))
            driver.execute_script(
                "arguments[0].scrollIntoView({block:'center'});", btn)
            time.sleep(0.3)
            driver.execute_script("arguments[0].click();", btn)

            Select(wait.until(EC.visibility_of_element_located(
                (By.ID, "searchForm:tiposBusqueda")))
            ).select_by_visible_text(
                "DOCUMENTO (NUIP/NIP/Tarjeta de Identidad)")

            campo = wait.until(EC.visibility_of_element_located(
                (By.ID, "searchForm:documento")))
            driver.execute_script(
                "arguments[0].scrollIntoView({block:'center'});", campo)
            campo.clear()
            campo.send_keys(doc)
            esperar()

            pausa_extra = (random.uniform(3.0, 6.0)
                           if captcha_rechazado_anterior else 0.0)
            captcha_rechazado_anterior = False

            wait.until(EC.presence_of_element_located(
                (By.XPATH, "//img[contains(@src,'kaptcha')]")))
            if not descargar_captcha(driver, pausa_extra=pausa_extra):
                driver.find_element(
                    By.XPATH, "//img[contains(@src,'kaptcha')]"
                ).screenshot("captcha_original.png")
                print("  ⚠️ Screenshot fallback")

            time.sleep(0.4)
            captcha, variante  = resolver_captcha()
            ultimo_captcha     = captcha
            ultima_variante    = variante

            if len(captcha) < 4:
                print(f"  ⚠️ Captcha corto '{captcha}' [{intento}/{MAX_INTENTOS}]")
                guardar_captcha_fallido(captcha, intento)
                captcha_rechazado_anterior = True
                continue

            f = wait.until(EC.presence_of_element_located(
                (By.ID, "searchForm:inCaptcha")))
            driver.execute_script(
                "arguments[0].scrollIntoView({block:'center'});", f)
            f.clear()
            f.send_keys(captcha)

            boton = wait.until(EC.presence_of_element_located(
                (By.ID, "searchForm:busquedaRCX")))
            driver.execute_script(
                "arguments[0].scrollIntoView({block:'center'});", boton)
            time.sleep(0.3)
            driver.execute_script("arguments[0].click();", boton)
            esperar()

            page = driver.page_source.lower()
            if "captcha" in page and any(
                p in page for p in ("incorrecto", "inválido", "invalid")
            ):
                print(f"  ❌ Rechazado servidor [{intento}/{MAX_INTENTOS}]")
                guardar_captcha_fallido(captcha, intento)
                captcha_rechazado_anterior = True
                if intento == MAX_INTENTOS:
                    return ("", "", "", "",
                            captcha, variante, False, intento)
                continue

            pn = get_texto(driver, "j_idt6:primerNombre")
            sn = get_texto(driver, "j_idt6:segundoNombre")
            pa = get_texto(driver, "j_idt6:primerApellido")
            sa = get_texto(driver, "j_idt6:segundoApellido")

            if pn:
                print(f"  ✅ {pn} {sn} {pa} {sa}")
                guardar_captcha_ok(captcha)
            else:
                print(f"  ℹ️ Sin resultado [{intento}/{MAX_INTENTOS}]")

            return (pn, sn, pa, sa, captcha, variante, True, intento)

        except Exception as e:
            print(f"  ❌ Excepción intento {intento}: {e}")
            time.sleep(3)

    return ("", "", "", "",
            ultimo_captcha, ultima_variante, False, MAX_INTENTOS)


# ══════════════════════════════════════════════════════════════════
# VALIDACIÓN INTELIGENTE
# ══════════════════════════════════════════════════════════════════

def _tokens(nombre):
    return set(re.sub(r"\bDE[L]?\b", "", nombre.upper()).split())


def validar_nombres(nombre_excel, nombre_portal):
    if nombre_excel.upper() == nombre_portal.upper():
        return "OK"
    if _tokens(nombre_excel) == _tokens(nombre_portal):
        return "OK (sin partícula DE)"
    return f"DIFERENCIA: {nombre_portal}"


# ══════════════════════════════════════════════════════════════════
# ESCRITURA EN EXCEL
# ══════════════════════════════════════════════════════════════════

def escribir_celda(ws, fila, nombre_portal, validacion):
    ws.cell(fila, 5).value = nombre_portal
    cell       = ws.cell(fila, 7)
    cell.value = validacion
    if validacion.startswith("OK"):
        cell.fill = _OK_FILL;  cell.font = _OK_FONT
    elif validacion in ("NO ENCONTRADO", "ERROR"):
        cell.fill = _ERR_FILL; cell.font = _ERR_FONT
    else:
        cell.fill = _NOK_FILL; cell.font = _NOK_FONT


# ══════════════════════════════════════════════════════════════════
# PROCESO PRINCIPAL
# ══════════════════════════════════════════════════════════════════

def procesar():
    wb = openpyxl.load_workbook(EXCEL_PATH)
    ws = wb[HOJA_DATOS]

    pendientes   = {}
    ya_validados = 0

    for ri in range(2, ws.max_row + 1):
        if ws.cell(ri, 2).value != "TI":
            continue
        doc    = str(ws.cell(ri, 3).value).strip()
        nombre = str(ws.cell(ri, 4).value).strip()
        val    = ws.cell(ri, 7).value
        if val:
            ya_validados += 1
        else:
            pendientes[ri] = (doc, nombre)

    if LIMITE:
        pendientes = dict(list(pendientes.items())[:LIMITE])

    total_pend = len(pendientes)
    total_ti   = total_pend + ya_validados

    print(f"\n{'═'*62}")
    print(f"  INICIO  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Total TI:        {total_ti}")
    print(f"  Ya validados:    {ya_validados}")
    print(f"  Pendientes:      {total_pend}")
    print(f"  Tamaño de grupo: {TAMANIO_GRUPO}")
    print(f"  Máx. intentos:   {MAX_INTENTOS}")
    print(f"  CONF_MIN:        {CONF_MIN}")
    print(f"{'═'*62}\n")

    if total_pend == 0:
        print("  ✅ No hay pendientes. Proceso finalizado.")
        return

    chromedriver_autoinstaller.install()
    opts = webdriver.ChromeOptions()
    opts.add_argument("--start-maximized")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_argument("--disable-cache")
    opts.add_argument("--disk-cache-size=0")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)

    driver = webdriver.Chrome(options=opts)
    driver.execute_script(
        "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})")
    driver.execute_cdp_cmd("Network.setCacheDisabled", {"cacheDisabled": True})
    wait = WebDriverWait(driver, 20)

    items  = list(pendientes.items())
    grupos = [items[i:i + TAMANIO_GRUPO]
              for i in range(0, len(items), TAMANIO_GRUPO)]

    for num_grupo, grupo in enumerate(grupos, start=1):
        print(f"\n{'─'*62}")
        print(f"  ▶ GRUPO {num_grupo}/{len(grupos)}  — {len(grupo)} documentos")
        print(f"{'─'*62}")

        for idx_g, (fila_ex, (doc, nombre_excel)) in enumerate(grupo, start=1):
            pos_global = (num_grupo - 1) * TAMANIO_GRUPO + idx_g
            print(f"\n  [{pos_global}/{total_pend}]  "
                  f"grupo {num_grupo} doc {idx_g}/{len(grupo)}")
            print(f"  {doc}  |  {nombre_excel}")

            t0 = time.time()
            try:
                pn, sn, pa, sa, cap, var, cap_ok, intentos = \
                    consultar(driver, wait, doc)

                nombre_portal = " ".join(filter(None, [pn, sn, pa, sa]))
                tiempo        = time.time() - t0

                if not cap_ok:
                    validacion = "ERROR"
                elif not pn:
                    validacion = "NO ENCONTRADO"
                else:
                    validacion = validar_nombres(nombre_excel, nombre_portal)

                escribir_celda(ws, fila_ex, nombre_portal, validacion)
                stats.registrar(doc=doc, captcha_leido=cap, variante=var,
                                captcha_aceptado=cap_ok, tiempo_seg=tiempo,
                                estado=validacion, intentos=intentos)

            except Exception as e:
                print(f"  ❌ Error fatal: {e}")
                escribir_celda(ws, fila_ex, "", "ERROR")
                stats.registrar(doc, "", "desconocida", False,
                                time.time() - t0, "ERROR", 0)

            esperar(2, 4)

        wb.save(EXCEL_PATH)
        stats.cerrar_grupo()
        stats.guardar_json()

        if num_grupo < len(grupos):
            ultimo = stats.grupos[-1] if stats.grupos else {}
            fallos = ultimo.get("captcha_fail", 0)
            if fallos >= 7:
                pausa = random.uniform(30, 60)
                print(f"\n  ⏸  Pausa larga (muchos fallos): {pausa:.1f}s")
            else:
                pausa = random.uniform(5, 12)
                print(f"\n  ⏸  Pausa entre grupos: {pausa:.1f}s")
            time.sleep(pausa)

    wb.save(EXCEL_PATH)
    driver.quit()
    stats.imprimir_global(parcial=False)
    stats.guardar_json()

    print(f"{'═'*62}")
    print(f"  PROCESO FINALIZADO  {datetime.now().strftime('%H:%M:%S')}")
    print(f"  Excel actualizado:  {EXCEL_PATH}")
    print(f"  Stats JSON:         stats_captcha.json")
    print(f"  Captchas fallidos:  {CARPETA_FAILS}/")
    print(f"  Captchas exitosos:  {CARPETA_OK}/")
    print(f"{'═'*62}\n")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("═" * 62)
    print("  CONSULTA AUTOMÁTICA REGISTRADURÍA v9.1")
    print("  Fondo negro | Gamma | CLAHE-LAB | Morfo diagonal")
    print("  FIX: sin B→8 | boost dark 0.30 | kernel 35×2 | CONF 0.05")
    print("═" * 62)
    procesar()