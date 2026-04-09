"""
CONSULTA AUTOMÁTICA REGISTRADURÍA v12.0 - REFACTORIZADO
═══════════════════════════════════════════════════════════
MEJORAS DE REFACTORIZACIÓN:
  - Arquitectura modular con clases separadas (ImageProcessor, OCRManager, CaptchaValidator, RegistraduriaBot)
  - Sistema de logging centralizado con archivos de log
  - Configuración centralizada usando dataclass
  - Mejor manejo de errores con excepciones específicas
  - Separación de responsabilidades clara
  - Código más mantenible, testable y extensible
  - Funciones wrapper para compatibilidad con código existente

CARACTERÍSTICAS TÉCNICAS:
  - Ensemble OCR: EasyOCR + Tesseract + CRNN ONNX
  - Detección de captchas repetidos (hash MD5)
  - Preprocesamiento avanzado con RANSAC para líneas diagonales
  - Votación inteligente por posición carácter a carácter
  - Segmentación OCR individual por carácter
  - Calibración automática desde datos de fallos

USO DE LAS CLASES REFACTORIZADAS:
  # Ejemplo básico
  from script_registraduria2 import RegistraduriaBot, ImageProcessor, OCRManager

  bot = RegistraduriaBot()
  bot.setup(driver, wait)
  captcha_ok = bot.obtener_captcha()
  if captcha_ok:
      variantes = bot.preprocesar_captcha()
      resultado, variante, confianza, alternativo, exito = bot.resolver_captcha()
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
import hashlib
import logging
from datetime import datetime
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass
from collections import defaultdict

import cv2
import easyocr
import numpy as np
import openpyxl
import chromedriver_autoinstaller
from scipy.signal import find_peaks

import onnxruntime as ort

try:
    import pytesseract
    TESSERACT_DISPONIBLE = True
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if not os.path.exists(pytesseract.pytesseract.tesseract_cmd):
        print("⚠️  tesseract.exe no encontrado en 'C:\\Program Files\\Tesseract-OCR'.")
        TESSERACT_DISPONIBLE = False
except ImportError:
    TESSERACT_DISPONIBLE = False
    print("⚠️  pytesseract no instalado — solo EasyOCR activo")

from openpyxl.styles import Font, PatternFill
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC

# ══════════════════════════════════════════════════════════════════
# CONFIGURACIÓN CENTRALIZADA
# ══════════════════════════════════════════════════════════════════

@dataclass
class Config:
    """Configuración centralizada del sistema"""
    # URLs y paths
    URL: str = "https://consultasrc.registraduria.gov.co:28080/ProyectoSCCRC/"
    EXCEL_PATH: str = r"C:\Users\Funcionario\OneDrive - SENA\Escritorio\modelo entrenado captcha\Revision fichas Complementaria v1.xlsx"
    HOJA_DATOS: str = "AprendicesValidados"
    CARPETA_FAILS: str = "captcha_fails"
    CARPETA_OK: str = "captcha_ok"

    # Parámetros de procesamiento
    TAMANIO_GRUPO: int = 10
    MAX_INTENTOS: int = 4
    MAX_MUTACIONES: int = 10
    LIMITE: Optional[int] = None

    # OCR
    CONF_MIN: float = 0.05
    LONGITUD_CAPTCHA: int = 5

    # CRNN
    CHARS: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    MODELO_CRNN_PATH: str = r"C:\Users\Funcionario\OneDrive - SENA\Escritorio\modelo entrenado captcha\modelos\ultimo_modelo.onnx"
    # Ruta al modelo ONNX exportado

    # Dimensiones de imagen
    IMG_HEIGHT: int = 60
    IMG_WIDTH: int = 200

    # Logging
    LOG_LEVEL: int = logging.INFO
    LOG_FORMAT: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Instancia global de configuración
config = Config()

# Alias globales para compatibilidad con código existente
URL = config.URL
EXCEL_PATH = config.EXCEL_PATH
HOJA_DATOS = config.HOJA_DATOS
CARPETA_FAILS = config.CARPETA_FAILS
CARPETA_OK = config.CARPETA_OK
TAMANIO_GRUPO = config.TAMANIO_GRUPO
MAX_INTENTOS = config.MAX_INTENTOS
MAX_MUTACIONES = config.MAX_MUTACIONES
LIMITE = config.LIMITE
CONF_MIN = config.CONF_MIN
LONGITUD_CAPTCHA = config.LONGITUD_CAPTCHA
IMG_HEIGHT = config.IMG_HEIGHT
IMG_WIDTH = config.IMG_WIDTH
CHARS = config.CHARS
MODELO_CRNN_PATH = config.MODELO_CRNN_PATH

# ══════════════════════════════════════════════════════════════════
# UTILIDADES GLOBALES
# ══════════════════════════════════════════════════════════════════

def setup_logging():
    """Configura el sistema de logging"""
    logging.basicConfig(
        level=config.LOG_LEVEL,
        format=config.LOG_FORMAT,
        handlers=[
            logging.FileHandler('registraduria.log'),
            logging.StreamHandler()
        ]
    )

def get_logger(name: str) -> logging.Logger:
    """Obtiene un logger configurado"""
    return logging.getLogger(name)

# ══════════════════════════════════════════════════════════════════
# CLASES DEL SISTEMA
# ══════════════════════════════════════════════════════════════════

class ImageProcessor:
    """Clase para procesamiento de imágenes de captcha"""

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    @staticmethod
    def limpiar_ruido(binaria: np.ndarray, min_area: int = 200) -> np.ndarray:
        """Elimina ruido de imagen binaria"""
        inv = cv2.bitwise_not(binaria)
        n, labels, cv_stats, _ = cv2.connectedComponentsWithStats(inv, 8)
        clean = np.zeros_like(inv)
        for i in range(1, n):
            if cv_stats[i, cv2.CC_STAT_AREA] >= min_area:
                clean[labels == i] = 255
        return cv2.bitwise_not(clean)

    @staticmethod
    def calcular_factor_escala(w: int, objetivo: int = 1200) -> int:
        """Calcula factor de escala para imagen"""
        return max(1, min(6, round(objetivo / max(w, 1))))

    @staticmethod
    def unsharp_mask(gray: np.ndarray, strength: float = 1.5) -> np.ndarray:
        """Aplica unsharp mask para mejorar nitidez"""
        blurred = cv2.GaussianBlur(gray, (3, 3), 1.0)
        sharpened = cv2.addWeighted(gray, 1.0 + strength, blurred, -strength, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    @staticmethod
    def normalizar_contraste(gray: np.ndarray) -> np.ndarray:
        """Normaliza el contraste de la imagen"""
        return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    @staticmethod
    def resaltar_texto_tophat(gray: np.ndarray) -> np.ndarray:
        """Resalta texto usando top-hat transform"""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

    @staticmethod
    def eliminar_linea_morfo(img: np.ndarray) -> np.ndarray:
        """Elimina líneas usando morfología"""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 3))
        detectar = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        return cv2.subtract(img, detectar)

    @staticmethod
    def thicken_letters(img: np.ndarray, kernel_size: Tuple[int, int] = (2, 2),
                       iterations: int = 2) -> np.ndarray:
        """Engrosa las letras"""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        return cv2.dilate(img, kernel, iterations=iterations)

    @staticmethod
    def aplicar_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """Aplica CLAHE para mejorar el contraste local"""
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(gray)

    @staticmethod
    def eliminar_linea_combinada(img: np.ndarray) -> np.ndarray:
        """Combina morfología para líneas horizontales y RANSAC para diagonales"""
        # Primero morfología para líneas horizontales/verticales
        img_sin_morfo = ImageProcessor.eliminar_linea_morfo(img)
        
    @staticmethod
    def segmentar_caracteres(img_bin: np.ndarray, expected_chars: int = 5) -> List[np.ndarray]:
        """Segmenta la imagen en caracteres usando proyección vertical (histogramas)"""
        try:
            # Invertir si es necesario (texto blanco sobre fondo negro)
            if np.mean(img_bin) > 127:
                img_bin = cv2.bitwise_not(img_bin)

            # Histograma vertical (suma de píxeles por columna)
            hist = np.sum(img_bin > 0, axis=0)

            # Encontrar picos (posibles posiciones de caracteres)
            peaks, _ = find_peaks(hist, height=np.max(hist)*0.2, distance=img_bin.shape[1]//6)

            if len(peaks) < 3:
                # Fallback a componentes conectados si no hay suficientes picos
                return ImageProcessor._segmentacion_fallback(img_bin, expected_chars)

            # Distribuir 5 caracteres en los picos encontrados
            chars = []
            step = len(peaks) / expected_chars

            for i in range(expected_chars):
                p1 = int(peaks[int(i*step)])
                p2 = int(peaks[int((i+1)*step)]) if i < expected_chars-1 else img_bin.shape[1]

                # Extraer ROI del carácter
                roi = img_bin[:, p1:p2]
                if roi.size > 0:
                    chars.append(roi)

            return chars

        except Exception as e:
            print(f"Error en segmentación proyectada: {e}")
            return ImageProcessor._segmentacion_fallback(img_bin, expected_chars)

    @staticmethod
    def _segmentacion_fallback(img_bin: np.ndarray, expected_chars: int = 5) -> List[np.ndarray]:
        """Fallback a componentes conectados si la segmentación proyectada falla"""
        try:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img_bin, connectivity=8)

            min_area = (img_bin.shape[0] * img_bin.shape[1]) * 0.004
            max_area = (img_bin.shape[0] * img_bin.shape[1]) * 0.3

            chars = []
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if min_area <= area <= max_area:
                    x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                    char_roi = img_bin[y:y+h, x:x+w]
                    chars.append(char_roi)

            # Ordenar por posición x
            chars_sorted = sorted(chars, key=lambda c: cv2.boundingRect(c)[0])

            # Aceptar 3-7 caracteres (no solo 5 exactos)
            if 3 <= len(chars_sorted) <= 7:
                return chars_sorted[:expected_chars]
            else:
                return []

        except Exception as e:
            print(f"Error en segmentación fallback: {e}")
            return []


class OCRManager:
    """Clase para manejar múltiples motores OCR"""

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.easyocr_reader = easyocr.Reader(['en'], gpu=False)

        # Configuración CRNN
        self.chars = config.CHARS
        self.idx2char = {i: c for i, c in enumerate(self.chars)}
        try:
            self.crnn_session = ort.InferenceSession(config.MODELO_CRNN_PATH)
            self.crnn_available = True
        except Exception as e:
            self.logger.warning(f"CRNN no disponible: {e}")
            self.crnn_session = None
            self.crnn_available = False

    def ocr_easyocr(self, img: np.ndarray, nombre: str = "") -> List[Tuple[str, float]]:
        """OCR usando EasyOCR"""
        candidatos = []
        try:
            res = self.easyocr_reader.readtext(
                img, detail=1, paragraph=False,
                allowlist=self.chars,
                width_ths=0.7, height_ths=0.75, min_size=8,
            )
            for (_, texto, conf) in res:
                limpio = re.sub(r"[^A-Za-z0-9]", "", texto.upper())
                if limpio and self._acepta_confianza(limpio, conf):
                    candidatos.append((limpio, conf))
                    self.logger.debug(f"[{nombre}] '{limpio}' ({conf:.2f})")
        except Exception as e:
            self.logger.error(f"Error en EasyOCR: {e}")
        return candidatos

    def _es_candidato_alfanumerico(self, texto: str) -> bool:
        return bool(re.fullmatch(r'(?=.*[A-Z])(?=.*\d)[A-Z0-9]{%d}' % config.LONGITUD_CAPTCHA, texto))

    def _es_puro_numerico(self, texto: str) -> bool:
        return bool(re.fullmatch(r'\d{%d}' % config.LONGITUD_CAPTCHA, texto))

    def _acepta_confianza(self, texto: str, conf: float) -> bool:
        # Si cumple longitud, aceptar aunque no tenga mezcla
        if len(texto) == config.LONGITUD_CAPTCHA:
            return conf >= config.CONF_MIN * 0.8  # umbral más flexible
        # Mantener regla original para candidatos alfanuméricos
        if self._es_candidato_alfanumerico(texto):
            return conf >= max(config.CONF_MIN * 0.5, 0.02)
        return conf >= config.CONF_MIN

    def ocr_tesseract(self, img: np.ndarray, nombre: str = "") -> List[Tuple[str, float]]:
        """OCR usando Tesseract"""
        if not TESSERACT_DISPONIBLE:
            return []

        candidatos = []
        try:
            # Diferentes PSM para mejor cobertura
            for psm in [8, 7, 6]:
                cfg = f"--psm {psm} --oem 3 -c tessedit_char_whitelist={self.chars}"
                res = pytesseract.image_to_data(
                    img, config=cfg, output_type=pytesseract.Output.DICT
                )

                for i, conf in enumerate(res['conf']):
                    texto = res['text'][i].strip().upper()
                    limpio = re.sub(r"[^A-Z0-9]", "", texto)
                    if limpio and self._acepta_confianza(limpio, conf / 100.0):
                        if limpio not in [c[0] for c in candidatos]:
                            candidatos.append((limpio, conf / 100.0))
                            self.logger.debug(f"[tess_psm{psm}] '{limpio}' ({conf/100:.2f})")
        except Exception as e:
            self.logger.error(f"Error en Tesseract: {e}")
        return candidatos

    def ocr_crnn(self, img_gray: np.ndarray) -> Optional[str]:
        """OCR usando modelo CRNN ONNX con decodificación CTC correcta"""
        return ocr_crnn_fixed(img_gray)

    def ocr_ensemble(self, img: np.ndarray, nombre: str = "") -> List[Dict]:
        """Ensemble OCR simplificado con CRNN boost 3x"""
        candidatos = []

        # CRNN primero (prioridad alta)
        texto_crnn = self.ocr_crnn(img)
        if texto_crnn:
            candidatos.append({
                'text': texto_crnn,
                'score': 0.95,  # Score alto para CRNN
                'source': 'crnn'
            })

        # EasyOCR como backup
        easy_candidates = self.ocr_easyocr(img, nombre)
        for texto, conf in easy_candidates:
            clean_text = re.sub(r'[^A-Z0-9]', '', texto.upper())
            if len(clean_text) == 5:
                candidatos.append({
                    'text': clean_text,
                    'score': conf * 0.7,  # Score reducido para EasyOCR
                    'source': 'easyocr'
                })

        # Tesseract como último recurso
        tess_candidates = self.ocr_tesseract(img, nombre)
        for texto_tess, conf_tess in tess_candidates:
            clean_text = re.sub(r'[^A-Z0-9]', '', texto_tess.upper())
            if len(clean_text) == 5 and clean_text not in [c['text'] for c in candidatos]:
                candidatos.append({
                    'text': clean_text,
                    'score': conf_tess * 0.6,  # Score más reducido para Tesseract
                    'source': 'tesseract'
                })

        return candidatos

    def _boost_coincidencias(self, candidatos):
        for i, (texto1, score1) in enumerate(candidatos):
            for j, (texto2, score2) in enumerate(candidatos):
                if i != j:
                    coincidencias = sum(a == b for a, b in zip(texto1, texto2))
                    if coincidencias >= config.LONGITUD_CAPTCHA - 1:
                        candidatos[i] = (texto1, score1 + 0.2)
        return candidatos


class CaptchaValidator:
    """Clase para validación y procesamiento de texto de captcha"""

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    @staticmethod
    def texto_valido(texto: str) -> bool:
        """Valida si el texto tiene formato válido de captcha
        [CAMBIO] Ahora acepta cualquier texto no vacío para procesar TODOS"""
        return bool(texto and len(texto) >= 1)  # Aceptar cualquier cosa no vacía

    @staticmethod
    def normalizar_caso(texto: str) -> str:
        """Normaliza el caso del texto"""
        return texto.upper()

    @staticmethod
    def normalizar_a_5(texto: str) -> str:
        """Intenta normalizar texto a 5 caracteres"""
        if len(texto) <= 5:
            return texto.ljust(5, '?')
        return texto[:5]

    def limpiar_resultado_ocr(self, texto: str) -> str:
        """Limpieza inteligente de resultados OCR"""
        if not texto or len(texto) < 5:
            return texto

        original = texto

        # Eliminar caracteres de ruido extremos
        ruido_extremos = set('01467dpqbXR')
        while len(texto) > 5 and texto[0] in ruido_extremos:
            texto = texto[1:]
        while len(texto) > 5 and texto[-1] in ruido_extremos:
            texto = texto[:-1]

        # Correcciones específicas
        if 'T' in texto:
            chars = list(texto)
            for i in range(len(chars)):
                if chars[i] == 'T':
                    prev_n = i > 0 and chars[i-1].isdigit()
                    next_n = i < len(chars)-1 and chars[i+1].isdigit()
                    if prev_n or (i == 0 and next_n):
                        chars[i] = '7'
            texto = ''.join(chars)

        if 'Z' in texto:
            chars = list(texto)
            for i in range(len(chars)):
                if chars[i] == 'Z':
                    prev_n = i > 0 and chars[i-1].isdigit()
                    next_n = i < len(chars)-1 and chars[i+1].isdigit()
                    if prev_n and next_n:
                        chars[i] = '2'
            texto = ''.join(chars)

        if len(texto) > 5 and texto[0] in ('X', 'K'):
            candidato = texto[1:]
            if self.texto_valido(candidato):
                self.logger.debug(f"🔧 {original} → {candidato}")
                texto = candidato

        return texto

    @staticmethod
    def cumple_longitud_esperada(texto: str) -> bool:
        return len(texto) == config.LONGITUD_CAPTCHA

    @staticmethod
    def es_alfanumerico_valido(texto: str) -> bool:
        return bool(re.fullmatch(r'[A-Z0-9]{%d}' % config.LONGITUD_CAPTCHA, texto))

    @staticmethod
    def tiene_letras_y_numeros(texto: str) -> bool:
        return bool(re.search(r'[A-Z]', texto) and re.search(r'\d', texto))

    @staticmethod
    def es_puro_numerico(texto: str) -> bool:
        return bool(re.fullmatch(r'\d{%d}' % config.LONGITUD_CAPTCHA, texto))

    def penalizar_longitud(self, texto: str) -> float:
        return 1.0 if self.cumple_longitud_esperada(texto) else 0.75

    @staticmethod
    def penalizar_rareza(texto: str) -> float:
        """Penaliza textos con caracteres raros"""
        rare_chars = set('QXJKZW')
        penalty = 1.0
        for char in texto:
            if char in rare_chars:
                penalty *= 0.9
        return penalty

    @staticmethod
    def penalizar_1_vs_7(texto: str) -> float:
        if '1' in texto and '7' in texto:
            return 0.8
        return 1.0

    def penalizar_tipo(self, texto: str) -> float:
        if self.tiene_letras_y_numeros(texto):
            return 1.0
        # Penalizar pero no descartar
        return 0.7

    def normalizacion_probabilistica(self, texto: str) -> List[Tuple[str, float]]:
        """Normalización probabilística en lugar de reglas fijas"""
        variantes = [(texto, 1.0)]  # Original con probabilidad 1.0
        
        # Diccionario de probabilidades de confusión
        prob_confusiones = {
            'O': [('0', 0.8), ('o', 0.6)],
            '0': [('O', 0.7), ('o', 0.5), ('Q', 0.3)],
            'I': [('1', 0.9), ('l', 0.7), ('i', 0.6)],
            '1': [('I', 0.8), ('l', 0.6), ('i', 0.5), ('7', 0.4)],
            'S': [('5', 0.8), ('s', 0.7), ('8', 0.3)],
            '5': [('S', 0.7), ('s', 0.6), ('8', 0.4)],
            'B': [('8', 0.8), ('3', 0.5)],
            '8': [('B', 0.7), ('3', 0.6), ('S', 0.4)],
            'o': [('0', 0.7), ('O', 0.5)],
            'i': [('1', 0.8), ('I', 0.6), ('l', 0.5)],
            'l': [('1', 0.7), ('I', 0.5), ('i', 0.4)],
            's': [('5', 0.7), ('S', 0.6)],
            'Z': [('2', 0.6), ('z', 0.5)],
            'z': [('2', 0.5), ('Z', 0.4), ('s', 0.3)],
            '2': [('Z', 0.5), ('z', 0.4)],
            '9': [('g', 0.6), ('q', 0.4)],
            'g': [('9', 0.5), ('q', 0.4)],
            'q': [('9', 0.4), ('g', 0.3)],
            '6': [('b', 0.5), ('G', 0.4)],
            'b': [('6', 0.4), ('8', 0.3)],
            '3': [('8', 0.6), ('B', 0.4)],
            '7': [('1', 0.5), ('T', 0.4)],
            'T': [('7', 0.5), ('1', 0.3)],
            '4': [('A', 0.4), ('a', 0.3)],
            'A': [('4', 0.3)],
            'a': [('4', 0.3), ('o', 0.2)],
        }
        
        for i, char in enumerate(texto):
            if char in prob_confusiones:
                for alt_char, prob in prob_confusiones[char]:
                    variante = texto[:i] + alt_char + texto[i+1:]
                    # Probabilidad combinada (multiplicativa)
                    prob_total = prob * 0.8  # Factor de descuento por ser alternativa
                    variantes.append((variante, prob_total))
        
        # Normalizar probabilidades
        total_prob = sum(prob for _, prob in variantes)
        variantes_normalizadas = [(var, prob/total_prob) for var, prob in variantes]
        
        return variantes_normalizadas

    @staticmethod
    def is_valid(text: str) -> bool:
        """
        Valida que el texto cumpla con las reglas básicas del captcha:
        - Longitud entre 5 y 6 caracteres
        - Solo caracteres alfanuméricos
        """
        return 5 <= len(text) <= 6 and all(ch.isalnum() for ch in text)

    @staticmethod
    def group_families(candidates):
        """
        Agrupa hipótesis por raíz (ejemplo simple: quitar prefijos comunes).
        """
        families = defaultdict(list)
        for c in candidates:
            # Normalización básica: elimina prefijos que suelen variar
            root = c['text'].lstrip('TS')  
            families[root].append(c)
        return families

    @staticmethod
    def rerank_candidates(candidates):
        """
        Calcula un score final balanceando:
        - Confianza del modelo (score)
        - Frecuencia de aparición (votes)
        - Validez estructural (longitud y caracteres)
        """
        reranked = []
        for c in candidates:
            length_penalty = 1.0 if CaptchaValidator.is_valid(c['text']) else 0.5
            final_score = (c['score'] * 0.6) + (c['votes'] * 0.3) + (length_penalty * 0.1)
            reranked.append({
                'text': c['text'],
                'final_score': final_score
            })
        return sorted(reranked, key=lambda x: x['final_score'], reverse=True)

    @staticmethod
    def select_best_candidate(candidates):
        """
        Votación simplificada con boost CRNN (peso 3x):
        - CRNN tiene peso 3x porque está específicamente entrenado
        - EasyOCR como backup con peso normal
        - Selección por frecuencia + score combinado
        """
        from collections import Counter

        if not candidates:
            return None

        # Separar candidatos por fuente
        crnn_candidates = []
        easyocr_candidates = []
        tesseract_candidates = []

        for candidate in candidates:
            text = candidate.get('text', '')
            score = candidate.get('score', 0.0)
            source = candidate.get('source', 'unknown')

            if source == 'crnn':
                crnn_candidates.append((text, score * 3.0))  # Boost 3x para CRNN
            elif source == 'easyocr':
                easyocr_candidates.append((text, score))
            elif source == 'tesseract':
                tesseract_candidates.append((text, score))

        # Combinar todos los candidatos con sus scores ajustados
        all_candidates = crnn_candidates + easyocr_candidates + tesseract_candidates

        if not all_candidates:
            return None

        # Contar frecuencia de cada texto
        text_counts = Counter(text for text, score in all_candidates)

        # Calcular score total para cada texto (frecuencia * score promedio)
        text_scores = {}
        for text, score in all_candidates:
            if text not in text_scores:
                text_scores[text] = {'total_score': 0, 'count': 0}
            text_scores[text]['total_score'] += score
            text_scores[text]['count'] += 1

        # Calcular score final = frecuencia * score_promedio
        final_candidates = []
        for text, data in text_scores.items():
            avg_score = data['total_score'] / data['count']
            frequency = text_counts[text]
            final_score = frequency * avg_score
            final_candidates.append({
                'text': text,
                'score': final_score,
                'frequency': frequency,
                'avg_score': avg_score
            })

        # Seleccionar el mejor
        if final_candidates:
            best = max(final_candidates, key=lambda x: x['score'])
            return best['text']

        return None


# ══════════════════════════════════════════════════════════════════
# SIMILITUD Y AGRUPACIÓN DE CANDIDATOS SIMILARES
# ══════════════════════════════════════════════════════════════════

def levenshtein_distance(s1: str, s2: str) -> int:
    """Calcula distancia Levenshtein entre dos strings"""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]

def similitud_porcentaje(s1: str, s2: str) -> float:
    """Calcula similitud como porcentaje (0-1)"""
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(s1, s2)
    return 1.0 - (dist / max_len)

def agrupar_similares(candidatos: List[Dict], umbral: float = 0.85) -> Dict[str, List[Dict]]:
    """
    Agrupa candidatos similares por Levenshtein.
    Retorna dict con representante como clave y lista de similares como valor.
    """
    if not candidatos:
        return {}
    
    grupos = {}
    usado = set()
    
    # Procesar en orden de score (mayor primero)
    candidatos_sorted = sorted(enumerate(candidatos), key=lambda x: x[1]['score'], reverse=True)
    
    for idx_orig, cand_orig in candidatos_sorted:
        if idx_orig in usado:
            continue
        
        representante = cand_orig['text']
        grupos[representante] = [cand_orig]
        usado.add(idx_orig)
        
        # Buscar similares
        for idx_otro, cand_otro in candidatos_sorted:
            if idx_otro in usado:
                continue
            
            if similitud_porcentaje(cand_orig['text'], cand_otro['text']) >= umbral:
                grupos[representante].append(cand_otro)
                usado.add(idx_otro)
    
    return grupos


# ══════════════════════════════════════════════════════════════════

# Instancias de las clases refactorizadas
image_processor = ImageProcessor()
ocr_manager = OCRManager()
captcha_validator = CaptchaValidator()

# Funciones wrapper para compatibilidad
def texto_valido(texto: str) -> bool:
    return captcha_validator.texto_valido(texto)

def normalizar_caso(texto: str) -> str:
    return captcha_validator.normalizar_caso(texto)

def normalizar_a_5(texto: str) -> str:
    return captcha_validator.normalizar_a_5(texto)

def limpiar_resultado_ocr(texto: str) -> str:
    return captcha_validator.limpiar_resultado_ocr(texto)

def penalizar_rareza(texto: str) -> float:
    return captcha_validator.penalizar_rareza(texto)

def penalizar_1_vs_7(texto: str) -> float:
    return captcha_validator.penalizar_1_vs_7(texto)

# Funciones nuevas para validación y selección
def is_valid(text: str) -> bool:
    return captcha_validator.is_valid(text)

def group_families(candidates):
    return captcha_validator.group_families(candidates)

def rerank_candidates(candidates):
    return captcha_validator.rerank_candidates(candidates)

def select_best_candidate(candidates):
    return captcha_validator.select_best_candidate(candidates)

# Funciones de procesamiento de imagen
def limpiar_ruido(binaria, min_area=200):
    return image_processor.limpiar_ruido(binaria, min_area)

def calcular_factor_escala(w, objetivo=1200):
    return image_processor.calcular_factor_escala(w, objetivo)

def unsharp_mask(gray, strength=1.5):
    return image_processor.unsharp_mask(gray, strength)

def normalizar_contraste(gray):
    return image_processor.normalizar_contraste(gray)

def resaltar_texto_tophat(gray):
    return image_processor.resaltar_texto_tophat(gray)

def eliminar_linea_morfo(img):
    return image_processor.eliminar_linea_morfo(img)

def thicken_letters(img, kernel_size=(2, 2), iterations=2):
    return image_processor.thicken_letters(img, kernel_size, iterations)

def eliminar_linea_ransac(gray):
    return image_processor.eliminar_linea_ransac(gray)

# Funciones OCR
def ocr_crnn_onnx(img_gray):
    return ocr_manager.ocr_crnn(img_gray)


# ══════════════════════════════════════════════════════════════════
# FUNCIONES UTILITARIAS REFACTORIZADAS
# ══════════════════════════════════════════════════════════════════

_ultimo_hash_captcha = None

def captcha_es_nuevo(path="captcha_original.png") -> bool:
    """Detecta si el captcha es nuevo comparando hash MD5"""
    global _ultimo_hash_captcha
    try:
        with open(path, "rb") as f:
            h = hashlib.md5(f.read()).hexdigest()
        if h == _ultimo_hash_captcha:
            print("  ⚠️  Captcha igual al anterior (caché) — misma imagen")
            return False
        _ultimo_hash_captcha = h
        return True
    except Exception:
        return True


def generar_mutaciones(captcha: str, max_mut: int = config.MAX_MUTACIONES) -> list:
    """Genera mutaciones del captcha para pruebas"""
    if not captcha or len(captcha) != config.LONGITUD_CAPTCHA:
        return []

    mutaciones = set()
    captcha_lista = list(captcha)

    # Mutaciones por posición
    for i in range(len(captcha_lista)):
        char_actual = captcha_lista[i]

        # Buscar confusiones para este carácter
        confusiones = []
        for par, alternativas in CONFUSION_PAIRS:
            if par == char_actual.lower():
                confusiones.extend(alternativas)
            elif char_actual.lower() in alternativas:
                confusiones.append(par)

        # Aplicar confusiones
        for conf in confusiones[:3]:  # Limitar a 3 por posición
            nueva_lista = captcha_lista.copy()
            nueva_lista[i] = conf.upper()
            mutacion = ''.join(nueva_lista)
            if captcha_validator.texto_valido(mutacion):
                mutaciones.add(mutacion)

    # Limitar número de mutaciones
    resultado = list(mutaciones)
    if len(resultado) > max_mut:
        resultado = random.sample(resultado, max_mut)

    return resultado


def _merge_cc_cercanos(chars_cc, umbral_x=10):
    """Fusiona componentes conectados cercanos"""
    if not chars_cc:
        return []

    grupos = [[chars_cc[0]]]
    for cc in chars_cc[1:]:
        ultimo = grupos[-1][-1]
        fin_ultimo = ultimo[0] + ultimo[2]
        if cc[0] - fin_ultimo < umbral_x:
            grupos[-1].append(cc)
        else:
            grupos.append([cc])

    resultado = []
    for g in grupos:
        x = min(c[0] for c in g)
        y = min(c[1] for c in g)
        x2 = max(c[0] + c[2] for c in g)
        y2 = max(c[1] + c[3] for c in g)
        resultado.append((x, y, x2 - x, y2 - y))
    return resultado


# ══════════════════════════════════════════════════════════════════
# CLASE PRINCIPAL DEL SISTEMA
# ══════════════════════════════════════════════════════════════════

class RegistraduriaBot:
    """Clase principal que coordina todo el sistema de resolución de captchas"""

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.setup_completed = False

        # Componentes del sistema
        self.image_processor = ImageProcessor()
        self.ocr_manager = OCRManager()
        self.captcha_validator = CaptchaValidator()

        # Estado del sistema
        self.driver = None
        self.wait = None
        self.stats = None

    def setup(self, driver, wait):
        """Configura el bot con el driver y wait de Selenium"""
        self.driver = driver
        self.wait = wait
        self.stats = EstadisticasCaptcha()
        self.setup_completed = True
        self.logger.info("RegistraduriaBot configurado correctamente")

    def obtener_captcha(self, pausa_extra=0.0) -> bool:
        """Obtiene el captcha usando Selenium screenshot"""
        if not self.setup_completed:
            raise RuntimeError("Bot no configurado. Llama a setup() primero.")

        if pausa_extra > 0:
            self.logger.info(f"Pausa anti-bloqueo: {pausa_extra:.1f}s")
            time.sleep(pausa_extra)

        try:
            # Esperar a que la imagen esté cargada
            img_elem = self.wait.until(EC.presence_of_element_located(
                (By.XPATH, "//img[contains(@src,'kaptcha') or "
                           "contains(@src,'captcha') or "
                           "contains(@src,'Captcha')]")))

            WebDriverWait(self.driver, 10).until(
                lambda d: d.execute_script(
                    "var imgs = document.querySelectorAll("
                    "  'img[src*=\"kaptcha\"], img[src*=\"captcha\"], img[src*=\"Captcha\"]'"
                    ");"
                    "if (!imgs.length) return false;"
                    "var img = imgs[0];"
                    "return img.complete && img.naturalWidth > 0 && img.naturalHeight > 0;"
                )
            )

            # Tomar screenshot
            img_elem.screenshot("captcha_original.png")
            size = os.path.getsize("captcha_original.png")

            if size < 200:
                self.logger.warning(f"Screenshot demasiado pequeño ({size} bytes)")
                return False

            # Validar imagen
            img = cv2.imread("captcha_original.png")
            if img is None:
                self.logger.error("Imagen no válida (no se puede leer)")
                return False

            h, w = img.shape[:2]
            if w < 70 or h < 20 or w > 500 or h > 180:
                self.logger.warning(f"Dimensiones inválidas del captcha ({w}x{h})")
                return False

            # Validación de legibilidad [REFACTOR] Ahora más permisiva - dejar que OCR ensemble maneje
            # La función captcha_legible() es menos restrictiva, pero si aun así falla,
            # permitimos procesamiento igualmente porque el OCR ensemble puede manejar casos difíciles
            if not captcha_legible(img):
                self.logger.info("Legibilidad baja pero intentando OCR ensemble...")

            self.logger.info(f"Captcha obtenido: {size} bytes, {w}x{h}")
            return True

        except Exception as e:
            self.logger.error(f"Error obteniendo captcha: {e}")
            return False

    def _captcha_legible(self, img, min_area=20, min_altura=8) -> bool:
        """Verifica si el captcha tiene contenido
        [REFACTOR] Validación permisiva - confiar en OCR ensemble CRNN entrenado"""
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, 8)

            alturas = []
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                h = stats[i, cv2.CC_STAT_HEIGHT]
                if area >= min_area:
                    alturas.append(h)

            # Aceptar si hay al menos 1 componente
            return len(alturas) >= 1
        except Exception as e:
            self.logger.warning(f"Error en validación: {e} - permitir OCR")
            return True

    def preprocesar_captcha(self) -> Dict[str, np.ndarray]:
        """Preprocesa el captcha generando múltiples variantes con reintentos adaptativos"""
        variantes = {}

        try:
            img = cv2.imread("captcha_original.png")
            if img is None:
                raise FileNotFoundError("Imagen captcha_original.png no encontrada")

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Evaluar nivel de ruido
            nivel_ruido = self._evaluar_nivel_ruido(gray)
            num_variantes_extra = 2 if nivel_ruido > 0.7 else 0  # Más variantes si mucho ruido

            # Variante básica
            variantes["base"] = gray

            # Aplicar eliminación combinada de líneas (morfología + RANSAC)
            gray_sin_linea = self.image_processor.eliminar_linea_combinada(gray)

            # Generar variantes de preprocesamiento
            variantes_preproc = self._generar_variantes_preprocesamiento(gray_sin_linea)
            variantes.update(variantes_preproc)

            # Generar variantes adicionales si hay mucho ruido
            if num_variantes_extra > 0:
                variantes_extra = self._generar_variantes_extra_ruido(gray_sin_linea, num_variantes_extra)
                variantes.update(variantes_extra)

            self.logger.info(f"Generadas {len(variantes)} variantes de preprocesamiento (ruido: {nivel_ruido:.2f})")
            return variantes

        except Exception as e:
            self.logger.error(f"Error en preprocesamiento: {e}")
            return {}

    def _evaluar_nivel_ruido(self, gray: np.ndarray) -> float:
        """Evalúa el nivel de ruido en la imagen (0-1)"""
        try:
            # Calcular varianza local como indicador de ruido
            blur = cv2.GaussianBlur(gray, (3, 3), 0)
            varianza = np.var(gray.astype(float) - blur.astype(float))
            
            # Normalizar (valores típicos 0-1000+)
            nivel = min(1.0, varianza / 500.0)
            return nivel
        except:
            return 0.5  # Valor por defecto

    def _generar_variantes_extra_ruido(self, gray: np.ndarray, num_extra: int) -> Dict[str, np.ndarray]:
        """Genera variantes adicionales para imágenes con mucho ruido"""
        variantes = {}
        
        for i in range(num_extra):
            # Variantes agresivas de denoising
            if i == 0:
                # Median blur + CLAHE
                median = cv2.medianBlur(gray, 3)
                clahe = self.image_processor.aplicar_clahe(median)
                variantes["noise_median_clahe"] = clahe
            elif i == 1:
                # Bilateral filter + threshold adaptativo
                bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
                adaptive = cv2.adaptiveThreshold(
                    bilateral, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                    cv2.THRESH_BINARY, 11, 2
                )
                variantes["noise_adaptive"] = adaptive
        
        return variantes

    def _generar_variantes_preprocesamiento(self, gray: np.ndarray) -> Dict[str, np.ndarray]:
        """Genera 5 variantes óptimas de preprocesamiento (reducido para evitar ruido)"""
        variantes = {}

        # Aplicar eliminación combinada de líneas (morfología + RANSAC)
        gray_sin_lineas = self.image_processor.eliminar_linea_combinada(gray)

        # 1. Otsu básico (excelente para binarización)
        _, thresh_otsu = cv2.threshold(gray_sin_lineas, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variantes["otsu"] = thresh_otsu

        # 2. CLAHE + Otsu (mejora contraste local)
        clahe_img = self.image_processor.aplicar_clahe(gray_sin_lineas)
        _, clahe_otsu = cv2.threshold(clahe_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variantes["clahe_otsu"] = clahe_otsu

        # 3. Median blur + Otsu (reduce ruido)
        median = cv2.medianBlur(gray_sin_lineas, 3)
        _, median_otsu = cv2.threshold(median, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variantes["median_otsu"] = median_otsu

        # 4. Threshold adaptativo (bueno para iluminación variable)
        adaptive = cv2.adaptiveThreshold(
            gray_sin_lineas, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        variantes["adaptive"] = adaptive

        # 5. Normalización simple (para CRNN)
        norm = cv2.normalize(gray_sin_lineas, None, 0, 255, cv2.NORM_MINMAX)
        variantes["normalized"] = norm

        return variantes

    def resolver_captcha(self) -> Tuple[str, str, float, Optional[str], bool]:
        """Resuelve el captcha usando ensemble OCR y votación"""
        try:
            variantes = self.preprocesar_captcha()
            if not variantes:
                return "", "error_preprocesamiento", 0.0, None, False

            # Prioridad decisoria CRNN: si el modelo produce un texto, usamos su resultado final.
            crnn_outputs = []
            for nombre, img_v in variantes.items():
                texto_crnn = self.ocr_manager.ocr_crnn(img_v)
                if texto_crnn:
                    crnn_outputs.append(texto_crnn)
            if crnn_outputs:
                mejor_crnn = max(set(crnn_outputs), key=crnn_outputs.count)
                texto_final = self.captcha_validator.limpiar_resultado_ocr(mejor_crnn)
                texto_final = self.captcha_validator.normalizar_caso(texto_final)
                self.logger.info(f"[CRNN] Decisión final: {texto_final}")
                if self.captcha_validator.cumple_longitud_esperada(texto_final) and self.captcha_validator.es_alfanumerico_valido(texto_final):
                    return texto_final, "crnn_final", 1.00, None, True
                self.logger.info(f"[CRNN] Fallback: CRNN no cumple longitud/alfanumérico, usando ensemble")

            todos_candidatos = []  # (texto, score, variante)

            for nombre, img_v in variantes.items():
                # Aplicar boosts por variante
                boost = self._calcular_boost_variante(nombre)

                # OCR ensemble
                candidatos = self.ocr_manager.ocr_ensemble(img_v, nombre)

                for candidato in candidatos:
                    texto = candidato['text']
                    score = candidato['score']
                    source = candidato['source']

                    texto_limpio = self.captcha_validator.limpiar_resultado_ocr(texto)
                    if not self.captcha_validator.texto_valido(texto_limpio):
                        continue

                    # Aplicar boost por variante
                    final_score = score + boost

                    # Normalizar caso
                    texto_normalizado = self.captcha_validator.normalizar_caso(texto_limpio)

                    todos_candidatos.append({
                        'text': texto_normalizado,
                        'score': final_score,
                        'source': source,
                        'variante': nombre
                    })

                # Segmentación por caracteres para variantes clave (acepta 3-7 caracteres)
                if nombre in ("clahe_otsu", "otsu", "clahe"):
                    caracteres = self.image_processor.segmentar_caracteres(img_v)
                    if 5 <= len(caracteres) <= 6:  # Aceptar 3-7 caracteres
                        texto_segmentado = ""
                        conf_promedio = 0.0

                        for i, char_img in enumerate(caracteres):
                            # OCR individual por carácter
                            candidatos_char = self.ocr_manager.ocr_ensemble(char_img, f"{nombre}_char{i}")
                            if candidatos_char:
                                # Tomar el mejor candidato por carácter
                                mejor_candidato = max(candidatos_char, key=lambda x: x['score'])
                                mejor_char = mejor_candidato['text']
                                conf_char = mejor_candidato['score']
                                if len(mejor_char) == 1:
                                    texto_segmentado += mejor_char
                                    conf_promedio += conf_char
                                else:
                                    texto_segmentado += mejor_char[0] if mejor_char else '?'
                                    conf_promedio += 0.5
                            else:
                                texto_segmentado += '?'
                                conf_promedio += 0.5

                        conf_promedio /= len(caracteres)
                        if texto_segmentado and '?' not in texto_segmentado and len(texto_segmentado) >= 3:
                            texto_limpio_seg = self.captcha_validator.limpiar_resultado_ocr(texto_segmentado)
                            if self.captcha_validator.texto_valido(texto_limpio_seg):
                                texto_normalizado_seg = self.captcha_validator.normalizar_caso(texto_limpio_seg)
                                todos_candidatos.append({
                                    'text': texto_normalizado_seg,
                                    'score': (conf_promedio + boost) * 1.2,  # Boost por segmentación
                                    'source': 'segmented',
                                    'variante': f"{nombre}_segmented"
                                })

            if not todos_candidatos:
                # Sin candidatos — retornar vacío pero continuar (no descartar)
                return "", "sin_candidatos", 0.0, None, True

            # Votación
            captcha_final, variante_ganadora, confianza = self._votar_candidatos(todos_candidatos)

            # [CAMBIO] No descartar por longitud — procesar todo lo que se pueda leer
            return captcha_final, variante_ganadora, confianza, None, True

        except Exception as e:
            self.logger.error(f"Error resolviendo captcha: {e}")
            return "", "error_general", 0.0, None, False

    def _calcular_boost_variante(self, nombre: str) -> float:
        """Calcula el boost para variantes optimizadas para CRNN con CLAHE"""
        boosts = {
            "base": 0.05,       # Base: referencia neutral
            "clahe": 0.18,      # CLAHE: mejora contraste local
            "otsu": 0.15,       # Otsu: excelente binarizacion
            "contrast": 0.12,   # Contraste: mejora legibilidad CRNN
            "sharp": 0.10,      # Nitidez: resalta caracteres
            "clahe_otsu": 0.22, # CLAHE + Otsu: combinación óptima
        }
        return boosts.get(nombre, 0.0)

    def _votar_candidatos(self, candidatos: List[Dict]) -> Tuple[str, str, float]:
        """Vota entre los candidatos usando select_best_candidate con boost CRNN"""
        if not candidatos:
            return "", "", 0.0

        # Usar el nuevo sistema de selección simplificado
        mejor_texto = self.captcha_validator.select_best_candidate(candidatos)
        if mejor_texto:
            # Encontrar la variante y confianza del mejor candidato
            candidatos_mejor = [c for c in candidatos if c['text'] == mejor_texto]
            if candidatos_mejor:
                mejor_candidato = max(candidatos_mejor, key=lambda x: x['score'])
                variante_ganadora = mejor_candidato.get('variante', 'unknown')
                confianza = mejor_candidato['score']
                return mejor_texto, variante_ganadora, confianza

        return "", "", 0.0


# ══════════════════════════════════════════════════════════════════
# FUNCIONES DE COMPATIBILIDAD
# ══════════════════════════════════════════════════════════════════

# Instancia global del bot
bot = RegistraduriaBot()

def obtener_captcha_selenium(driver, wait, pausa_extra=0.0):
    """Función wrapper para compatibilidad"""
    bot.setup(driver, wait)
    return bot.obtener_captcha(pausa_extra)

def preprocesar_captcha():
    """Función wrapper para compatibilidad"""
    return bot.preprocesar_captcha()

def resolver_captcha():
    """Función wrapper para compatibilidad"""
    return bot.resolver_captcha()


# Variables globales para compatibilidad
CHARS = config.CHARS
IDX2CHAR = {i: c for i, c in enumerate(CHARS)}
session = ort.InferenceSession(config.MODELO_CRNN_PATH) if os.path.exists(config.MODELO_CRNN_PATH) else None

# ══════════════════════════════════════════════════════════════════
# TABLA DE CONFUSIONES VISUALES
# ══════════════════════════════════════════════════════════════════

CONFUSION_PAIRS = [
    ('e', ['c', 'o', '0']),
    ('c', ['e', 'o', '0']),
    ('p', ['b', 'q', 'd']),
    ('b', ['p', 'd', '6']),
    ('r', ['n', 'u']),
    ('n', ['r', 'u', 'm']),
    ('v', ['u', 'y', 'w']),
    ('u', ['v', 'n', 'w']),
    ('a', ['o', 'e', '4']),
    ('g', ['9', 'q', '6']),
    ('q', ['g', '9', 'p']),
    ('g', ['9', 'q', '6', 'a', 'y']),
    ('f', ['t', '7', '5']),
    ('5', ['S', 's', 'Z', 'g', 'f']),
    ('w', ['v', 'n', 'u', 'y']),
    ('n', ['r', 'u', 'm', 'w', 'H']),
    ('d', ['b', 'p', '0']),
    ('i', ['l', '1', 'j']),
    ('l', ['1', 'i', 'j']),
    ('m', ['n', 'rn', 'w']),
    ('s', ['5', 'S', 'z']),
    ('z', ['2', 'Z', 's']),
    ('f', ['t', '7']),
    ('t', ['f', '7', 'l']),
    ('7', ['T', '1', 'l', 'f']),
    ('T', ['7', '1']),
    ('6', ['b', 'G', 'g']),
    ('G', ['6', 'C']),
    ('5', ['S', 's', 'Z']),
    ('S', ['5', '8', 's']),
    ('0', ['O', 'Q', 'D', 'o']),
    ('O', ['0', 'Q', 'o']),
    ('1', ['l', 'I', '7', 'i']),
    ('8', ['B', '3', 'S']),
    ('2', ['Z', 'z', 'r']),
    ('9', ['q', 'g', 'p']),
    ('3', ['8', 'B', 'E']),
    ('4', ['A', 'H', 'a']),
    ('b', ['p', '6', 'G', 'g']),
    ('z', ['s', '2', 'S', '5']),
    ('n', ['H', 'h', 'r', 'u', 'm']),   # ← 'H' no estaba
    ('H', ['n', 'N', 'M']), 
        # n/H — el caso exacto del log
    ('n', ['H', 'h', 'r', 'u', 'm', 'N']),
    ('H', ['n', 'N', 'M', 'h']),
    # v/y — el otro fallo del log  
    ('v', ['y', 'Y', 'V', 'u', 'w']),
    ('y', ['v', 'V', 'Y', '7', 'g']),
    ('V', ['Y', 'y', 'v', 'U', 'W']),
    ('Y', ['V', 'y', 'v', '7']),
    # d minúscula — frecuente en este captcha
    ('d', ['cl', 'b', 'p', '0', 'o']),
    # a minúscula con fuente sans-serif pequeña
    ('a', ['o', 'e', '4', 'ci']),
    # Nuevas confusiones ampliadas
    ('O', ['0', 'o']),
    ('0', ['O', 'o', 'Q']),
    ('I', ['1', 'l', 'i']),
    ('1', ['I', 'l', 'i', '7']),
    ('S', ['5', 's', '8']),
    ('5', ['S', 's', '8']),
    ('B', ['8', '3']),
    ('8', ['B', '3', 'S']),
]

_CONFUSION_MAP = {k: v for k, v in CONFUSION_PAIRS}

# ══════════════════════════════════════════════════════════════════
# SETUP
# ══════════════════════════════════════════════════════════════════

# Inicializar logging
setup_logging()

ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
os.makedirs(config.CARPETA_FAILS, exist_ok=True)
os.makedirs(config.CARPETA_OK,    exist_ok=True)

reader = easyocr.Reader(['en'], gpu=False)

_OK_FILL  = PatternFill("solid", fgColor="C6EFCE")
_NOK_FILL = PatternFill("solid", fgColor="FFEB9C")
_ERR_FILL = PatternFill("solid", fgColor="FFC7CE")
_OK_FONT  = Font(bold=True,  color="276221", name="Arial", size=9)
_NOK_FONT = Font(bold=False, color="9C5700", name="Arial", size=9)
_ERR_FONT = Font(bold=False, color="9C0006", name="Arial", size=9)


# ══════════════════════════════════════════════════════════════════
# [V11-1] LONGITUD FIJA 5 CHARS
# ══════════════════════════════════════════════════════════════════

def texto_valido(texto):
    """[CAMBIO] Ahora acepta cualquier texto no vacío para procesar TODOS"""
    return bool(texto and len(texto) >= 1)  # Aceptar cualquier cosa no vacía


def normalizar_caso(texto: str) -> str:
    """
    Este captcha usa minúsculas + dígitos.
    Convertir todo a minúsculas antes de votar evita que
    'HDAYS' y 'hdays' cuenten como candidatos separados.
    Excepción: dígitos no se tocan.
    """
    candidato_lower = texto.lower()
    if texto_valido(candidato_lower):
        return candidato_lower
    return texto


def normalizar_a_5(texto: str) -> str:
    if not texto:
        return ""
    texto = re.sub(r'[^A-Za-z0-9]', '', texto)
    n = len(texto)
    if n == 5:
        return texto
    if n < 4:
        return ""
    if n > 7:
        dedup = texto[0]
        for c in texto[1:]:
            if c != dedup[-1]:
                dedup += c
        texto = dedup
        n = len(texto)
        if n > 7:
            return ""

    SOSPECHOSOS_INICIO = set('XxKkIlRr17')
    SOSPECHOSOS_FINAL  = set('XxKkIlRr17')

    if n == 4:
        return ""

    if n == 6:
        quitar_inicio = texto[0] in SOSPECHOSOS_INICIO
        quitar_final  = texto[-1] in SOSPECHOSOS_FINAL
        if quitar_inicio and not quitar_final:
            return texto[1:]
        if quitar_final and not quitar_inicio:
            return texto[:-1]
        if quitar_inicio and quitar_final:
            return texto[1:]
        return texto[1:]

    if n == 7:
        if texto[0] in SOSPECHOSOS_INICIO and texto[-1] in SOSPECHOSOS_FINAL:
            candidato = texto[1:-1]
            if len(candidato) == 5:
                return candidato
        if texto[0] in SOSPECHOSOS_INICIO:
            candidato = texto[1:]
            if len(candidato) == 6:
                return candidato[:-1] if candidato[-1] in SOSPECHOSOS_FINAL else candidato[1:]
        if texto[-1] in SOSPECHOSOS_FINAL:
            candidato = texto[:-1]
            if len(candidato) == 6:
                return candidato[1:] if candidato[0] in SOSPECHOSOS_INICIO else candidato[:-1]
        return texto[1:-1]

    return ""


def limpiar_texto(texto):
    reemplazos = {
        "O": "0", "o": "0",
        "I": "1", "l": "1",
        "S": "5", "s": "5",
    }
    return "".join(reemplazos.get(c, c) for c in texto)


def _penalty_longitud(texto):
    return 1.0 if len(texto) == 5 else 0.0


def penalizar_rareza(texto: str) -> float:
    penal = 1.0
    raros_extremo = set('QZJW')
    if texto and texto[0].upper() in raros_extremo:
        penal *= 0.82
    if texto and texto[-1].upper() in raros_extremo:
        penal *= 0.82
    if re.search(r'[A-Z]{4,}', texto.upper()):
        penal *= 0.85
    return penal


def penalizar_1_vs_7(texto: str) -> float:
    if texto.count('1') == 1 and sum(c.isdigit() for c in texto) == 1:
        return 0.7
    return 1.0


# ══════════════════════════════════════════════════════════════════
# [V11-2] MUTACIONES
# ══════════════════════════════════════════════════════════════════

def generar_mutaciones(captcha: str, max_mut: int = MAX_MUTACIONES) -> list:
    ambiguos   = set(_CONFUSION_MAP.keys())
    mutaciones = []
    for i, c in enumerate(captcha):
        for alt in _CONFUSION_MAP.get(c, []):
            mutado = captcha[:i] + alt + captcha[i+1:]
            if texto_valido(mutado):
                score = sum(1 for ch in mutado if ch in ambiguos)
                mutaciones.append((score, i, mutado))
    mutaciones.sort(key=lambda x: (-x[0], x[1]))
    vistos    = set()
    resultado = []
    for _, _, m in mutaciones:
        if m not in vistos and m != captcha:
            vistos.add(m)
            resultado.append(m)
    return resultado[:max_mut]


# ══════════════════════════════════════════════════════════════════
# [V12-5] DETECCIÓN DE CAPTCHA REPETIDO
# ══════════════════════════════════════════════════════════════════

_ultimo_hash_captcha = None


def captcha_es_nuevo(path="captcha_original.png") -> bool:
    global _ultimo_hash_captcha
    try:
        with open(path, "rb") as f:
            h = hashlib.md5(f.read()).hexdigest()
        if h == _ultimo_hash_captcha:
            print("  ⚠️  Captcha igual al anterior (caché) — misma imagen")
            return False
        _ultimo_hash_captcha = h
        return True
    except Exception:
        return True


# ══════════════════════════════════════════════════════════════════
# [V12-6] CALIBRACIÓN DESDE FAILS (retroalimentación automática)
# ══════════════════════════════════════════════════════════════════

def calibrar_confusion_pairs_desde_fails():
    """
    Lee los JSON de captcha_fails/ al iniciar.
    Detecta qué mutaciones se probaron más veces sin éxito.
    Imprime los pares más frecuentes para guiar ajuste de CONFUSION_PAIRS.
    No modifica el código — es una guía de calibración.
    """
    patron = {}
    total_fails = 0
    for fname in os.listdir(config.CARPETA_FAILS):
        if not fname.endswith(".json"):
            continue
        try:
            with open(os.path.join(config.CARPETA_FAILS, fname)) as f:
                data = json.load(f)
        except Exception:
            continue
        total_fails += 1
        captcha_original = data.get("leido", "")
        mutaciones       = data.get("mutaciones", [])
        for mut in mutaciones:
            if len(mut) != 5 or len(captcha_original) != 5:
                continue
            for i, (co, cm) in enumerate(zip(captcha_original, mut)):
                if co != cm:
                    key = (i, co, cm)
                    patron[key] = patron.get(key, 0) + 1

    if total_fails == 0:
        return
    print(f"\n  📊 Calibración desde {total_fails} fails guardados:")
    top = sorted(patron.items(), key=lambda x: -x[1])[:10]
    for (pos, orig, mut), cnt in top:
        print(f"    pos={pos} '{orig}'→'{mut}' falló {cnt}×  "
              f"{'← añadir a CONFUSION_PAIRS' if (orig,mut) not in [(k,v2) for k,v in CONFUSION_PAIRS for v2 in v] else ''}")
    print()


# ══════════════════════════════════════════════════════════════════
# ESTADÍSTICAS
# ══════════════════════════════════════════════════════════════════

class EstadisticasCaptcha:
    VARIANTES = [
        "full_otsu", "full_gray", "full_bil", "full_clahe",
        "full_sharp", "full_deskew", "full_thick",
        "full_rot_-6", "full_rot_-3", "full_rot_+3", "full_rot_+6",
        "roi_otsu", "roi_gray", "roi_bil", "roi_t70",
        "roi_rot_-6", "roi_rot_-3", "roi_rot_+3", "roi_rot_+6",
        "roi_clahe", "roi_sharp", "roi_noline", "roi_cc", "roi_thick",
        "dark_gamma", "dark_clahe", "dark_inv_sharp", "dark_adaptive",
        "dark_stroke", "dark_morph_close", "dark_freq", "dark_inpaint",
        "mutacion",
        # V12
        "tess_full_otsu", "tess_roi_otsu", "tess_dark_gamma",
        "seg_chars", "pos_voting", "ransac",
    ]

    def __init__(self):
        self.inicio           = datetime.now()
        self.total            = 0
        self.captcha_ok       = 0
        self.captcha_fail     = 0
        self.sin_resultado    = 0
        self.one_digit_almost = 0
        self.mutaciones_ok    = 0
        self.var_hits         = {v: {"ok": 0, "total": 0} for v in self.VARIANTES}
        self.intentos_total  = 0
        self.tiempos       = []
        self.grupos        = []
        self._grupo_actual = self._nuevo_grupo(1)
        self.log           = []

    @staticmethod
    def _nuevo_grupo(numero):
        return {
            "grupo": numero, "inicio": datetime.now().strftime("%H:%M:%S"),
            "total": 0, "captcha_ok": 0, "captcha_fail": 0,
            "sin_resultado": 0, "intentos": 0, "tiempos": [], "estados": {},
        }

    def registrar(self, doc, captcha_leido, variante, captcha_aceptado,
                  tiempo_seg, estado, intentos, fue_mutacion=False,
                  un_digito_al_menos=False):
        self.total          += 1
        self.intentos_total += intentos
        if un_digito_al_menos:
            self.one_digit_almost += 1
        if captcha_aceptado:
            self.captcha_ok += 1
            self.tiempos.append(tiempo_seg)
            if fue_mutacion:
                self.mutaciones_ok += 1
            v = "mutacion" if fue_mutacion else variante
            if v in self.var_hits:
                self.var_hits[v]["ok"] += 1
        else:
            self.captcha_fail += 1
        v = "mutacion" if fue_mutacion else variante
        if v in self.var_hits:
            self.var_hits[v]["total"] += 1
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
            "fue_mutacion": fue_mutacion,
            "uno_digito_aproximado": un_digito_al_menos,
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
              f"Intentos prom: {g['intentos']/n:.2f}  │  Tiempo prom: {t:.1f}s")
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
        print(f"  OK vía mutación:      {self.mutaciones_ok} "
              f"({self.mutaciones_ok/max(self.captcha_ok,1)*100:.1f}% de OK)")
        print(f"  Casi OK 1-dígito:     {self.one_digit_almost} "
              f"({self.one_digit_almost/max(1,self.total)*100:.1f}% del total)")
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
            tag = (" ← TESS" if v.startswith("tess")
                   else " ← SEG"  if v == "seg_chars"
                   else " ← POS"  if v == "pos_voting"
                   else " ← dark" if v.startswith("dark")
                   else " ← roi"  if v.startswith("roi")
                   else " ← MUT"  if v == "mutacion" else "")
            print(f"    {v:<26} {bar:<20} {pct:5.1f}%  "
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
                    "mutaciones_ok": self.mutaciones_ok,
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
# SELENIUM — CAPTCHA
# ══════════════════════════════════════════════════════════════════

def obtener_captcha_selenium(driver, wait, pausa_extra=0.0):
    if pausa_extra > 0:
        print(f"  ⏳ Pausa anti-bloqueo: {pausa_extra:.1f}s")
        time.sleep(pausa_extra)
    try:
        img_elem = wait.until(EC.presence_of_element_located(
            (By.XPATH, "//img[contains(@src,'kaptcha') or "
                       "contains(@src,'captcha') or "
                       "contains(@src,'Captcha')]")))
        WebDriverWait(driver, 10).until(
            lambda d: d.execute_script(
                "var imgs = document.querySelectorAll("
                "  'img[src*=\"kaptcha\"], img[src*=\"captcha\"], img[src*=\"Captcha\"]'"
                ");"
                "if (!imgs.length) return false;"
                "var img = imgs[0];"
                "return img.complete && img.naturalWidth > 0 && img.naturalHeight > 0;"
            )
        )
        img_elem.screenshot("captcha_original.png")
        size = os.path.getsize("captcha_original.png")
        if size < 200:
            print(f"  ⚠️  Screenshot demasiado pequeño ({size} bytes)")
            return False

        img = cv2.imread("captcha_original.png")
        if img is None:
            print("  ⚠️  Imagen no válida (no se puede leer)")
            return False

        # Filtro de legibilidad [REFACTOR] Más permisivo - confiar en OCR
        if not captcha_legible(img):
            print("  ℹ️  Legibilidad baja pero procesando de todas formas... (OCR ensemble manejará)")
            # NO retornar False - permitir que OCR intente procesar

        h, w = img.shape[:2]
        if w < 70 or h < 20 or w > 500 or h > 180:
            print(f"  ⚠️  Dimensiones inválidas del captcha ({w}x{h})")
            return False

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, 8)
        num_chars = sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 40)

        if num_chars < 2:
            print(f"  ⚠️  Captcha inválido: muy pocos componentes detectados ({num_chars})")
            try:
                fallback = []
                if TESSERACT_DISPONIBLE:
                    fallback.extend(ocr_tesseract(gray, "fallback_2comps"))
                fallback.extend(ocr_sobre(gray, "fallback_2comps"))

                fallback = [c for c in fallback
                            if len(c[0]) == config.LONGITUD_CAPTCHA and re.fullmatch(r"[A-Z0-9]{%d}" % config.LONGITUD_CAPTCHA, c[0])]

                if fallback:
                    print(f"  ✅  OCR fallback sugiere '{fallback[0][0]}' (longitud {config.LONGITUD_CAPTCHA}), captcha válido")
                    return True
                print("  ❌  Captcha inválido no recuperable (pocos componentes + OCR fallback)")
                return False
            except Exception as e:
                print(f"  ❌  Fallback OCR falló: {e}")
                return False

        if num_chars == 2:
            print("  ⚠️  Captcha con 2 componentes; posible fusión de caracteres, lo tomo de todos modos.")

        if num_chars > 25:
            print(f"  ⚠️  Captcha inválido: demasiados componentes ({num_chars})")
            return False

        print(f"  📥 Captcha via Selenium screenshot ({size} bytes, {w}x{h}, {num_chars} componentes)")
        return True
    except Exception as e:
        print(f"  ❌ Error obteniendo captcha: {e}")
        return False



_wait_global = None

def captcha_legible(img, min_area=20, min_altura=8):
    """Verifica si el captcha tiene contenido procesable
    [REFACTOR] Validación mucho más permisiva - confiar en OCR ensemble CRNN"""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, 8)

        alturas = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            h    = stats[i, cv2.CC_STAT_HEIGHT]
            if area >= min_area:
                alturas.append(h)

        # Aceptar si hay al menos 1 componente identificado
        if len(alturas) < 1:
            return False
        if len(alturas) > 0 and np.mean(alturas) < min_altura:
            return False
        return True
    except Exception:
        return True  # Si falla validación, permitir que OCR lo intente

def descargar_captcha(driver, wait=None, pausa_extra=0.0):
    return obtener_captcha_selenium(driver, wait or _wait_global, pausa_extra)


# ══════════════════════════════════════════════════════════════════
# UTILIDADES DE IMAGEN
# ══════════════════════════════════════════════════════════════════

def limpiar_ruido(binaria, min_area=200):
    inv = cv2.bitwise_not(binaria)
    n, labels, cv_stats, _ = cv2.connectedComponentsWithStats(inv, 8)
    clean = np.zeros_like(inv)
    for i in range(1, n):
        if cv_stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255
    return cv2.bitwise_not(clean)


def calcular_factor_escala(w, objetivo=1200):
    return max(1, min(6, round(objetivo / max(w, 1))))


def unsharp_mask(gray, strength=1.5):
    blurred   = cv2.GaussianBlur(gray, (3, 3), 1.0)
    sharpened = cv2.addWeighted(gray, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def normalizar_contraste(gray):
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)


def resaltar_texto_tophat(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)


def eliminar_linea_morfo(img):
    kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 3))
    detectar = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    return cv2.subtract(img, detectar)


def thicken_letters(img, kernel_size=(2, 2), iterations=2):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    return cv2.dilate(img, kernel, iterations=iterations)


# ══════════════════════════════════════════════════════════════════
# [V12-3] RANSAC PARA LÍNEA DIAGONAL
# ══════════════════════════════════════════════════════════════════

def eliminar_linea_ransac(gray):
    """
    Ajusta la línea diagonal usando RANSAC (200 iteraciones) sobre
    los píxeles oscuros de la imagen. Más preciso que HoughLinesP
    cuando la línea cruza por encima de letras.
    Devuelve la imagen con la línea eliminada por inpainting TELEA.
    """
    _, thresh = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = gray.shape

    # Recopilar perfil de píxeles oscuros por columna
    perfil_col = []
    for col in range(w):
        col_data   = thresh[:, col]
        pxs_oscuros = np.where(col_data > 0)[0]
        if len(pxs_oscuros) == 0:
            continue
        # Para cada columna, guardar TODOS los pxs oscuros (no solo la mediana)
        # así el RANSAC puede elegir el que pertenece a la línea
        for py in pxs_oscuros:
            perfil_col.append((col, int(py)))

    if len(perfil_col) < w * 0.3:
        return gray  # no hay datos suficientes

    pts = np.array(perfil_col)
    xs  = pts[:, 0].astype(float)
    ys  = pts[:, 1].astype(float)

    mejor_inliers = np.zeros(len(xs), dtype=bool)
    mejor_m, mejor_b = 0.0, float(h // 2)

    rng = np.random.default_rng(42)
    for _ in range(200):
        idx = rng.choice(len(xs), 2, replace=False)
        x1, y1 = xs[idx[0]], ys[idx[0]]
        x2, y2 = xs[idx[1]], ys[idx[1]]
        if abs(x2 - x1) < 1:
            continue
        m    = (y2 - y1) / (x2 - x1)
        b    = y1 - m * x1
        # Solo considerar pendientes de línea diagonal (no vertical/horizontal)
        if not (0.05 < abs(m) < 3.0):
            continue
        pred_y   = m * xs + b
        inliers  = np.abs(ys - pred_y) < 5
        if inliers.sum() > mejor_inliers.sum():
            mejor_inliers = inliers
            mejor_m, mejor_b = m, b

    # Necesitamos al menos el 25% de columnas como inliers
    columnas_inliers = len(set(xs[mejor_inliers].astype(int)))
    if columnas_inliers < w * 0.25:
        print(f"  ⚠️  RANSAC: línea no detectada con certeza ({columnas_inliers} cols)")
        return gray

    # Crear máscara de la línea y aplicar inpainting
    mascara = np.zeros((h, w), np.uint8)
    for col in range(w):
        y_linea = int(mejor_m * col + mejor_b)
        y1 = max(0, y_linea - 5)
        y2 = min(h, y_linea + 5)
        mascara[y1:y2, col] = 255

    print(f"  ✂️  RANSAC línea: pendiente={mejor_m:.3f} intercepto={mejor_b:.1f}")
    return cv2.inpaint(gray, mascara, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


# ══════════════════════════════════════════════════════════════════
# ELIMINACIÓN DE LÍNEA — MÉTODOS ANTERIORES (mantenidos)
# ══════════════════════════════════════════════════════════════════

def detectar_mascara_linea(gray_inv, w):
    mascara = np.zeros_like(gray_inv)
    lineas  = cv2.HoughLinesP(
        gray_inv, rho=1, theta=np.pi/180,
        threshold=int(w * 0.12),
        minLineLength=int(w * 0.30),
        maxLineGap=25,
    )
    if lineas is None:
        return mascara
    for seg in lineas:
        x1, y1, x2, y2 = seg[0]
        angulo = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if 10 < angulo < 80:
            cv2.line(mascara, (x1, y1), (x2, y2), 255, 5)
    return mascara


def eliminar_linea_con_inpainting(gray):
    _, thresh = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w    = gray.shape
    mascara = detectar_mascara_linea(thresh, w)
    if cv2.countNonZero(mascara) < 10:
        return gray
    print(f"  ✂️  Inpainting línea diagonal")
    return cv2.inpaint(gray, mascara, inpaintRadius=4, flags=cv2.INPAINT_TELEA)


def eliminar_linea_diagonal(gray_inv):
    resultado = gray_inv.copy()
    h, w = gray_inv.shape
    n, labels, cv_stats, _ = cv2.connectedComponentsWithStats(gray_inv, 8)
    for i in range(1, n):
        area = cv_stats[i, cv2.CC_STAT_AREA]
        bw   = cv_stats[i, cv2.CC_STAT_WIDTH]
        bh   = cv_stats[i, cv2.CC_STAT_HEIGHT]
        if area == 0:
            continue
        largo = max(bw, bh)
        ancho = min(bw, bh)
        if largo > w * 0.60 and ancho <= 10 and area < largo * 6:
            resultado[labels == i] = 0
            print(f"  ✂️  CC línea: area={area} largo={largo} ancho={ancho}")
    return resultado


def eliminar_lineas_hough(binaria):
    h, w   = binaria.shape
    limpio = binaria.copy()
    inv    = cv2.bitwise_not(binaria)
    lineas = cv2.HoughLinesP(inv, 1, np.pi/180,
                              threshold=int(w*0.10),
                              minLineLength=int(w*0.25),
                              maxLineGap=30)
    if lineas is not None:
        for seg in lineas:
            x1, y1, x2, y2 = seg[0]
            angulo = abs(math.degrees(math.atan2(y2-y1, x2-x1)))
            if 10 < angulo < 80:
                cv2.line(limpio, (x1,y1), (x2,y2), 255, 6)
    return limpio


def eliminar_lineas_hough_agresivo(binaria):
    h, w   = binaria.shape
    limpio = binaria.copy()
    inv    = cv2.bitwise_not(binaria)
    lineas = cv2.HoughLinesP(inv, 1, np.pi/180,
                              threshold=int(w*0.08),
                              minLineLength=int(w*0.20),
                              maxLineGap=35)
    if lineas is not None:
        for seg in lineas:
            x1, y1, x2, y2 = seg[0]
            cv2.line(limpio, (x1,y1), (x2,y2), 255, 7)
    return limpio


def eliminar_componentes_lineales(binaria):
    h, w  = binaria.shape
    inv   = cv2.bitwise_not(binaria)
    n, labels, st, _ = cv2.connectedComponentsWithStats(inv, 8)
    limpio = binaria.copy()
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < 1500:
            continue
        longitud = max(ww, hh)
        grosor   = min(ww, hh)
        if longitud < max(w, h) * 0.6:
            continue
        if grosor > max(w, h) * 0.2:
            continue
        limpio[labels == i] = 255
    return limpio


def variante_separar_chars(img_bin):
    """
    Erosiona horizontalmente para separar caracteres que están
    conectados por píxeles delgados (línea diagonal, kerning ajustado).
    Útil cuando la segmentación devuelve 1 solo CC para todo el captcha.
    """
    inv = cv2.bitwise_not(img_bin)
    k_sep = cv2.getStructuringElement(cv2.MORPH_RECT, (3,1))
    eroded = cv2.erode(inv, k_sep, iterations=1)
    k_rec = cv2.getStructuringElement(cv2.MORPH_RECT, (1,3))
    recovered = cv2.dilate(eroded, k_rec, iterations=1)
    return cv2.bitwise_not(recovered)


def variante_erosion_vertical(img_bin):
    """
    Erosión vertical suave: elimina la línea diagonal que conecta
    todos los caracteres sin romper las letras en sí.
    """
    inv = cv2.bitwise_not(img_bin)
    k   = cv2.getStructuringElement(cv2.MORPH_RECT, (1,2))
    eroded = cv2.erode(inv, k, iterations=1)
    return cv2.bitwise_not(eroded)


# ══════════════════════════════════════════════════════════════════
# FONDO OSCURO
# ══════════════════════════════════════════════════════════════════

def es_fondo_oscuro(gray):
    h, w = gray.shape
    borde_y = max(1, int(h * 0.08))
    borde_x = max(1, int(w * 0.08))
    interior = gray[borde_y:h - borde_y, borde_x:w - borde_x]
    p5  = float(np.percentile(interior, 5))
    p50 = float(np.percentile(interior, 50))
    oscuro = p5 < 40 and p50 < 120
    print(f"  🎨 p5={p5:.0f} p50={p50:.0f} → {'OSCURO' if oscuro else 'CLARO'}")
    return oscuro


def rotar(gray, angulo):
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w/2, h/2), angulo, 1.0)
    return cv2.warpAffine(gray, M, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def deskew(gray):
    _, thresh = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    lineas = cv2.HoughLines(thresh, 1, np.pi/180, threshold=40)
    if lineas is None:
        return gray
    angulos_cand = []
    for lin in lineas[:40]:
        _, theta = lin[0]
        a = math.degrees(theta) - 90
        if abs(a) < 15:
            angulos_cand.append(a)
    if len(angulos_cand) < 3:
        return gray
    am = float(np.median(angulos_cand))
    if abs(am) < 3.0:
        return gray
    concordantes = sum(1 for a in angulos_cand if abs(a - am) < 5.0)
    if concordantes < 5:
        return gray
    am = max(-10.0, min(10.0, am))
    print(f"  📐 Deskew: {am:.1f}°")
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w/2, h/2), am, 1.0)
    return cv2.warpAffine(gray, M, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def calcular_roi_dinamico(gray, fondo_oscuro=False):
    h = gray.shape[0]
    if fondo_oscuro:
        _, mask = cv2.threshold(gray, 55, 255, cv2.THRESH_BINARY)
    else:
        _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if contornos:
        ys = [cv2.boundingRect(c)[1]
              for c in contornos if cv2.contourArea(c) > 80]
        if ys:
            return max(min(ys) + 12, int(h * 0.20))
    return int(h * 0.28)


def variante_stroke_recover(gray, min_area=200):
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_h    = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k_h)
    k_v    = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, k_v)
    closed_inv   = cv2.bitwise_not(closed)
    closed_clean = eliminar_linea_diagonal(closed_inv)
    return limpiar_ruido(cv2.bitwise_not(closed_clean), min_area)


def variante_morph_close(gray, min_area=200):
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k, iterations=2)
    hough  = eliminar_lineas_hough(cv2.bitwise_not(closed))
    return limpiar_ruido(cv2.bitwise_not(hough), min_area)


def variante_freq_filter(gray):
    f       = np.float32(gray)
    dft     = cv2.dft(f, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_sh  = np.fft.fftshift(dft)
    h, w    = gray.shape
    mascara = np.zeros((h, w, 2), np.float32)
    cy, cx  = h//2, w//2
    cv2.circle(mascara, (cx, cy), min(h,w)//2, (1,1), -1)
    cv2.circle(mascara, (cx, cy), 3, (0,0), -1)
    fshift   = dft_sh * mascara
    f_ishift = np.fft.ifftshift(fshift)
    img_back = cv2.idft(f_ishift)
    img_back = cv2.magnitude(img_back[:,:,0], img_back[:,:,1])
    cv2.normalize(img_back, img_back, 0, 255, cv2.NORM_MINMAX)
    resultado = np.uint8(img_back)
    _, thresh = cv2.threshold(resultado, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def variantes_fondo_oscuro(gray_original, fx, min_area=250):
    variantes  = {}
    gray_s = cv2.resize(gray_original, None, fx=fx, fy=fx,
                        interpolation=cv2.INTER_CUBIC)
    gray   = normalizar_contraste(gray_s)

    gray_inp = eliminar_linea_con_inpainting(gray)
    gray_th  = resaltar_texto_tophat(gray_inp)
    gamma    = 0.45
    lut      = np.array([((i/255.0)**gamma)*255 for i in range(256)], np.uint8)
    gam      = cv2.LUT(gray_th, lut)
    gam_inv  = cv2.bitwise_not(gam)
    _, g_ot  = cv2.threshold(gam_inv, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    g_l  = limpiar_ruido(g_ot, min_area)
    g_l  = eliminar_linea_morfo(g_l)
    inv  = cv2.bitwise_not(g_l)
    inv  = eliminar_linea_diagonal(inv)
    variantes["dark_gamma"] = eliminar_lineas_hough(cv2.bitwise_not(inv))

    bgr    = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    lab    = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4,4))
    l_eq   = clahe.apply(l)
    g_lab  = cv2.cvtColor(
        cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR),
        cv2.COLOR_BGR2GRAY)
    g_lab_i = eliminar_linea_con_inpainting(g_lab)
    _, lab_t = cv2.threshold(cv2.bitwise_not(g_lab_i), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes["dark_clahe"] = limpiar_ruido(eliminar_linea_morfo(lab_t), min_area)

    gray_th2 = resaltar_texto_tophat(gray)
    sharp    = unsharp_mask(cv2.bitwise_not(gray_th2), strength=2.0)
    _, sh_t  = cv2.threshold(sharp, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sh   = limpiar_ruido(eliminar_linea_morfo(sh_t), min_area)
    inv2 = eliminar_linea_diagonal(cv2.bitwise_not(sh))
    variantes["dark_inv_sharp"] = eliminar_lineas_hough(cv2.bitwise_not(inv2))

    adapt = cv2.adaptiveThreshold(
        cv2.bitwise_not(gray), 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        blockSize=15, C=4)
    variantes["dark_adaptive"] = limpiar_ruido(eliminar_linea_morfo(adapt), min_area)

    variantes["dark_stroke"]     = variante_stroke_recover(gray, min_area)
    variantes["dark_morph_close"]= variante_morph_close(gray, min_area)

    try:
        variantes["dark_freq"] = variante_freq_filter(gray)
    except Exception as e:
        print(f"  ⚠️  dark_freq: {e}")

    g_inp = eliminar_linea_con_inpainting(gray)
    _, inp_t = cv2.threshold(cv2.bitwise_not(g_inp), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes["dark_inpaint"] = limpiar_ruido(inp_t, min_area)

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

    h, w        = img_orig.shape[:2]
    gray_raw    = cv2.cvtColor(img_orig, cv2.COLOR_BGR2GRAY)
    fondo_negro = es_fondo_oscuro(gray_raw)
    img_norm    = cv2.bitwise_not(img_orig) if fondo_negro else img_orig

    variantes  = {}
    clahe_std  = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4,4))

    # ── FULL ─────────────────────────────────────────────────────
    fx     = calcular_factor_escala(w, objetivo=1200)
    img_up = cv2.resize(img_norm, None, fx=fx, fy=fx,
                        interpolation=cv2.INTER_CUBIC)
    gray_up = cv2.cvtColor(img_up, cv2.COLOR_BGR2GRAY)
    print(f"  🔍 ×{fx} ({w}→{w*fx}px) | {'oscuro' if fondo_negro else 'claro'}")

    # [V12-3] RANSAC antes de las variantes estándar
    gray_ransac = eliminar_linea_ransac(gray_up)

    gun  = normalizar_contraste(gray_ransac)
    guth = resaltar_texto_tophat(gun)

    _, otsu   = cv2.threshold(gun, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    full_otsu = limpiar_ruido(otsu, min_area=400)
    variantes["full_otsu"]  = full_otsu
    variantes["full_gray"]  = gun
    variantes["full_thick"] = thicken_letters(full_otsu)

    for ang in (-6, -3, 3, 6):
        g_rot = normalizar_contraste(rotar(gray_ransac, ang))
        _, otsu_rot = cv2.threshold(g_rot, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variantes[f"full_rot_{ang:+d}"] = limpiar_ruido(otsu_rot, 400)

    bil = cv2.bilateralFilter(gun, 9, 75, 75)
    _, bil_t = cv2.threshold(bil, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes["full_bil"]   = limpiar_ruido(bil_t, 400)
    variantes["full_clahe"] = limpiar_ruido(clahe_std.apply(gun), 400)

    sharp = unsharp_mask(guth, strength=1.5)
    _, sh_t = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes["full_sharp"] = limpiar_ruido(eliminar_linea_morfo(sh_t), 400)

    gray_desk = deskew(gun)
    _, desk_t = cv2.threshold(gray_desk, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes["full_deskew"] = limpiar_ruido(desk_t, 400)

    # ── ROI ──────────────────────────────────────────────────────
    gray_norm = cv2.cvtColor(img_norm, cv2.COLOR_BGR2GRAY)
    y0 = calcular_roi_dinamico(gray_norm, fondo_oscuro=fondo_negro)
    x0 = int(w * 0.15)
    roi = img_norm[y0:h, x0:w]

    fr     = calcular_factor_escala(roi.shape[1], objetivo=1200)
    roi_up = cv2.resize(roi, None, fx=fr, fy=fr,
                        interpolation=cv2.INTER_CUBIC)
    gr  = normalizar_contraste(cv2.cvtColor(roi_up, cv2.COLOR_BGR2GRAY))

    _, ro    = cv2.threshold(gr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    roi_otsu = limpiar_ruido(ro, 300)
    variantes["roi_otsu"]  = roi_otsu
    variantes["roi_gray"]  = gr
    variantes["roi_thick"] = thicken_letters(roi_otsu)

    for ang in (-6, -3, 3, 6):
        r_rot = normalizar_contraste(rotar(gr, ang))
        _, ro_rot = cv2.threshold(r_rot, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variantes[f"roi_rot_{ang:+d}"] = limpiar_ruido(ro_rot, 300)

    br = cv2.bilateralFilter(gr, 9, 75, 75)
    _, br_t = cv2.threshold(br, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes["roi_bil"]   = limpiar_ruido(br_t, 300)

    _, t70 = cv2.threshold(gr, 70, 255, cv2.THRESH_BINARY)
    variantes["roi_t70"]   = limpiar_ruido(t70, 300)
    variantes["roi_clahe"] = limpiar_ruido(clahe_std.apply(gr), 300)

    sharp_r = unsharp_mask(gr, strength=1.5)
    _, srt  = cv2.threshold(sharp_r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    roi_cl  = limpiar_ruido(eliminar_linea_morfo(srt), 300)
    variantes["roi_cc"]    = eliminar_componentes_lineales(roi_cl)

    inv_roi  = cv2.bitwise_not(roi_cl)
    inv_roi  = eliminar_linea_diagonal(inv_roi)
    variantes["roi_sharp"] = eliminar_lineas_hough(cv2.bitwise_not(inv_roi))

    rn  = cv2.bilateralFilter(gr, 9, 75, 75)
    _, rnt = cv2.threshold(rn, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rnt = limpiar_ruido(rnt, 300)
    rnt = eliminar_lineas_hough(rnt)
    variantes["roi_noline"] = eliminar_lineas_hough_agresivo(rnt)

    # ── DARK ─────────────────────────────────────────────────────
    if fondo_negro:
        print(f"  🌑 Generando variantes dark...")
        g_roi_orig = cv2.cvtColor(img_orig[y0:h, x0:w], cv2.COLOR_BGR2GRAY)
        variantes.update(variantes_fondo_oscuro(g_roi_orig, fx=fr, min_area=250))

    return variantes


# ══════════════════════════════════════════════════════════════════
# [V12-1] OCR TESSERACT
# ══════════════════════════════════════════════════════════════════

def ocr_tesseract(img, nombre):
    """
    [V12-1] Tesseract con PSM 8 (una palabra), 7 (una línea), 6 (bloque).
    Devuelve lista de (texto, confianza_fija).
    """
    if not TESSERACT_DISPONIBLE:
        return []

    candidatos = []
    vistos     = set()
    ALLOWLIST  = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    configs    = [
        f"--psm 8 --oem 3 -c tessedit_char_whitelist={ALLOWLIST}",
        f"--psm 7 --oem 3 -c tessedit_char_whitelist={ALLOWLIST}",
        f"--psm 6 --oem 3 -c tessedit_char_whitelist={ALLOWLIST}",
    ]

    # Tesseract trabaja mejor con imágenes BGR o PIL
    if len(img.shape) == 2:
        img_tess = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img_tess = img

    for cfg in configs:
        try:
            texto = pytesseract.image_to_string(img_tess, config=cfg).strip()
            limpio = re.sub(r'[^A-Za-z0-9]', '', texto.upper())
            if not limpio or limpio in vistos:
                continue
            vistos.add(limpio)
            # Confianza fija media para Tesseract (calibrable según rendimiento real)
            candidatos.append((limpio, 0.65))
            print(f"  [TESS-{nombre}] '{limpio}'")
        except Exception as e:
            print(f"  [TESS-{nombre}] error: {e}")

    return candidatos


# ══════════════════════════════════════════════════════════════════
# [V11-4] OCR EASYOCR (DOS CONFIGURACIONES)
# ══════════════════════════════════════════════════════════════════

def ocr_sobre(img, nombre):
    """[V11-4] Dos pasadas EasyOCR + [V12-1] Tesseract, deduplicadas."""
    candidatos = []
    vistos     = set()

    configs_easy = [
        dict(width_ths=0.7, height_ths=0.75, min_size=8,  paragraph=False),
        dict(width_ths=0.5, height_ths=0.50, min_size=5,  paragraph=False),
    ]

    for cfg in configs_easy:
        try:
            res = reader.readtext(
                img, detail=1,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                **cfg
            )
            for (_, texto, conf) in res:
                limpio = re.sub(r'[^A-Za-z0-9]', '', texto.upper())
                if not limpio or conf < config.CONF_MIN:
                    if limpio:
                        print(f"  [{nombre}] '{limpio}' ({conf:.2f}) ← desc")
                    continue
                if limpio not in vistos:
                    vistos.add(limpio)
                    candidatos.append((limpio, conf))
                    print(f"  [{nombre}] '{limpio}' ({conf:.2f})")
        except Exception as e:
            print(f"  [{nombre}] OCR error: {e}")
            break

    # [V12-1] Agregar Tesseract
    for texto_tess, conf_tess in ocr_tesseract(img, nombre):
        if texto_tess not in vistos:
            vistos.add(texto_tess)
            candidatos.append((texto_tess, conf_tess))

    # [V12-3] Agregar CRNN ONNX
    try:
        texto_crnn = ocr_crnn_onnx(img)
        if texto_crnn and len(texto_crnn) == 5 and texto_crnn not in vistos:
            vistos.add(texto_crnn)
            candidatos.append((texto_crnn, 0.85))  # confianza fija alta para CRNN
            print(f"  [crnn] '{texto_crnn}' (0.85)")
    except Exception as e:
        print(f"  [crnn] OCR error: {e}")

    return candidatos


# ══════════════════════════════════════════════════════════════════
# [V12-2] SEGMENTACIÓN CARÁCTER A CARÁCTER
# ══════════════════════════════════════════════════════════════════

def _merge_cc_cercanos(chars_cc, umbral_x=10):
    """
    Fusiona bounding boxes de componentes muy cercanos en X.
    Los trozos rotos de un mismo carácter (puntos, barras, acentos) se unen.
    """
    if not chars_cc:
        return []
    grupos = [[chars_cc[0]]]
    for cc in chars_cc[1:]:
        ultimo = grupos[-1][-1]
        fin_ultimo = ultimo[0] + ultimo[2]
        if cc[0] - fin_ultimo < umbral_x:
            grupos[-1].append(cc)
        else:
            grupos.append([cc])
    resultado = []
    for g in grupos:
        x  = min(c[0] for c in g)
        y  = min(c[1] for c in g)
        x2 = max(c[0] + c[2] for c in g)
        y2 = max(c[1] + c[3] for c in g)
        resultado.append((x, y, x2 - x, y2 - y))
    return resultado


def ocr_segmentado_por_chars(img_bin):
    """
    [V12-2] Segmenta la imagen en 5 componentes (uno por carácter),
    hace OCR individual y reconstruye el captcha completo.
    Solo actúa cuando se detectan exactamente 5 segmentos tras el merge.
    Devuelve lista de (texto_5chars, score) o [] si falla.
    """
    inv = cv2.bitwise_not(img_bin)
    n, labels, cv_stats, _ = cv2.connectedComponentsWithStats(inv, 8)

    h_img, w_img = img_bin.shape
    area_min = (h_img * w_img) * 0.004
    area_max = (h_img * w_img) * 0.30

    chars_cc = []
    for i in range(1, n):
        area = cv_stats[i, cv2.CC_STAT_AREA]
        cx   = cv_stats[i, cv2.CC_STAT_LEFT]
        cy   = cv_stats[i, cv2.CC_STAT_TOP]
        cw   = cv_stats[i, cv2.CC_STAT_WIDTH]
        ch_h = cv_stats[i, cv2.CC_STAT_HEIGHT]
        if area_min <= area <= area_max:
            chars_cc.append((cx, cy, cw, ch_h))

    # Ordenar por X
    chars_cc.sort(key=lambda c: c[0])

    # Merge de CC cercanos (trozos del mismo char)
    umbral_x = max(4, int(w_img * 0.03))
    merged   = _merge_cc_cercanos(chars_cc, umbral_x=umbral_x)

    if len(merged) != 5:
        print(f"  [SEG] {len(merged)} segmentos detectados — necesito 5, omitiendo")
        return []

    captcha_chars = []
    confs_chars   = []

    for idx, (x, y, bw, bh) in enumerate(merged):
        pad = max(6, int(min(bw, bh) * 0.15))
        x1  = max(0, x - pad)
        y1  = max(0, y - pad)
        x2  = min(w_img, x + bw + pad)
        y2  = min(h_img, y + bh + pad)
        roi_char = img_bin[y1:y2, x1:x2]

        # Escalar cada char a tamaño estándar para OCR
        roi_up = cv2.resize(roi_char, (72, 108), interpolation=cv2.INTER_CUBIC)

        # EasyOCR con width_ths alto para leer todo el roi como un solo char
        char_leido = ""
        conf_char  = 0.0
        try:
            res = reader.readtext(
                roi_up, detail=1,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                width_ths=2.0, height_ths=2.0, min_size=3, paragraph=False
            )
            if res:
                char_leido = re.sub(r'[^A-Za-z0-9]', '', res[0][1].upper())
                conf_char  = res[0][2]
                # Tomar solo el primer carácter si se leen varios
                if len(char_leido) > 1:
                    char_leido = char_leido[0]
        except Exception:
            pass

        # Fallback Tesseract para el char individual
        if not char_leido and TESSERACT_DISPONIBLE:
            try:
                ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
                txt = pytesseract.image_to_string(
                    roi_up,
                    config=f"--psm 10 --oem 3 -c tessedit_char_whitelist={ALLOWLIST}"
                ).strip()
                char_leido = re.sub(r'[^A-Za-z0-9]', '', txt.upper())
                if len(char_leido) > 1:
                    char_leido = char_leido[0]
                if char_leido:
                    conf_char = 0.55  # confianza fija Tesseract char-mode

            except Exception:
                pass

        print(f"  [SEG] char[{idx}] '{char_leido}' ({conf_char:.2f})")
        captcha_chars.append(char_leido)
        confs_chars.append(conf_char if char_leido else 0.0)

    if any(c == "" for c in captcha_chars):
        print(f"  [SEG] Algunos chars vacíos — resultado descartado")
        return []

    texto = "".join(captcha_chars)
    conf_media = sum(confs_chars) / len(confs_chars)

    if len(texto) == 5:
        print(f"  [SEG] ✅ '{texto}' conf_media={conf_media:.2f}")
        return [(texto, conf_media * 1.15)]  # boost por segmentación exitosa

    return []


def ocr_crnn_fixed(img_gray):
    """CRNN con decodificación CTC correcta (no elimina repetidos)"""
    if not session:
        return None

    try:
        # Resize a 200x60 (dimensiones esperadas por el modelo CRNN)
        img = cv2.resize(img_gray, (200, 60))
        img = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
        input_tensor = img[np.newaxis, np.newaxis, :, :]

        # Inferencia
        outputs = session.run(None, {"input": input_tensor})
        logits = outputs[0][0]  # (T, C) - tiempo x clases

        # CTC decode correcto (greedy con blanks)
        pred = np.argmax(logits, axis=1)
        texto = []
        prev = -1
        for i in range(len(pred)):
            if pred[i] != 0:  # No es blank
                if i == 0 or pred[i] != pred[i-1]:  # Permitir repetidos consecutivos
                    texto.append(IDX2CHAR.get(pred[i], "?"))
                # Si es igual al anterior, solo agregar si no es blank (CTC permite AA)
                elif pred[i] != prev:
                    texto.append(IDX2CHAR.get(pred[i], "?"))
            prev = pred[i]

        return ''.join(texto)[:5]

    except Exception as e:
        print(f"  [CRNN] Error: {e}")
        return None


# ══════════════════════════════════════════════════════════════════
# POST-PROCESAMIENTO OCR
# ══════════════════════════════════════════════════════════════════

def limpiar_resultado_ocr(texto: str) -> str:
    if not texto:
        return ""
    texto = re.sub(r'[^A-Za-z0-9]', '', texto).upper()

    if len(texto) > 5 and texto[0] in ('X', 'K'):
        candidato = texto[1:]
        norm = normalizar_a_5(candidato)
        if norm:
            print(f"  🔧 {texto[0]}-inicial: '{texto}' → '{candidato}'")
            texto = candidato

    if 'T' in texto:
        chars = list(texto)
        for i in range(len(chars)):
            if chars[i] == 'T':
                prev_n = i > 0 and chars[i-1].isdigit()
                next_n = i < len(chars)-1 and chars[i+1].isdigit()
                if prev_n or (i == 0 and next_n):
                    chars[i] = '7'
        texto = ''.join(chars)

    if 'Z' in texto:
        chars = list(texto)
        for i in range(len(chars)):
            if chars[i] == 'Z':
                prev_n = i > 0 and chars[i-1].isdigit()
                next_n = i < len(chars)-1 and chars[i+1].isdigit()
                if prev_n and next_n:
                    chars[i] = '2'
        texto = ''.join(chars)

    texto = normalizar_a_5(texto)
    if not texto:
        return ""
    return limpiar_texto(texto)


# ══════════════════════════════════════════════════════════════════
# LEVENSHTEIN Y FAMILIA
# ══════════════════════════════════════════════════════════════════

def _levenshtein(a: str, b: str) -> int:
    if a == b: return 0
    la, lb = len(a), len(b)
    if la == 0: return lb
    if lb == 0: return la
    fila = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        fila_ant = fila[:]
        fila[0]  = i
        for j, cb in enumerate(b, 1):
            fila[j] = min(fila_ant[j]+1, fila[j-1]+1,
                          fila_ant[j-1]+(ca != cb))
    return fila[lb]


def reranking_por_vecindad(votos: dict, textos: list) -> str:
    """
    Para cada candidato, calcula un score de consenso que incluye
    los votos de todos los candidatos a distancia Levenshtein <= 1.
    Esto evita que un candidato aislado con score alto gane sobre
    un clúster de candidatos similares con score medio.
    """
    score_consenso = {}
    for t in textos:
        d = votos[t]
        score_propio = sum(d["scores"]) / len(d["scores"]) * d["n"]
        score_vecinos = 0.0
        for otro in textos:
            if otro == t:
                continue
            dist = _levenshtein(t, otro)
            if dist == 1:
                dv = votos[otro]
                score_vecinos += (sum(dv["scores"]) / len(dv["scores"])) * 0.40
            elif dist == 2:
                dv = votos[otro]
                score_vecinos += (sum(dv["scores"]) / len(dv["scores"])) * 0.15
        score_consenso[t] = score_propio + score_vecinos

    mejor = max(textos, key=lambda t: score_consenso[t])
    print(f"  🔁 Reranking vecindad → '{mejor}' (sc_consenso={score_consenso[mejor]:.2f})")
    return mejor


def _familia(nombre: str) -> str:
    if nombre.startswith("tess"):   return "tess"
    if nombre in ("seg_chars", "pos_voting"): return "synthetic"
    if nombre.startswith("dark"):   return "dark"
    if nombre.startswith("roi"):    return "roi"
    return "full"


def _score_original(d: dict) -> float:
    media = sum(d["scores"]) / len(d["scores"])
    penal = 0.15 if media < 0.55 else 0.0
    return d["max"]*0.6 + media*0.3 + d["n"]*0.1 - penal


# ══════════════════════════════════════════════════════════════════
# [V12-4] VOTO POR POSICIÓN
# ══════════════════════════════════════════════════════════════════

def votar_por_posicion(todos: list) -> tuple:
    """
    [V12-4] Acumula votos por cada posición 0-4 entre todos los
    candidatos de 5 chars. Reconstruye el captcha más probable
    carácter a carácter — útil cuando el OCR lee 4/5 chars bien.

    Devuelve (texto, confianza_pos).
    """
    votos_pos = [{} for _ in range(5)]
    for texto, score, _ in todos:
        if len(texto) != 5:
            continue
        for i, ch in enumerate(texto):
            votos_pos[i][ch] = votos_pos[i].get(ch, 0.0) + score

    resultado = ""
    ratios = []
    for i, vp in enumerate(votos_pos):
        if not vp:
            return "", 0.0
        mejor_char = max(vp, key=lambda c: vp[c])
        total = sum(vp.values())
        ratio = vp[mejor_char] / total if total > 0 else 0.0
        ratios.append(ratio)
        top3 = sorted(vp.items(), key=lambda x: -x[1])[:3]
        print(f"  [POS-{i}] {top3}")
        resultado += mejor_char

    conf_promedio = sum(ratios) / len(ratios)

    if not any(ch.isdigit() for ch in resultado):
        print(f"  ⚠️  Voto por posición omitido: resultado sin dígito '{resultado}'")
        return "", 0.0

    if conf_promedio < 0.40:
        print(f"  ⚠️  Voto por posición demasiado inseguro (prom={conf_promedio:.2f})")
        return "", 0.0

    print(f"  🗳️  Voto por posición: '{resultado}' (conf_prom={conf_promedio:.2f})")
    return resultado, conf_promedio


def resolver_con_confianza(todos: list) -> tuple:
    """
    Devuelve (mejor_candidato, confianza_relativa, candidato_alternativo).
    Si la confianza relativa es baja (< 1.50), el caller puede intentar
    el alternativo si el primero es rechazado, SIN pedir un nuevo captcha.
    """
    # reconstruir votos simples de todos los candidatos
    votos = {}
    for texto, score, _ in todos:
        if texto not in votos:
            votos[texto] = {"scores": [], "n": 0}
        votos[texto]["scores"].append(score)
        votos[texto]["n"] += 1

    textos = list(votos.keys())
    if not textos:
        return "", 0.0, ""

    def score_total(t):
        d = votos[t]
        return (sum(d["scores"]) / len(d["scores"])) * d["n"]

    orden = sorted(textos, key=score_total, reverse=True)
    mejor = orden[0]
    if len(orden) == 1:
        return mejor, 1.0, ""

    segundo = orden[1]
    sc1 = score_total(mejor)
    sc2 = score_total(segundo)
    confianza = sc1 / max(sc2, 0.001)
    print(f"  🔀 Resolver con confianza: mejor='{mejor}' conf={confianza:.2f} -> alternativo='{segundo}'")
    return mejor, confianza, segundo


# ══════════════════════════════════════════════════════════════════
# RESOLVER CAPTCHA
# ══════════════════════════════════════════════════════════════════

def resolver_captcha():
    try:
        variantes = preprocesar_captcha()
    except Exception as e:
        print(f"  ❌ Preprocesamiento: {e}")
        return "", "desconocida"

    todos = []  # (texto_5chars, score, nombre_variante)

    for nombre, img_v in variantes.items():
        # Boosts por familia
        if nombre.startswith("dark"):   boost = 0.32
        elif nombre.startswith("roi"):  boost = 0.06
        else:                           boost = 0.00

        if nombre.startswith("full"):                   boost += 0.10
        if nombre in ("roi_sharp", "dark_gamma",
                      "dark_inv_sharp"):                boost += 0.08
        if nombre in ("full_thick", "roi_thick",
                      "roi_cc"):                        boost += 0.10
        if nombre == "roi_noline":                      boost += 0.12
        if nombre in ("dark_stroke", "dark_inpaint"):   boost += 0.15
        if nombre == "dark_morph_close":                boost += 0.10
        if nombre == "dark_freq":                       boost += 0.08

        for texto_raw, conf in ocr_sobre(img_v, nombre):
            texto5 = limpiar_resultado_ocr(texto_raw)
            if not texto5 or not texto_valido(texto5):
                continue

            pen = penalizar_rareza(texto5)

            variantes_texto = {texto5: 1.0}
            primer = texto5[0]
            subs = {
                "7":"T", "T":"7", "Z":"2", "2":"Z",
                "3":"S", "S":"3", "Y":"7", "N":"W",
                "O":"0", "0":"O", "D":"0", "Q":"0",
            }
            if primer in subs:
                alt = subs[primer] + texto5[1:]
                if texto_valido(alt):
                    variantes_texto[alt] = 0.65

            CONF_MEDIA = {'T': 'X', '1': 'X', 'W': 'X', 'X': 'T'}
            for i, ch in enumerate(texto5):
                if ch in CONF_MEDIA:
                    alt = texto5[:i] + CONF_MEDIA[ch] + texto5[i+1:]
                    if texto_valido(alt) and alt not in variantes_texto:
                        variantes_texto[alt] = 0.60

            for i, ch in enumerate(texto5):
                if ch in _CONFUSION_MAP:
                    for alt in _CONFUSION_MAP[ch]:
                        variant = texto5[:i] + alt + texto5[i+1:]
                        if not texto_valido(variant) or variant in variantes_texto:
                            continue
                        peso = 0.55
                        if ch == '1' and alt == '7': peso = 0.75
                        elif ch == '7' and alt == '1': peso = 0.65
                        variantes_texto[variant] = peso

            for var_txt, peso in variantes_texto.items():
                # [V12-1] Boost adicional si viene de Tesseract
                boost_tess = 0.20 if nombre.startswith("tess") else 0.0
                score = (conf + boost + boost_tess) * pen * peso
                score *= penalizar_1_vs_7(var_txt)
                var_normalizado = normalizar_caso(var_txt)
                todos.append((var_normalizado, score, nombre))

        # [V12-2] Segmentación carácter a carácter sobre variantes clave
        if nombre in ("full_otsu", "roi_otsu", "dark_gamma",
                      "full_thick", "roi_thick"):
            for texto_seg, score_seg in ocr_segmentado_por_chars(img_v):
                texto5 = limpiar_resultado_ocr(texto_seg)
                if texto5 and texto_valido(texto5):
                    todos.append((texto5, score_seg, "seg_chars"))

    if not todos:
        return "", "desconocida"

    # [V12-4] Añadir candidato de voto por posición
    candidato_pos, pos_conf = votar_por_posicion(todos)
    if candidato_pos and texto_valido(candidato_pos) and pos_conf >= 0.45:
        print(f"  🗳️  Voto por posición: '{candidato_pos}' (pos_conf={pos_conf:.2f})")
        # Score sintético alto: señal fuerte de consenso
        todos.append((candidato_pos, min(0.9, 0.5 + pos_conf / 2), "pos_voting"))
    elif candidato_pos:
        print(f"  ⚠️  Candidato pos_voting rechazado por baja confianza ({pos_conf:.2f})")

    # Acumular votos
    votos: dict = {}
    for texto, score, variante in todos:
        if texto not in votos:
            votos[texto] = {
                "max": score, "n": 0, "variante": variante,
                "scores": [], "familias": set(),
            }
        d = votos[texto]
        d["n"] += 1
        d["scores"].append(score)
        d["familias"].add(_familia(variante))
        if score > d["max"]:
            d["max"]      = score
            d["variante"] = variante

    textos = list(votos.keys())

    def metricas(t):
        d = votos[t]
        cercanos = sum(votos[o]["n"] for o in textos
                       if o != t and _levenshtein(t, o) <= 1)
        return {
            "familias":   len(d["familias"]),
            "exactos":    d["n"],
            "cercanos":   cercanos,
            "score_orig": _score_original(d),
        }

    cons = {t: metricas(t) for t in textos}

    def ranking(t):
        c  = cons[t]
        d  = votos[t]
        media_score = sum(d["scores"]) / len(d["scores"])
        bonus_fam   = 1.0 + (c["familias"] - 1) * 0.15
        n_dig = sum(1 for ch in t if ch.isdigit())
        bonus_dig = 1.0 + min(2, n_dig) * 0.1
        score_pond  = (media_score * bonus_fam + d["max"] * 0.25) * bonus_dig
        return (c["familias"], score_pond, c["exactos"], c["cercanos"])

    mejor_ranking = max(textos, key=ranking)
    mejor_rerank  = reranking_por_vecindad(votos, textos)
    if mejor_ranking != mejor_rerank:
        print(f"  🔄 Cambio de mejor: ranking='{mejor_ranking}' → reranking='{mejor_rerank}'")

    # Preferir ranking original si su score es mejor y evita elecciones muy extrañas
    score_ranking = _score_original(votos[mejor_ranking])
    score_rerank  = _score_original(votos[mejor_rerank])
    if score_ranking >= score_rerank * 1.08:
        print(f"  🔒 Mantengo mejor_ranking '{mejor_ranking}' vs rerank '{mejor_rerank}' (score {score_ranking:.2f} > {score_rerank:.2f})")
        mejor = mejor_ranking
    else:
        mejor = mejor_rerank

    # Si hay candidatos con número y la solución elegida no tiene, elige candidato con número si es comparable.
    def tiene_digito(txt):
        return bool(re.search(r"\d", txt))

    if not tiene_digito(mejor):
        candidatos_con_digito = [t for t in textos if tiene_digito(t)]
        if candidatos_con_digito:
            mejor_digit = max(candidatos_con_digito, key=ranking)
            if ranking(mejor_digit) >= ranking(mejor):
                print(f"  🔒 Cambio a candidato con dígito '{mejor_digit}' en lugar de '{mejor}'")
                mejor = mejor_digit

    m     = votos[mejor]
    c     = cons[mejor]
    resultado = limpiar_texto(mejor)

    if resultado != mejor:
        print(f"  🔧 limpiar_texto: '{mejor}' → '{resultado}'")

    print(f"\n  ✅ '{resultado}' | var={m['variante']}"
          f" | votos={c['exactos']} | fam={c['familias']}"
          f" | ~={c['cercanos']} | sc={c['score_orig']:.2f}")

    otro_mejor = None
    un_digito = False
    if len(textos) > 1:
        segundo = sorted(textos, key=ranking, reverse=True)[1]
        dist = _levenshtein(mejor, segundo)
        if dist == 1 and len(mejor) == len(segundo):
            mism = [(i, a, b) for i, (a, b) in enumerate(zip(mejor, segundo)) if a != b]
            if len(mism) == 1:
                i, a, b = mism[0]
                if a.isdigit() or b.isdigit():
                    un_digito = True
                    otro_mejor = segundo
                    print(f"  🔍 [1-dígito] mejor='{mejor}' segundo='{segundo}' pos={i} {a}->{b}")

    if un_digito:
        print(f"  📈  SEMI-OK: un dígito distinto entre top-2")

    for alt in sorted(textos, key=ranking, reverse=True)[:4]:
        if alt == mejor: continue
        ca = cons[alt]
        print(f"     alt '{alt}' v={ca['exactos']} f={ca['familias']}"
              f" ~={ca['cercanos']} sc={ca['score_orig']:.2f}")

    # Confianza relativa / alternativa
    mejor_conf, confianza, alternativo = resolver_con_confianza(todos)
    if confianza < 1.5 and alternativo:
        print(f"  🔀 Baja confianza ({confianza:.2f}), candidato alternativo '{alternativo}'")

    return resultado, m["variante"], confianza, alternativo, un_digito


# ══════════════════════════════════════════════════════════════════
# GUARDAR CAPTCHAS
# ══════════════════════════════════════════════════════════════════

def guardar_captcha_fallido(captcha_leido, intento, mutaciones_probadas=None):
    ts   = datetime.now().strftime("%H%M%S_%f")[:10]
    base = os.path.join(config.CARPETA_FAILS, f"fail_{ts}_i{intento}_{captcha_leido}")
    try:
        shutil.copy("captcha_original.png", base + ".png")
        with open(base + ".json", "w") as f:
            json.dump({
                "leido":      captcha_leido,
                "intento":    intento,
                "mutaciones": mutaciones_probadas or [],
                "ts":         ts,
            }, f)
    except Exception:
        pass


def guardar_captcha_ok(captcha_leido):
    ts   = datetime.now().strftime("%H%M%S_%f")[:10]
    dest = os.path.join(config.CARPETA_OK, f"ok_{ts}_{captcha_leido}.png")
    try:
        shutil.copy("captcha_original.png", dest)
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════
# SELENIUM — HELPERS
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


def _find_element_flexible(driver, wait, estrategias: list, timeout=10):
    for by, selector in estrategias:
        try:
            elem = WebDriverWait(driver, timeout).until(
                EC.presence_of_element_located((by, selector)))
            return elem
        except Exception:
            continue
    return None


def _encontrar_campo_captcha(driver, wait):
    return _find_element_flexible(driver, wait, [
        (By.ID,           "searchForm:inCaptcha"),
        (By.CSS_SELECTOR, "input[id$=':inCaptcha']"),
        (By.CSS_SELECTOR, "input[name$=':inCaptcha']"),
        (By.CSS_SELECTOR, "input[id*='aptcha']:not([type='hidden'])"),
        (By.CSS_SELECTOR, "input[name*='aptcha']:not([type='hidden'])"),
        (By.XPATH, "//img[contains(@src,'kaptcha')]"
                   "/following::input[@type='text'][1]"),
        (By.XPATH, "//img[contains(@src,'captcha')]"
                   "/following::input[@type='text'][1]"),
    ])


def _encontrar_boton_buscar(driver, wait):
    return _find_element_flexible(driver, wait, [
        (By.ID,           "searchForm:busquedaRCX"),
        (By.CSS_SELECTOR, "input[id$=':busquedaRCX']"),
        (By.CSS_SELECTOR, "button[id$=':busquedaRCX']"),
        (By.CSS_SELECTOR, "input[id*='busqueda']"),
        (By.XPATH, "//input[@type='submit' and contains(@id,'busqueda')]"),
        (By.XPATH, "//button[contains(@id,'busqueda')]"),
        (By.XPATH, "//img[contains(@src,'kaptcha')]"
                   "/following::input[@type='submit'][1]"),
    ])


def _encontrar_campo_documento(driver, wait):
    return _find_element_flexible(driver, wait, [
        (By.ID,           "searchForm:documento"),
        (By.CSS_SELECTOR, "input[id$=':documento']"),
        (By.CSS_SELECTOR, "input[name$=':documento']"),
        (By.XPATH, "//input[@type='text' and contains(@id,'ocumento')]"),
    ])


def _encontrar_select_tipo(driver, wait):
    return _find_element_flexible(driver, wait, [
        (By.ID,           "searchForm:tiposBusqueda"),
        (By.CSS_SELECTOR, "select[id$=':tiposBusqueda']"),
        (By.CSS_SELECTOR, "select[name$=':tiposBusqueda']"),
        (By.XPATH, "//select[contains(@id,'tipo') or contains(@id,'Tipo')]"),
    ])


def enviar_captcha_campo(driver, wait, captcha: str) -> bool:
    try:
        campo = _encontrar_campo_captcha(driver, wait)
        if not campo:
            print("  ❌ No se encontró campo captcha")
            return False
        driver.execute_script(
            "arguments[0].scrollIntoView({block:'center'});", campo)
        campo.clear()
        campo.send_keys(captcha)

        boton = _encontrar_boton_buscar(driver, wait)
        if not boton:
            print("  ❌ No se encontró botón buscar")
            return False
        driver.execute_script(
            "arguments[0].scrollIntoView({block:'center'});", boton)
        time.sleep(0.3)
        driver.execute_script("arguments[0].click();", boton)
        return True
    except Exception as e:
        print(f"  ❌ enviar_captcha_campo: {e}")
        return False


def enviar_formulario_con_tokens(driver, wait, doc, captcha):
    try:
        select_elem = _encontrar_select_tipo(driver, wait)
        if select_elem:
            try:
                Select(select_elem).select_by_visible_text(
                    "DOCUMENTO (NUIP/NIP/Tarjeta de Identidad)")
            except Exception:
                try:
                    Select(select_elem).select_by_index(1)
                except Exception:
                    pass

        campo_doc = _encontrar_campo_documento(driver, wait)
        if campo_doc:
            driver.execute_script(
                "arguments[0].scrollIntoView({block:'center'});", campo_doc)
            campo_doc.clear()
            campo_doc.send_keys(doc)
        else:
            print("  ⚠️  No se encontró campo documento")

        esperar()
        return enviar_captcha_campo(driver, wait, captcha)
    except Exception as e:
        print(f"  ❌ Error formulario: {e}")
        return False


def captcha_rechazado_en_pagina(driver) -> bool:
    page = driver.page_source.lower()
    return ("captcha" in page and
            any(p in page for p in ("incorrecto", "inválido", "invalid",
                                    "incorrect", "wrong")))


def extraer_nombres(driver):
    def buscar(sufijo):
        try:
            elem = driver.find_element(
                By.CSS_SELECTOR, f"[id$=':{sufijo}']")
            return elem.text.strip()
        except Exception:
            pass
        try:
            return driver.find_element(By.ID, f"j_idt6:{sufijo}").text.strip()
        except Exception:
            return ""

    pn = buscar("primerNombre")
    sn = buscar("segundoNombre")
    pa = buscar("primerApellido")
    sa = buscar("segundoApellido")
    return pn, sn, pa, sa


# ══════════════════════════════════════════════════════════════════
# SELENIUM — CONSULTA PRINCIPAL
# ══════════════════════════════════════════════════════════════════

def consultar(driver, wait, doc):
    global _wait_global
    _wait_global = wait

    ultimo_captcha             = ""
    ultima_variante            = "desconocida"
    captcha_rechazado_anterior = False

    for intento in range(1, MAX_INTENTOS + 1):
        try:
            driver.get(URL)
            esperar()

            btn = _find_element_flexible(driver, wait, [
                (By.ID,           "controlador:consultasId"),
                (By.CSS_SELECTOR, "[id$=':consultasId']"),
                (By.CSS_SELECTOR, "[id*='consultas']"),
                (By.XPATH, "//a[contains(@id,'consulta') or "
                           "contains(text(),'Consulta') or "
                           "contains(text(),'consulta')]"),
            ])
            if btn:
                driver.execute_script(
                    "arguments[0].scrollIntoView({block:'center'});", btn)
                time.sleep(0.3)
                driver.execute_script("arguments[0].click();", btn)

            pausa_extra = (random.uniform(3.0, 6.0)
                           if captcha_rechazado_anterior else 0.0)
            captcha_rechazado_anterior = False

            try:
                wait.until(EC.presence_of_element_located(
                    (By.XPATH,
                     "//img[contains(@src,'kaptcha') or "
                     "contains(@src,'captcha') or "
                     "contains(@src,'Captcha')]")))
            except Exception:
                print(f"  ⚠️  Imagen captcha no encontrada [{intento}]")
                continue

            if not obtener_captcha_selenium(driver, wait,
                                            pausa_extra=pausa_extra):
                print(f"  ❌ No se pudo obtener captcha [{intento}]")
                captcha_rechazado_anterior = True
                continue

            # [V12-5] Detectar si el captcha es el mismo que el anterior
            if not captcha_es_nuevo():
                print(f"  ⚠️  Forzando recarga por captcha repetido")
                driver.refresh()
                time.sleep(2)
                if not obtener_captcha_selenium(driver, wait):
                    continue

            time.sleep(0.4)
            captcha, variante, confianza, alternativo, un_digito = resolver_captcha()
            ultimo_captcha    = captcha
            ultima_variante   = variante

            # [CAMBIO] No descartar por longitud — procesar TODOS los captchas
            if not captcha:
                print(f"  ⚠️  Captcha vacío [{intento}/{MAX_INTENTOS}]")
                guardar_captcha_fallido(captcha, intento)
                captcha_rechazado_anterior = True
                continue

            ok = enviar_formulario_con_tokens(driver, wait, doc, captcha)
            if not ok:
                captcha_rechazado_anterior = True
                continue

            esperar()

            if captcha_rechazado_en_pagina(driver):
                if confianza < 1.5 and alternativo:
                    print(f"  🔀 Confianza baja ({confianza:.2f}), probando alternativo: '{alternativo}'")
                    ok_alt = enviar_captcha_campo(driver, wait, alternativo)
                    if ok_alt:
                        time.sleep(1.5)
                        if not captcha_rechazado_en_pagina(driver):
                            print(f"  ✅ Alternativo aceptado: '{alternativo}'")
                            captcha = alternativo
                            ultima_variante = 'pos_voting_alt'
                        else:
                            print("  ⚠️ Alternativo rechazado, sigue con mutaciones")

                if captcha_rechazado_en_pagina(driver):
                    print(f"  ❌ Rechazado — probando mutaciones de '{captcha}'")

                    mutaciones = generar_mutaciones(captcha)
                    mut_probadas = []
                    exito_mutacion = False

                    for mutado in mutaciones:
                        mut_probadas.append(mutado)
                        print(f"  🔄 Mutación: '{captcha}' → '{mutado}'")

                        ok_mut = enviar_captcha_campo(driver, wait, mutado)
                        if not ok_mut:
                            continue

                        time.sleep(1.5)

                        if not captcha_rechazado_en_pagina(driver):
                            print(f"  ✅ Mutación aceptada: '{mutado}'")
                            captcha = mutado
                            exito_mutacion = True
                            break

                if not exito_mutacion:
                    guardar_captcha_fallido(
                        ultimo_captcha, intento, mut_probadas)
                    captcha_rechazado_anterior = True
                    if intento == MAX_INTENTOS:
                        return ("", "", "", "",
                                ultimo_captcha, ultima_variante,
                                False, intento, False)
                    continue

            pn, sn, pa, sa = extraer_nombres(driver)
            fue_mutacion   = (captcha != ultimo_captcha)

            if pn:
                print(f"  ✅ {pn} {sn} {pa} {sa}")
                guardar_captcha_ok(captcha)
            else:
                print(f"  ℹ️  Sin resultado [{intento}/{MAX_INTENTOS}]")

            return (pn, sn, pa, sa,
                    captcha, variante, True, intento, fue_mutacion, un_digito)

        except Exception as e:
            print(f"  ❌ Excepción intento {intento}: {e}")
            time.sleep(3)

    return ("", "", "", "",
            ultimo_captcha, ultima_variante, False, MAX_INTENTOS, False, False)


# ══════════════════════════════════════════════════════════════════
# VALIDACIÓN
# ══════════════════════════════════════════════════════════════════

def _tokens(nombre):
    return set(re.sub(r'\bDE[L]?\b', '', nombre.upper()).split())


def validar_nombres(nombre_excel, nombre_portal):
    if nombre_excel.upper() == nombre_portal.upper():
        return "OK"
    if _tokens(nombre_excel) == _tokens(nombre_portal):
        return "OK (sin partícula DE)"
    return f"DIFERENCIA: {nombre_portal}"


# ══════════════════════════════════════════════════════════════════
# EXCEL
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
    # [V12-6] Calibración desde fails al iniciar
    calibrar_confusion_pairs_desde_fails()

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
    print(f"  Total TI:         {total_ti}")
    print(f"  Ya validados:     {ya_validados}")
    print(f"  Pendientes:       {total_pend}")
    print(f"  Grupo:            {TAMANIO_GRUPO}  |  Intentos: {MAX_INTENTOS}")
    print(f"  Mutaciones/fallo: {MAX_MUTACIONES}")
    print(f"  CONF_MIN:         {config.CONF_MIN}")
    print(f"  Tesseract:        {'✅ activo' if TESSERACT_DISPONIBLE else '❌ no instalado'}")
    print(f"{'═'*62}\n")

    if total_pend == 0:
        print("  ✅ No hay pendientes.")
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
    grupos = [items[i:i+TAMANIO_GRUPO]
              for i in range(0, len(items), TAMANIO_GRUPO)]

    for num_grupo, grupo in enumerate(grupos, start=1):
        print(f"\n{'─'*62}")
        print(f"  ▶ GRUPO {num_grupo}/{len(grupos)}  — {len(grupo)} docs")
        print(f"{'─'*62}")

        for idx_g, (fila_ex, (doc, nombre_excel)) in enumerate(grupo, start=1):
            pos_global = (num_grupo-1)*TAMANIO_GRUPO + idx_g
            print(f"\n  [{pos_global}/{total_pend}] g{num_grupo} d{idx_g}")
            print(f"  {doc}  |  {nombre_excel}")

            t0 = time.time()
            try:
                pn, sn, pa, sa, cap, var, cap_ok, intentos, fue_mut, un_digito = \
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
                stats.registrar(
                    doc=doc, captcha_leido=cap, variante=var,
                    captcha_aceptado=cap_ok, tiempo_seg=tiempo,
                    estado=validacion, intentos=intentos,
                    fue_mutacion=fue_mut,
                    un_digito_al_menos=un_digito,
                )

            except Exception as e:
                print(f"  ❌ Error fatal: {e}")
                escribir_celda(ws, fila_ex, "", "ERROR")
                stats.registrar(doc, "", "desconocida", False,
                                time.time()-t0, "ERROR", 0)

            esperar(2, 4)

        wb.save(EXCEL_PATH)
        stats.cerrar_grupo()
        stats.guardar_json()

        if num_grupo < len(grupos):
            ultimo = stats.grupos[-1] if stats.grupos else {}
            fallos = ultimo.get("captcha_fail", 0)
            pausa  = random.uniform(30, 60) if fallos >= 7 \
                     else random.uniform(5, 12)
            print(f"\n  ⏸  Pausa: {pausa:.1f}s")
            time.sleep(pausa)

    wb.save(EXCEL_PATH)
    driver.quit()
    stats.imprimir_global(parcial=False)
    stats.guardar_json()

    print(f"{'═'*62}")
    print(f"  FINALIZADO  {datetime.now().strftime('%H:%M:%S')}")
    print(f"  Excel:   {EXCEL_PATH}")
    print(f"  Stats:   stats_captcha.json")
    print(f"  Fails:   {config.CARPETA_FAILS}/  (con .json de metadata)")
    print(f"  OK:      {config.CARPETA_OK}/")
    print(f"{'═'*62}\n")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("═" * 62)
    print("  CONSULTA AUTOMÁTICA REGISTRADURÍA v12.0")
    print("  [V12-1] Ensemble EasyOCR + Tesseract (PSM 8/7/6)")
    print("  [V12-2] Segmentación carácter a carácter (5 CC)")
    print("  [V12-3] RANSAC para línea diagonal (200 iter)")
    print("  [V12-4] Voto por posición (reconstrucción char-a-char)")
    print("  [V12-5] Detección captcha repetido (hash MD5)")
    print("  [V12-6] Calibración automática desde captcha_fails/")
    print("  + todo v11: mutaciones, inpainting, dark, roi, etc.")
    print("═" * 62)
    procesar()