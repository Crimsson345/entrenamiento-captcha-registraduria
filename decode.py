# ============================================================
# decode.py — decodificación CTC para inferencia
# Incluye: greedy decode + beam search simple
# Usar con el modelo CRNN entrenado
# ============================================================

import json
import os
import numpy as np
import torch


# ── Cargar config del modelo (CHARS, IMG_H, etc.) ────────────────
def cargar_config(config_path="crnn_config.json"):
    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f)
    # Fallback a los valores del captcha_model.py
    from captcha_model import CHARS, BLANK, NUM_CLASS, IMG_H, IMG_W
    return {
        "CHARS": CHARS, "BLANK": BLANK, "NUM_CLASS": NUM_CLASS,
        "IMG_H": IMG_H, "IMG_W": IMG_W,
        "mean": 0.5, "std": 0.5,
    }


_CONFIG = cargar_config()
CHARS   = _CONFIG["CHARS"]
BLANK   = _CONFIG["BLANK"]


def ctc_greedy_decode(log_probs_seq):
    """
    Decodificación greedy CTC.
    Entrada: Tensor T×C (log_softmax) o array numpy T×C
    Salida: string decodificado
    """
    if isinstance(log_probs_seq, torch.Tensor):
        indices = log_probs_seq.argmax(dim=1).tolist()
    else:
        indices = np.argmax(log_probs_seq, axis=1).tolist()

    chars = []
    prev  = None
    for idx in indices:
        if idx != prev:
            if idx != BLANK and idx < len(CHARS):
                chars.append(CHARS[idx])
            prev = idx
    return "".join(chars)


def ctc_beam_decode(log_probs_seq, beam_width=5):
    """
    Beam search CTC simple.
    Más preciso que greedy cuando hay ambigüedad entre caracteres similares
    (por ejemplo: 0 vs O, 1 vs I, 8 vs B).
    Entrada: Tensor T×C o array numpy T×C
    Salida: string con mayor probabilidad
    """
    if isinstance(log_probs_seq, torch.Tensor):
        probs = log_probs_seq.exp().cpu().numpy()
    else:
        probs = np.exp(log_probs_seq)

    T, C = probs.shape

    # Beam: lista de (prefijo_str, prob_acumulada)
    beams = [("", 1.0)]

    for t in range(T):
        new_beams = {}
        for prefix, prob in beams:
            for c in range(C):
                p = probs[t, c]
                if c == BLANK:
                    key = prefix
                elif prefix and prefix[-1] == CHARS[c]:
                    # Mismo char que el anterior → no añadir (colapso CTC)
                    key = prefix
                else:
                    key = prefix + CHARS[c] if c < len(CHARS) else prefix

                new_beams[key] = new_beams.get(key, 0.0) + prob * p

        # Mantener top beam_width
        beams = sorted(new_beams.items(), key=lambda x: -x[1])[:beam_width]

    return beams[0][0] if beams else ""


def resolver_con_modelo(img_preprocesada, model, device,
                        use_beam=False, beam_width=5):
    """
    Corre el modelo entrenado sobre una imagen ya preprocesada.
    img_preprocesada: numpy array H×W float32 [0,1] — ya normalizado
    Retorna: (texto_predicho, confianza_promedio)
    """
    cfg  = cargar_config()
    mean = cfg.get("mean", 0.5)
    std  = cfg.get("std",  0.5)

    # Normalizar
    img_norm = np.clip((img_preprocesada - mean) / std, -3.0, 3.0)

    tensor = torch.tensor(img_norm, dtype=torch.float32
                          ).unsqueeze(0).unsqueeze(0).to(device)  # 1×1×H×W

    model.eval()
    with torch.no_grad():
        log_probs = model(tensor)  # T×1×C

    seq = log_probs[:, 0, :]  # T×C

    if use_beam:
        texto = ctc_beam_decode(seq, beam_width=beam_width)
    else:
        texto = ctc_greedy_decode(seq)

    # Confianza: promedio de la prob máxima en cada timestep
    confianza = float(seq.exp().max(dim=1).values.mean().cpu())

    return texto, confianza
