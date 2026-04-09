# ============================================================
# captcha_model.py — v7  fixes reales para blank%=92%
# ============================================================
# DIAGNÓSTICO DE v6:
#
#   BUG 1 — flat_dim incorrecto en código vs comentario
#     El comentario dice "96 × 6 = 576" pero IMG_H // 8 = 50 // 8 = 6 ✓
#     Sin embargo Pool1(2,2) + Pool2(2,2) + Pool3(2,1) = altura 50→25→12→6.
#     El Pool4(1,1) NO reduce nada → altura final es 6.
#     flat_dim = 96 * 6 = 576. CORRECTO. Este no es el bug.
#
#   BUG 2 — Timesteps insuficientes para CTC (EL BUG REAL)
#     W=200 → Pool1(2,2)→100 → Pool2(2,2)→50 → Pool3(,1)→50 → Pool4(,1)→50
#     T=50 timesteps, label_len=4..8 chars.
#     CTC requiere T >= sum(label_len) + (label_len - 1) para los blanks
#     entre caracteres repetidos. Para label_len=6: mínimo T=11. OK en teoría.
#     PERO con BatchNorm durante entrenamiento con batch=8 y oversample=300,
#     los mismos 280 ejemplos se repiten ~1.07x → BN statistics se corrompen
#     con muestras repetidas casi idénticas → el modelo colapsa a blank.
#
#   BUG 3 — Bias de FC inicializado en 0 para TODAS las clases incluyendo BLANK
#     BLANK es la clase 62. Con init bias=0 para todas las 63 clases,
#     el modelo no tiene ningún sesgo a priori contra predecir blank.
#     Fix: inicializar bias del FC con -log(NUM_CLASS) para distribuir
#     probabilidad inicial uniforme, y luego aplicar un bias positivo
#     al blank para que cueste más predecirlo.
#     MEJOR FIX: inicializar bias[BLANK] = -2.0 para penalizar blank inicial.
#
#   BUG 4 — Dropout 0.2 en FC + Dropout2d 0.2 en CNN = demasiado dropout
#     con solo 280 muestras. El modelo no puede memorizar nada.
#     Fix: reducir dropout significativamente para dataset pequeño.
#
#   BUG 5 — SEBlock con r=4 en canales pequeños (16, 32)
#     16 // 4 = 4, pero max(4, 8) = 8 → bottleneck más grande que entrada.
#     Esto no explota pero desperdicia capacidad.
#
# FIXES v7:
#   1. FC bias inicializado: bias[BLANK] = -2.0 → penaliza blank al inicio
#   2. Dropout reducido: CNN 0.05/0.1/0.1, LSTM 0.1, FC 0.1
#   3. BatchNorm → LayerNorm en la proyección (más estable con muestras repetidas)
#   4. LSTM layers = 2 con dropout = 0.1 (era 0.3)
#   5. Arquitectura simplificada: menos parámetros = menos overfitting con 280 imgs
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

CHARS     = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
BLANK     = len(CHARS)      # 62
NUM_CLASS = len(CHARS) + 1  # 63

IMG_H = 50
IMG_W = 200

LSTM_HIDDEN = 128
LSTM_LAYERS = 2
DROPOUT_L   = 0.1   # FIX: era 0.3, demasiado para 280 muestras


class ResConvBlock(nn.Module):
    """Bloque residual sin SEBlock (demasiado complejo para 280 imgs)."""
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.c1   = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1  = nn.BatchNorm2d(out_ch)
        self.c2   = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2  = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout2d(dropout)
        self.skip = (nn.Conv2d(in_ch, out_ch, 1, bias=False)
                     if in_ch != out_ch else nn.Identity())

    def forward(self, x):
        out = F.relu(self.bn1(self.c1(x)), inplace=True)
        out = self.drop(self.bn2(self.c2(out)))
        return F.relu(out + self.skip(x), inplace=True)


class CRNN(nn.Module):
    """
    CNN:   1×50×200
           → 32×25×100  (pool 2×2)
           → 64×12×50   (pool 2×2)
           → 128×6×50   (pool 2×1)
           → 128×6×50   (sin pool)
    Flat:  128 × 6 = 768 por timestep
    Proj:  768 → 256  + LayerNorm + ReLU  (LN más estable que BN con oversampling)
    BiLSTM: 256 → 128×2 = 256
    FC:    256 → 63  (bias[BLANK]=-2 para penalizar blank inicial)
    """

    def __init__(self):
        super().__init__()

        # CNN
        # Pool1 (2,2): H 50→25, W 200→100
        # Pool2 (2,2): H 25→12, W 100→50
        # Pool3 (2,1): H 12→6,  W 50→50
        # Bloque4:     H 6→6,   W 50→50  (sin pool = más info temporal)
        self.cnn = nn.Sequential(
            ResConvBlock(1, 32, dropout=0.05),
            nn.MaxPool2d(2, 2),                # →32×25×100

            ResConvBlock(32, 64, dropout=0.05),
            nn.MaxPool2d(2, 2),                # →64×12×50

            ResConvBlock(64, 128, dropout=0.1),
            nn.MaxPool2d((2, 1), (2, 1)),      # →128×6×50

            ResConvBlock(128, 128, dropout=0.1),
            # sin pool → mantiene W=50 timesteps y H=6
        )

        # flat_dim = 128 canales × 6 filas de altura = 768
        flat_dim = 128 * (IMG_H // 8)  # 128 × 6 = 768

        # FIX: LayerNorm en lugar de BatchNorm para la proyección
        # LayerNorm normaliza por muestra → no se corrompe con oversampling
        self.proj = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=LSTM_HIDDEN,
            num_layers=LSTM_LAYERS,
            batch_first=False,
            bidirectional=True,
            dropout=DROPOUT_L,
        )

        # FC: 256 → 63
        self.fc = nn.Linear(LSTM_HIDDEN * 2, NUM_CLASS)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, p in m.named_parameters():
                    if 'weight_hh' in name:
                        nn.init.orthogonal_(p)
                    elif 'weight_ih' in name:
                        nn.init.xavier_uniform_(p)
                    elif 'bias' in name:
                        nn.init.constant_(p, 0)
                        # FIX: forget gate bias = 1 para mejor memoria
                        n = p.size(0)
                        p.data[n//4:n//2].fill_(1.0)

        # FIX CRÍTICO: penalizar blank al inicio
        # Sin esto el modelo colapsa a predecir blank=62 en todos los timesteps
        # porque es la solución de mínima pérdida CTC al inicio del entrenamiento
        nn.init.constant_(self.fc.bias, 0)
        self.fc.bias.data[BLANK] = -2.0  # blank cuesta más → fuerza aprender chars

    def forward(self, x):
        feats = self.cnn(x)                    # B×128×6×50
        B, C, H, W = feats.shape
        feats = feats.permute(3, 0, 1, 2)      # 50×B×128×6
        feats = feats.reshape(W, B, C * H)     # 50×B×768
        feats = self.proj(feats)               # 50×B×256
        out, _ = self.lstm(feats)              # 50×B×256
        out = self.fc(out)                     # 50×B×63
        return F.log_softmax(out, dim=2)