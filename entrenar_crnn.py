"""
╔══════════════════════════════════════════════════════════════════╗
║   ENTRENAMIENTO CRNN+CTC — Captchas Registraduría v1.0          ║
║  Uso: python 3_entrenar_crnn.py                                 ║
║  Entrada: dataset/labels_train.csv  dataset/labels_val.csv      ║
║  Salida:  modelos/mejor_modelo.pth  modelos/ultimo_modelo.pth   ║
╚══════════════════════════════════════════════════════════════════╝

Arquitectura:
  • Backbone: CNN convolucional (VGG-like, 4 bloques)
  • Secuencia: 2 capas BiLSTM bidireccional (256 hidden)
  • Decodificación: CTC Loss (Connectionist Temporal Classification)
  • Input: imagen gris 200×60 normalizada a [-1, 1]
  • Output: secuencia de 5 caracteres alfanuméricos

Charset: 62 caracteres (A-Z a-z 0-9)
Parámetros aprox.: ~2.5M

Requisitos:
  pip install torch torchvision
  (CPU es suficiente para 2000 imágenes, GPU acelera 5-10×)
"""

import os
import csv
import time
import json
import random
import numpy as np
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image

# ──────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ──────────────────────────────────────────────────────────────────
DIR_DATASET    = "dataset"
DIR_MODELOS    = "modelos"
LABELS_TRAIN   = os.path.join(DIR_DATASET, "labels_train.csv")
LABELS_VAL     = os.path.join(DIR_DATASET, "labels_val.csv")

IMG_W          = 200        # ancho imagen input (debe coincidir con augmentación)
IMG_H          = 60         # alto imagen input
EPOCHS         = 20
BATCH_SIZE     = 8
LR_INICIAL     = 3e-4
LR_MIN         = 1e-6
PATIENCE       = 12         # early stopping
HIDDEN_LSTM    = 256
N_LSTM_CAPAS   = 2
DROPOUT        = 0.3
NUM_WORKERS    = 0          # 0 = sin multiprocessing (seguro en Windows)
SEED           = 42

CHARSET        = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK_IDX      = 0           # índice del token blank para CTC
# Mapeamos char → idx+1  (el 0 es blank)
CHAR2IDX       = {c: i+1 for i, c in enumerate(CHARSET)}
IDX2CHAR       = {i+1: c for i, c in enumerate(CHARSET)}
N_CLASES       = len(CHARSET) + 1   # +1 por blank

torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  🖥  Dispositivo: {DEVICE}")

# ──────────────────────────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────────────────────────

class CaptchaDataset(Dataset):
    def __init__(self, csv_path, transform=None, augment=False):
        self.entradas  = []
        self.transform = transform
        self.augment   = augment

        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ruta  = row.get("ruta", "").strip()
                texto = row.get("texto", "").strip().upper()
                # Solo captchas de 5 chars alfanuméricos
                if (ruta and os.path.exists(ruta)
                        and len(texto) == 5
                        and all(c in CHAR2IDX for c in texto)):
                    self.entradas.append((ruta, texto))

        if not self.entradas:
            raise ValueError(f"No se encontraron entradas válidas en {csv_path}")
        print(f"    📋 {len(self.entradas)} muestras en {csv_path}")

    def __len__(self):
        return len(self.entradas)

    def __getitem__(self, idx):
        ruta, texto = self.entradas[idx]
        img = Image.open(ruta).convert("L")   # escala de grises
        img = img.resize((IMG_W, IMG_H), Image.LANCZOS)

        if self.transform:
            img = self.transform(img)

        # Codificar texto como secuencia de índices
        label = torch.tensor([CHAR2IDX[c] for c in texto], dtype=torch.long)
        return img, label, len(texto)


def get_transforms(train=True):
    ops = [T.ToTensor(), T.Normalize(mean=[0.5], std=[0.5])]
    if train:
        ops = [
            T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.3)], p=0.5),
            T.RandomApply([T.GaussianBlur(3)], p=0.3),
        ] + ops
    return T.Compose(ops)


def collate_fn(batch):
    imgs, labels, lengths = zip(*batch)
    imgs    = torch.stack(imgs, 0)
    # Concatenar todas las etiquetas para CTC
    targets = torch.cat(labels)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return imgs, targets, lengths


# ──────────────────────────────────────────────────────────────────
# MODELO CRNN
# ──────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CRNN(nn.Module):
    """
    CNN → BiLSTM → FC → CTC

    Input:  (N, 1, H=60, W=200)
    CNN:    4 bloques conv, reduce a (N, 512, 3, 50) aprox.
    Reshape: (N, 50, 512*3) = (N, T=50, C=1536)
    LSTM:   (N, T=50, hidden*2)
    FC:     (N, T=50, n_clases)
    """
    def __init__(self, n_clases, hidden=HIDDEN_LSTM, n_lstm=N_LSTM_CAPAS, dropout=DROPOUT):
        super().__init__()

        # Backbone CNN
        self.cnn = nn.Sequential(
            ConvBlock(1,  64,  pool=True),    # 60×200 → 30×100
            ConvBlock(64, 128, pool=True),    # 30×100 → 15×50
            ConvBlock(128, 256, pool=False),  # 15×50  → 15×50
            nn.MaxPool2d((2, 1)),             # 15×50  → 7×50
            ConvBlock(256, 512, pool=False),  # 7×50   → 7×50
            nn.MaxPool2d((2, 1)),             # 7×50   → 3×50
        )

        cnn_out_h = 3      # alto tras CNN (depende de IMG_H=60)
        cnn_out_c = 512
        rnn_input = cnn_out_h * cnn_out_c   # 1536

        # BiLSTM
        self.rnn = nn.LSTM(
            input_size=rnn_input,
            hidden_size=hidden,
            num_layers=n_lstm,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_lstm > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden * 2, n_clases)

    def forward(self, x):
        # x: (N, 1, H, W)
        f = self.cnn(x)                          # (N, C, h, w)
        N, C, h, w = f.shape
        # Preparar secuencia temporal: cada columna = un paso de tiempo
        f = f.permute(0, 3, 1, 2)               # (N, W, C, h)
        f = f.reshape(N, w, C * h)               # (N, W, C*h)
        out, _ = self.rnn(f)                     # (N, W, hidden*2)
        out = self.dropout(out)
        logits = self.fc(out)                    # (N, W, n_clases)
        # CTC espera (T, N, C)
        logits = logits.permute(1, 0, 2)         # (T, N, C)
        return logits


# ──────────────────────────────────────────────────────────────────
# DECODIFICACIÓN GREEDY (inferencia)
# ──────────────────────────────────────────────────────────────────

def decodificar_greedy(logits):
    """
    logits: (T, N, C) — torch tensor en CPU
    Devuelve lista de strings decodificadas.
    """
    pred_indices = logits.argmax(dim=2)   # (T, N)
    pred_indices = pred_indices.permute(1, 0)  # (N, T)
    results = []
    for seq in pred_indices:
        chars = []
        prev = -1
        for idx in seq.tolist():
            if idx != BLANK_IDX and idx != prev:
                c = IDX2CHAR.get(idx, "?")
                chars.append(c)
            prev = idx
        results.append("".join(chars))
    return results


# ──────────────────────────────────────────────────────────────────
# MÉTRICAS
# ──────────────────────────────────────────────────────────────────

def calcular_accuracy(predicciones, labels_raw, lengths):
    """
    Exactitud a nivel de captcha completo (5 chars exactos).
    """
    offset = 0
    correctos = 0
    for pred, length in zip(predicciones, lengths.tolist()):
        real = "".join(IDX2CHAR.get(idx.item(), "?")
                       for idx in labels_raw[offset:offset + length])
        offset += length
        # Comparar solo los primeros 5 chars (normalizar longitud)
        pred_5 = pred[:5].ljust(5, "?")
        if pred_5.upper() == real.upper():
            correctos += 1
    return correctos / max(len(predicciones), 1)


def calcular_char_accuracy(predicciones, labels_raw, lengths):
    """Exactitud a nivel de carácter individual."""
    offset = 0
    total_chars = 0
    chars_ok    = 0
    for pred, length in zip(predicciones, lengths.tolist()):
        real = "".join(IDX2CHAR.get(idx.item(), "?")
                       for idx in labels_raw[offset:offset + length])
        offset += length
        pred_5 = pred[:5].ljust(5, "?")
        for p, r in zip(pred_5.upper(), real.upper()):
            chars_ok += (p == r)
            total_chars += 1
    return chars_ok / max(total_chars, 1)


# ──────────────────────────────────────────────────────────────────
# ENTRENAMIENTO
# ──────────────────────────────────────────────────────────────────

def entrenar_epoch(modelo, loader, optimizador, ctc_loss):
    modelo.train()
    total_loss = 0.0
    for imgs, targets, lengths in loader:
        imgs    = imgs.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizador.zero_grad()
        logits = modelo(imgs)  # (T, N, C)

        T = logits.size(0)
        N = logits.size(1)
        input_lengths  = torch.full((N,), T, dtype=torch.long, device=DEVICE)
        target_lengths = lengths.to(DEVICE)

        log_probs = logits.log_softmax(dim=2)
        loss = ctc_loss(log_probs, targets.to(DEVICE),
                        input_lengths, target_lengths)

        if not torch.isfinite(loss):
            continue

        loss.backward()
        nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
        optimizador.step()
        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluar(modelo, loader):
    modelo.eval()
    total_loss     = 0.0
    all_preds      = []
    all_labels_raw = []
    all_lengths    = []
    ctc_loss = nn.CTCLoss(blank=BLANK_IDX, reduction="mean", zero_infinity=True)

    for imgs, targets, lengths in loader:
        imgs    = imgs.to(DEVICE)
        logits  = modelo(imgs)

        T = logits.size(0)
        N = logits.size(1)
        input_lengths = torch.full((N,), T, dtype=torch.long, device=DEVICE)
        log_probs = logits.log_softmax(dim=2)
        loss = ctc_loss(log_probs, targets.to(DEVICE),
                        input_lengths, lengths.to(DEVICE))
        if torch.isfinite(loss):
            total_loss += loss.item()

        preds = decodificar_greedy(logits.cpu())
        all_preds.extend(preds)
        all_labels_raw.append(targets)
        all_lengths.append(lengths)

    labels_cat  = torch.cat(all_labels_raw)
    lengths_cat = torch.cat(all_lengths)
    acc_seq  = calcular_accuracy(all_preds, labels_cat, lengths_cat)
    acc_char = calcular_char_accuracy(all_preds, labels_cat, lengths_cat)

    return total_loss / max(len(loader), 1), acc_seq, acc_char


# ──────────────────────────────────────────────────────────────────
# PROCESO PRINCIPAL
# ──────────────────────────────────────────────────────────────────

def entrenar():
    print("\n╔═══════════════════════════════════════════════════╗")
    print("║  ENTRENAMIENTO CRNN+CTC — Captchas v1.0           ║")
    print("╚═══════════════════════════════════════════════════╝\n")

    os.makedirs(DIR_MODELOS, exist_ok=True)

    # Datasets
    ds_train = CaptchaDataset(LABELS_TRAIN, transform=get_transforms(True))
    ds_val   = CaptchaDataset(LABELS_VAL,   transform=get_transforms(False))

    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, collate_fn=collate_fn,
                          drop_last=False)
    dl_val   = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, collate_fn=collate_fn)

    # Modelo
    modelo = CRNN(n_clases=N_CLASES).to(DEVICE)
    n_params = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"  🧠 Parámetros entrenables: {n_params:,}")
    print(f"  🔤 Charset: {len(CHARSET)} chars  |  N_clases (con blank): {N_CLASES}")
    print(f"  📊 Train: {len(ds_train)}  |  Val: {len(ds_val)}")
    print(f"  ⚙️  Epochs: {EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LR_INICIAL}\n")

    # Optimizador y scheduler
    optimizador = optim.AdamW(modelo.parameters(), lr=LR_INICIAL, weight_decay=1e-4)
    scheduler   = optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, mode="max", factor=0.5, patience=5,
        min_lr=LR_MIN, verbose=False)
    ctc_loss = nn.CTCLoss(blank=BLANK_IDX, reduction="mean", zero_infinity=True)

    # Cargar checkpoint si existe
    path_mejor  = os.path.join(DIR_MODELOS, "mejor_modelo.pth")
    path_ultimo = os.path.join(DIR_MODELOS, "ultimo_modelo.pth")
    mejor_acc   = 0.0
    epoca_inicio = 1
    historial   = []
    sin_mejora  = 0

    if os.path.exists(path_ultimo):
        ckpt = torch.load(path_ultimo, map_location=DEVICE)
        modelo.load_state_dict(ckpt["modelo"])
        optimizador.load_state_dict(ckpt["optimizador"])
        mejor_acc    = ckpt.get("mejor_acc", 0.0)
        epoca_inicio = ckpt.get("epoca", 0) + 1
        historial    = ckpt.get("historial", [])
        print(f"  ▶ Reanudando desde época {epoca_inicio} "
              f"(mejor acc={mejor_acc:.4f})\n")

    # ── Loop de entrenamiento ─────────────────────────────────────
    print(f"  {'Época':>5}  {'LR':>8}  {'Loss-Tr':>8}  "
          f"{'Loss-Val':>9}  {'Acc-Seq':>8}  {'Acc-Chr':>8}  {'Estado'}")
    print(f"  {'─'*72}")

    for epoca in range(epoca_inicio, EPOCHS + 1):
        t0 = time.time()
        lr_actual = optimizador.param_groups[0]["lr"]

        loss_tr = entrenar_epoch(modelo, dl_train, optimizador, ctc_loss)
        loss_val, acc_seq, acc_char = evaluar(modelo, dl_val)

        scheduler.step(acc_seq)
        dt = time.time() - t0

        # Guardar mejor modelo
        if acc_seq > mejor_acc:
            mejor_acc  = acc_seq
            sin_mejora = 0
            torch.save({
                "modelo": modelo.state_dict(),
                "optimizador": optimizador.state_dict(),
                "epoca": epoca,
                "mejor_acc": mejor_acc,
                "acc_char": acc_char,
                "historial": historial,
                "config": {
                    "IMG_W": IMG_W, "IMG_H": IMG_H,
                    "CHARSET": CHARSET, "N_CLASES": N_CLASES,
                    "HIDDEN_LSTM": HIDDEN_LSTM,
                },
            }, path_mejor)
            estado = f"✅ NUEVO MEJOR  ({dt:.0f}s)"
        else:
            sin_mejora += 1
            estado = f"   sin mejora {sin_mejora}/{PATIENCE}  ({dt:.0f}s)"

        # Guardar último siempre
        torch.save({
            "modelo": modelo.state_dict(),
            "optimizador": optimizador.state_dict(),
            "epoca": epoca,
            "mejor_acc": mejor_acc,
            "acc_char": acc_char,
            "historial": historial,
        }, path_ultimo)

        historial.append({
            "epoca": epoca, "lr": lr_actual,
            "loss_tr": round(loss_tr, 4),
            "loss_val": round(loss_val, 4),
            "acc_seq": round(acc_seq, 4),
            "acc_char": round(acc_char, 4),
        })

        print(f"  {epoca:>5}  {lr_actual:>8.2e}  {loss_tr:>8.4f}  "
              f"{loss_val:>9.4f}  {acc_seq:>8.4f}  {acc_char:>8.4f}  {estado}")

        # Guardar historial JSON
        with open(os.path.join(DIR_MODELOS, "historial.json"), "w") as f:
            json.dump(historial, f, indent=2)

        # Early stopping
        if sin_mejora >= PATIENCE:
            print(f"\n  ⏹  Early stopping en época {epoca} "
                  f"(sin mejora por {PATIENCE} épocas)")
            break

    print(f"\n  🏆 Mejor accuracy secuencia: {mejor_acc:.4f} "
          f"({mejor_acc*100:.2f}%)")
    print(f"  📁 Modelo guardado: {path_mejor}")
    print(f"  📋 Historial:       {DIR_MODELOS}/historial.json")


# ──────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for path in [LABELS_TRAIN, LABELS_VAL]:
        if not os.path.exists(path):
            print(f"❌ No se encontró {path}")
            print("   Ejecuta primero: python 2_augmentar_datos.py")
            exit(1)

    entrenar()
