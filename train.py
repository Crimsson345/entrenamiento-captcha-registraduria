# ============================================================
# train_captcha.py — v7  fixes reales para blank%=92%
# ============================================================
# CAMBIOS RESPECTO A v6:
#
#   FIX 1 — Eliminar oversample agresivo con MIN_EPOCH=300
#     v6 sobremuestra los 280 ejemplos a 300 → los mismos captchas
#     se repiten casi idénticos en cada época. El BatchNorm de la CNN
#     ve siempre las mismas estadísticas y el modelo sobreajusta al
#     fondo antes de aprender el texto.
#     v7: NO oversample. Entrenar con los ejemplos reales.
#     Si hay pocos datos, mejor aumentar la augmentación.
#
#   FIX 2 — LR más alto al inicio para escapar del blank
#     Con LR=5e-4 el gradiente del bias[BLANK]=-2 no alcanza para
#     que el modelo empiece a predecir caracteres en los primeros
#     20 epochs. LR_MAX=1e-3 para salir más rápido del colapso.
#
#   FIX 3 — Diagnóstico de gradientes en las primeras epochs
#     Si grad_norm < 1e-4 → los gradientes se murieron (vanishing)
#     Si grad_norm > 50   → los gradientes explotan
#     Se imprime grad_norm en las primeras 10 epochs para detectar.
#
#   FIX 4 — Augmentación más suave en las primeras 20 epochs
#     Augmentación muy agresiva al inicio confunde al modelo.
#     Las primeras 20 epochs entrenan sin augment para que el modelo
#     primero aprenda a reconocer caracteres, luego a ser robusto.
#
#   FIX 5 — Scheduler: CosineAnnealing en vez de WarmupCosine
#     El warmup de 5 epochs no ayuda cuando el modelo está en colapso
#     de blank. Mejor usar CosineAnnealingWarmRestarts que permite
#     "reinicios" del LR para escapar de mínimos locales.
#
#   FIX 6 — PATIENCE más corta: 30 epochs (no 60)
#     Con 60 de paciencia el modelo puede quedarse atascado en
#     blank% alto durante 60 epochs sin ningún progreso.
#     30 epochs es suficiente para detectar estancamiento real.
# ============================================================

import os
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from captcha_model import CRNN, CHARS, BLANK, NUM_CLASS, IMG_H, IMG_W

DATASET_DIR    = "captcha_dataset"
MODEL_OUT      = "crnn_final.pt"
CHECKPOINT_DIR = "checkpoints"
CONFIG_OUT     = "crnn_config.json"

EPOCHS        = 500
LR_MAX        = 1e-3    # FIX: más alto para escapar del colapso blank
LR_MIN        = 1e-6
WEIGHT_DECAY  = 1e-4
VALID_SPLIT   = 0.15    # FIX: 15% val → más datos de entrenamiento (280 imgs es poco)
PATIENCE      = 40      # FIX: era 60, ahora 40
BATCH_SIZE    = 16      # FIX: batch más grande → BN más estable

# FIX: NO oversample (era MIN_EPOCH=300)
# Con oversampling los mismos 280 ejemplos se repiten y el BN se corrompe

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════
# AUGMENTATION
# ══════════════════════════════════════════════════════════════════

def elastic_distortion(img, alpha=8, sigma=3):
    h, w = img.shape
    dx = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32),
                          (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32),
                          (0, 0), sigma) * alpha
    x, y   = np.meshgrid(np.arange(w), np.arange(h))
    map_x  = np.clip(x + dx, 0, w - 1).astype(np.float32)
    map_y  = np.clip(y + dy, 0, h - 1).astype(np.float32)
    return cv2.remap((img * 255).astype(np.uint8), map_x, map_y,
                     cv2.INTER_LINEAR).astype(np.float32) / 255.0


def augmentar(img, intensity=1.0):
    """
    intensity: 0.0 = sin augment, 1.0 = augment completo
    FIX: las primeras 20 epochs usan intensity=0 para estabilizar.
    """
    img = img.copy()
    h, w = img.shape

    if np.random.rand() < 0.6 * intensity:
        angle = np.random.uniform(-5, 5)
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img = cv2.warpAffine((img * 255).astype(np.uint8), M, (w, h),
                             borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255.0

    if np.random.rand() < 0.5 * intensity:
        dx, dy = np.random.randint(-4, 5), np.random.randint(-2, 3)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        img = cv2.warpAffine((img * 255).astype(np.uint8), M, (w, h),
                             borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255.0

    if np.random.rand() < 0.4 * intensity:
        img = elastic_distortion(img, alpha=np.random.uniform(2, 6),
                                 sigma=np.random.uniform(2, 3))

    if np.random.rand() < 0.3 * intensity:
        k  = np.ones((2, 2), np.uint8)
        u8 = (img * 255).astype(np.uint8)
        u8 = cv2.erode(u8, k) if np.random.rand() < 0.5 else cv2.dilate(u8, k)
        img = u8.astype(np.float32) / 255.0

    if np.random.rand() < 0.7 * intensity:
        img = np.clip(img * np.random.uniform(0.8, 1.2), 0, 1)

    if np.random.rand() < 0.6 * intensity:
        img = np.clip(img + np.random.normal(0, np.random.uniform(0.01, 0.04),
                                             img.shape).astype(np.float32), 0, 1)

    if np.random.rand() < 0.25 * intensity:
        img = cv2.GaussianBlur((img * 255).astype(np.uint8), (3, 3), 0
                               ).astype(np.float32) / 255.0

    return img.astype(np.float32)


# ══════════════════════════════════════════════════════════════════
# NORMALIZACIÓN POR IMAGEN
# ══════════════════════════════════════════════════════════════════

def normalizar_por_imagen(img):
    """
    Normaliza cada imagen por su propia media y std.
    Clip a [-3, 3] para estabilidad numérica.
    """
    m = img.mean()
    s = img.std() + 1e-6
    return np.clip((img - m) / s, -3.0, 3.0).astype(np.float32)


# ══════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════

class CaptchaDataset(Dataset):
    def __init__(self, samples, augment=False, aug_intensity=1.0):
        self.samples       = samples
        self.augment       = augment
        self.aug_intensity = aug_intensity

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.ones((IMG_H, IMG_W), dtype=np.float32) * 0.9
        else:
            img = cv2.resize(img, (IMG_W, IMG_H)).astype(np.float32) / 255.0

        if self.augment and self.aug_intensity > 0:
            img = augmentar(img, intensity=self.aug_intensity)

        img    = normalizar_por_imagen(img)
        tensor = torch.tensor(img).unsqueeze(0)
        target = torch.tensor([CHARS.index(c) for c in label if c in CHARS],
                               dtype=torch.long)
        return tensor, target, len(target)


def collate_fn(batch):
    imgs, targets, lengths = zip(*batch)
    return (torch.stack(imgs),
            torch.cat(targets),
            torch.tensor(lengths, dtype=torch.long))


def cargar_dataset(folder):
    samples    = []
    rechazados = 0
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith(".png"):
            continue
        label = fname.split("_")[0].split(".")[0]
        if not all(c in CHARS for c in label):
            rechazados += 1
            continue
        if 4 <= len(label) <= 8:
            samples.append((os.path.join(folder, fname), label))
        else:
            rechazados += 1
    if rechazados:
        print(f"  ⚠️  {rechazados} archivos rechazados (chars fuera de CHARS o largo)")
    return samples


# ══════════════════════════════════════════════════════════════════
# MÉTRICAS
# ══════════════════════════════════════════════════════════════════

def ctc_greedy_decode(log_probs_seq):
    indices     = log_probs_seq.argmax(dim=1).tolist()
    chars, prev = [], None
    for idx in indices:
        if idx != prev:
            if idx != BLANK:
                chars.append(CHARS[idx])
            prev = idx
    return "".join(chars)


def levenshtein(s1, s2):
    if len(s1) < len(s2):
        return levenshtein(s2, s1)
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for c1 in s1:
        curr = [prev[0] + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1,
                            prev[j] + (0 if c1 == c2 else 1)))
        prev = curr
    return prev[-1]


def calcular_metricas(model, loader, device):
    model.eval()
    correct = total = cer_num = cer_den = 0
    blank_total = n_b = 0
    preds_sample = []

    with torch.no_grad():
        for imgs, targets_cat, tgt_lengths in loader:
            imgs      = imgs.to(device)
            log_probs = model(imgs)
            T, B, _   = log_probs.shape
            blank_total += (log_probs.argmax(dim=2) == BLANK).float().mean().item()
            n_b += 1
            offset = 0
            for b in range(B):
                ln        = tgt_lengths[b].item()
                label_str = "".join(CHARS[i]
                                    for i in targets_cat[offset:offset + ln].tolist())
                pred_str  = ctc_greedy_decode(log_probs[:, b, :])
                correct  += (pred_str == label_str)
                total    += 1
                cer_num  += levenshtein(pred_str, label_str)
                cer_den  += max(len(label_str), 1)
                offset   += ln
                if len(preds_sample) < 3:
                    preds_sample.append((label_str, pred_str))

    model.train()
    return (correct / total if total else 0.0,
            cer_num / cer_den if cer_den else 1.0,
            blank_total / max(n_b, 1),
            preds_sample)


# ══════════════════════════════════════════════════════════════════
# ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════════

def train():
    print("=" * 62)
    print(f"  ENTRENAMIENTO CRNN v7 — fixes blank%=92%")
    print(f"  device: {DEVICE} | CHARS: {len(CHARS)} | IMG: {IMG_H}×{IMG_W}")
    print("=" * 62)

    all_samples = cargar_dataset(DATASET_DIR)
    if not all_samples:
        raise RuntimeError(f"No hay imágenes en '{DATASET_DIR}'.")

    n = len(all_samples)
    print(f"  📁 Muestras totales: {n}")

    if n < 100:
        print(f"  ⚠️  ADVERTENCIA: {n} muestras es muy poco. Ideal: 500+")
        print(f"  ⚠️  Con tan pocas muestras el accuracy máximo esperable es bajo.")

    np.random.shuffle(all_samples)
    split      = max(1, int(n * (1 - VALID_SPLIT)))
    train_data = all_samples[:split]
    valid_data = all_samples[split:] if split < n else all_samples[:max(1, n // 5)]

    print(f"  Train: {len(train_data)} | Valid: {len(valid_data)}")
    print(f"  Batch: {BATCH_SIZE} | LR_MAX: {LR_MAX} | Sin oversample")

    with open(CONFIG_OUT, "w") as f:
        json.dump({"CHARS": CHARS, "BLANK": BLANK, "NUM_CLASS": NUM_CLASS,
                   "IMG_H": IMG_H, "IMG_W": IMG_W,
                   "norm_mode": "per_image"}, f, indent=2)

    # FIX: NO oversample. El dataset se usa tal cual.
    # Para compensar la falta de datos: más epochs + augmentación gradual.
    valid_loader = DataLoader(
        CaptchaDataset(valid_data, augment=False),
        batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

    model    = CRNN().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parámetros: {n_params:,}")
    print(f"  bias[BLANK] inicial: {model.fc.bias.data[BLANK]:.2f}  (penalización anti-blank)")
    print()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_MAX,
                                  weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))

    # FIX: CosineAnnealingWarmRestarts → permite escapar de mínimos locales
    # T_0=50: cada 50 epochs reinicia el LR → nuevo intento de convergencia
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=LR_MIN)

    ctc_loss = nn.CTCLoss(blank=BLANK, reduction='mean', zero_infinity=True)

    best_acc       = 0.0
    no_improve     = 0
    warmup_epochs  = 20  # FIX: primeras 20 epochs SIN augment para estabilizar

    print(f"  {'Ep':>5}  {'Loss':>8}  {'val_acc':>8}  {'CER':>6}  "
          f"{'blank%':>7}  {'LR':>10}  {'grad':>8}")
    print(f"  {'─'*65}")

    for epoch in range(1, EPOCHS + 1):
        model.train()

        # FIX: augmentación gradual
        # Primeras 20 epochs: sin augment → modelo aprende formas básicas
        # Epochs 21-60: augment suave (intensity=0.5)
        # Epoch 61+: augment completo
        if epoch <= warmup_epochs:
            aug_intensity = 0.0
        elif epoch <= 60:
            aug_intensity = 0.5
        else:
            aug_intensity = 1.0

        train_loader = DataLoader(
            CaptchaDataset(train_data, augment=(aug_intensity > 0),
                           aug_intensity=aug_intensity),
            batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)

        epoch_loss = batches   = 0
        grad_norm  = 0.0

        for imgs, targets_cat, tgt_lengths in train_loader:
            imgs        = imgs.to(DEVICE)
            targets_cat = targets_cat.to(DEVICE)
            log_probs   = model(imgs)
            T, B, _     = log_probs.shape
            inp_lengths = torch.full((B,), T, dtype=torch.long, device=DEVICE)

            loss = ctc_loss(log_probs, targets_cat, inp_lengths, tgt_lengths)
            optimizer.zero_grad()
            loss.backward()

            # FIX: clip grad más agresivo para estabilizar primeras epochs
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                 2.0 if epoch <= 20 else 1.0)
            grad_norm += gn.item()
            optimizer.step()
            epoch_loss += loss.item()
            batches    += 1

        scheduler.step()
        avg_loss  = epoch_loss / max(batches, 1)
        avg_grad  = grad_norm  / max(batches, 1)
        lr_now    = optimizer.param_groups[0]['lr']
        acc, cer, blank_r, samples = calcular_metricas(model, valid_loader, DEVICE)

        # Diagnóstico especial en primeras 30 epochs
        show = (epoch <= 30 or epoch % 10 == 0 or epoch == EPOCHS)
        if show:
            flag = ""
            if blank_r > 0.85:
                flag = "  ← blank alto"
                if avg_grad < 1e-3:
                    flag += " (grad muerto!)"
            elif acc > best_acc and acc > 0:
                flag = "  ⭐"

            print(f"  {epoch:>5}  {avg_loss:>8.4f}  {acc:>8.3f}  {cer:>6.3f}  "
                  f"{blank_r:>6.1%}  {lr_now:>10.2e}  {avg_grad:>8.4f}{flag}")

            # Mostrar ejemplos de predicciones si blank% < 80%
            if blank_r < 0.80 and samples:
                for gt, pred in samples:
                    print(f"      gt={gt!r:12}  pred={pred!r:12}")

        if epoch % 50 == 0:
            torch.save(model.state_dict(),
                       os.path.join(CHECKPOINT_DIR,
                                    f"crnn_ep{epoch:03d}_acc{acc:.3f}.pt"))

        if acc > best_acc:
            best_acc   = acc
            no_improve = 0
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"  → Nuevo mejor: {best_acc:.3f} guardado en {MODEL_OUT}")
        else:
            no_improve += 1
            if no_improve >= PATIENCE and epoch > 60:
                print(f"\n  🛑 Early stopping epoch {epoch} (sin mejora en {PATIENCE} epochs)")
                break

    print(f"\n{'=' * 62}")
    print(f"  Mejor accuracy: {best_acc:.3f} ({best_acc * 100:.1f}%)")
    print(f"  Modelo guardado: {MODEL_OUT}")
    print()
    if best_acc >= 0.5:
        print(f"  🎉 Listo para integrar en script_registraduria.py")
    elif best_acc >= 0.2:
        print(f"  ℹ️  Funcional. Añade más captchas al dataset (mínimo 500).")
        print(f"  ℹ️  Cada 100 captchas nuevos debería subir ~5-10% accuracy.")
    else:
        print(f"  ⚠️  Accuracy muy bajo. Posibles causas:")
        print(f"      1. Dataset muy pequeño (tienes {n} imgs, necesitas 500+)")
        print(f"      2. Labels incorrectos en los nombres de archivo")
        print(f"      3. Los captchas tienen chars no incluidos en CHARS")
    print(f"{'=' * 62}\n")


if __name__ == "__main__":
    train()