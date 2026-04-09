"""
Exportación a ONNX — modelo CRNN captchas
Compatible con PyTorch >= 1.10
"""

import torch
import os
import sys

# ── Importar arquitectura ────────────────────────────────────────
# Ajusta la ruta si 3_entrenar_crnn.py está en otra carpeta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from entrenar_crnn import CRNN, N_CLASES, IMG_H, IMG_W   # nombre sin número

MODELO_PTH  = "modelos/mejor_modelo.pth"
MODELO_ONNX = "modelos/mejor_modelo.onnx"

# ── 1. Cargar modelo ─────────────────────────────────────────────
print(f"  📦 Cargando {MODELO_PTH}...")
checkpoint = torch.load(MODELO_PTH, map_location="cpu")
model = CRNN(n_clases=N_CLASES)
model.load_state_dict(checkpoint["modelo"])
model.eval()

mejor_acc = checkpoint.get("mejor_acc", "?")
epoca     = checkpoint.get("epoca", "?")
print(f"  ✅ Modelo cargado — época={epoca}  acc_val={mejor_acc}")

# ── 2. Entrada dummy ─────────────────────────────────────────────
dummy_input = torch.randn(1, 1, IMG_H, IMG_W)

# ── 3. Verificar que el modelo corre antes de exportar ───────────
with torch.no_grad():
    test_out = model(dummy_input)
print(f"  🔍 Output shape: {test_out.shape}  (T, N, C) esperado")

# ── 4. Exportar a ONNX (API estable, sin dynamo) ─────────────────
print(f"  📤 Exportando a {MODELO_ONNX}...")
os.makedirs("modelos", exist_ok=True)

torch.onnx.export(
    model,
    dummy_input,
    MODELO_ONNX,
    input_names=["image"],
    output_names=["logits"],
    dynamic_axes={
        "image":  {0: "batch_size"},
        "logits": {1: "batch_size"},   # dim 1 porque CRNN devuelve (T, N, C)
    },
    opset_version=12,        # 12 es el más compatible (funciona en todas las versiones)
    do_constant_folding=True,
    verbose=False,
    # SIN dynamo=True — esa opción es inestable y no está disponible en PyTorch < 2.1
)

# ── 5. Verificar el ONNX generado ────────────────────────────────
try:
    import onnx
    onnx_model = onnx.load(MODELO_ONNX)
    onnx.checker.check_model(onnx_model)
    size_mb = os.path.getsize(MODELO_ONNX) / 1024 / 1024
    print(f"  ✅ ONNX verificado correctamente ({size_mb:.1f} MB)")
except ImportError:
    print("  ⚠️  onnx no instalado — no se verificó el archivo")
    print("      Para verificar: pip install onnx")

# ── 6. Test de inferencia con onnxruntime ─────────────────────────
try:
    import onnxruntime as ort
    import numpy as np

    sess = ort.InferenceSession(MODELO_ONNX,
                                providers=["CPUExecutionProvider"])
    inp  = dummy_input.numpy()
    out  = sess.run(["logits"], {"image": inp})
    print(f"  ✅ ONNXRuntime OK — output shape: {out[0].shape}")
except ImportError:
    print("  ⚠️  onnxruntime no instalado — no se probó inferencia")
    print("      Para probarlo: pip install onnxruntime")

print(f"\n  🎉 Exportación completada: {MODELO_ONNX}")
print(f"  ► Siguiente paso: python 4_evaluar_modelo.py --modo integrar")