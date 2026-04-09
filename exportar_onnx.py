import torch
import torch.onnx
from pathlib import Path
from entrenar_crnn import CRNN

# 1. Instanciar el modelo con el número de clases correcto
# En tu código se define N_CLASES = len(CHARSET) + 1
N_CLASES = 63  # 62 caracteres + 1 blank
model = CRNN(n_clases=N_CLASES)
model.load_state_dict(torch.load("modelos/ultimo_modelo.pth", map_location="cpu")["modelo"])
model.eval()

# 2. Crear un tensor de entrada de prueba
# Tu red espera imágenes en escala de grises de 60x200
dummy_input = torch.randn(1, 1, 60, 200)

# 3. Ruta de salida ONNX
onnx_path = Path(r"C:\Users\Funcionario\OneDrive - SENA\Escritorio\modelo entrenado captcha\modelos\modelo.onnx")

# 4. Exportar a ONNX
torch.onnx.export(
    model,
    dummy_input,
    str(onnx_path),
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {1: 'batch_size'}}
)

print("✅ Conversión completada:", onnx_path)
