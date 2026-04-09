@echo off
echo 🔹 Paso 1: Etiquetado de imágenes
python 1_etiquetador_gui.py

echo 🔹 Paso 2: Augmentación de datos
python 2_augmentar_datos.py

echo 🔹 Paso 3: Entrenamiento del modelo CRNN
python 3_entrenar_crnn.py

echo 🔹 Paso 4: Evaluación del modelo
python 4_evaluar_modelo.py

echo ✅ Pipeline completado con éxito
pause
