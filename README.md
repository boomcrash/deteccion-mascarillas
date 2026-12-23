# Detección de mascarillas en tiempo real

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7)

Aplicación de visión por computadora que usa la cámara web para detectar rostros y clasificar en tiempo real si la persona lleva **mascarilla** o no.

## Cómo funciona

1. **Detección de rostro:** MediaPipe Face Detection localiza cada cara en el video.
2. **Preprocesamiento:** el rostro se recorta, se pasa a escala de grises y se redimensiona a 72×72.
3. **Clasificación:** un modelo LBPH de OpenCV (`mascarilla_model.xml`), entrenado con las carpetas `Con_mascarilla/` y `Sin_mascarilla/`, decide la clase.
4. **Resultado:** se dibuja un recuadro y la etiqueta sobre cada rostro.

## Estructura

```
Deteccion De Mascarillas/
  entrenamiento.py     entrena el modelo LBPH con las imágenes
  main.py              detección en vivo con la cámara
  mascarilla_model.xml modelo entrenado
  Con_mascarilla/      imágenes de entrenamiento
  Sin_mascarilla/
```

## Ejecutar

```bash
pip install opencv-contrib-python mediapipe numpy
cd "Deteccion De Mascarillas"
python entrenamiento.py   # opcional: reentrenar
python main.py            # presiona ESC para salir
```
