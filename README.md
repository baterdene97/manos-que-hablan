# Manos que hablan

Prototipo de app web para móvil que traduce Lengua de Signos Española (LSE) en tiempo real.

- **Diccionario LSE:** reconoce 300 signos (sobre todo de salud) con un modelo entrenado sobre
  [SWL-LSE](https://zenodo.org/records/13691887) (SignaMed, CC BY 4.0). Muestra los 3 signos más probables
  para tocar el correcto y añade solo los que reconoce con mucha seguridad.
- **Mis signos:** cada usuario enseña a la app sus propios signos grabándolos 3 o 4 veces.
- **Escuchar:** lo que dice la persona oyente aparece como texto grande (reconocimiento de voz del navegador).
- **Decir en voz alta:** lee la frase signada con la voz del móvil.

## Cómo probarla
Necesita https para usar cámara y micrófono (GitHub Pages, Netlify…). Abre `index.html` desde ese enlace en Chrome (Android) o Safari (iPhone).

## Precisión medida
En vídeos de referencia que el modelo no había visto: 64 % acierta a la primera y 88 % está entre las 5 primeras.
En el conjunto de prueba de SWL-LSE: 58 % a la primera. Con la cámara del móvil, la luz y el encuadre pueden bajarlo.

## Reentrenar (carpeta `train/`)
1. Descargar `MEDIAPIPE.zip`, `ANNOTATIONS.zip` y `videos_ref_annotations.csv` de Zenodo.
2. `extract.py MEDIAPIPE.zip feats.npz` (lee los .pkl con un deserializador restringido, sin ejecutar código).
3. `train.py`, luego `export.py 0.9` → `model/lse.json` y `model/lse.bin`.
Las rutas de los scripts apuntan a `/tmp/swl`; ajústalas a tu equipo.
