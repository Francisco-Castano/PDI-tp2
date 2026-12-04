# TP2 – Procesamiento de Imágenes
 
Trabajo práctico con dos ejercicios de procesamiento de imágenes en Python usando OpenCV, NumPy y Matplotlib:
 
- **Ejercicio 1** – Segmentación de monedas y dados, clasificación de monedas por tamaño, conteo automático y lectura del valor de la cara superior de cada dado.
- **Ejercicio 2** – Detección de patentes de vehículos y segmentación de sus caracteres.
 
## Estructura del repositorio
 
```
.
├── README.md
├── requirements.txt
├── TUIA_PDI_TP2_2026_C2.pdf
├── Informe
├── Ejercicio1/
│   ├── tp2ej1.py
│   └── monedas.jpg        
└── Ejercicio2/
    ├── tp2ej2.py
    ├── img01.png          
    ├── ...
    └── img12.png
```

### Versiones de las librerías
 
Librerías que usan directamente los scripts:
 
| Librería        | Versión    |
|-----------------|------------|
| opencv-python   | 5.1.0.95   |
| numpy           | 2.5.5      |
| matplotlib      | 3.11.2     |
 
Dependencias que se instalan junto con Matplotlib:
 
| Librería          | Versión |
|-------------------|---------|
| contourpy         | 1.4.0   |
| cycler            | 0.12.1  |
| fonttools         | 4.69.1  |
| kiwisolver        | 1.5.1   |
| packaging         | 26.4    |
| pillow            | 13.0.0  |
| pyparsing         | 3.3.3   |
| python-dateutil   | 4.0.0   |
| tzdata            | 2026.6  |
 
Todas las versiones están fijadas en `requirements.txt`.

## Instalación
 
1. Clonar el repositorio y entrar a la carpeta raíz:
 
```bash
git clone <URL-del-repositorio>
cd <nombre-del-repositorio>
```
 
2. Crear y activar un entorno virtual (recomendado):
 
```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate
 
# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1
```
 
3. Instalar las dependencias:
 
```bash
pip install -r requirements.txt
```

## Ejecución

### Ejercicio 1

```bash
cd Ejercicio1
python tp2ej1.py
```

### Ejercicio 2

```bash
cd Ejercicio2
python tp2ej2.py
```
