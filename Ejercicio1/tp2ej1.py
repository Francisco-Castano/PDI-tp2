"""
Trabajo Práctico II - PDI - 2026 (2° semestre)
Problema 1 - Detección y clasificación de monedas y dados

A. Segmentar monedas y dados automáticamente.
B. Clasificar las monedas y realizar un conteo automático.
C. Determinar el valor de la cara superior de cada dado y contarlos.

Pipeline:
  1) CIELAB: inRange sobre a,b (fondo gris) y gradiente morfológico + Otsu   
  2) Cierre + imfillhole + apertura                                           
  3) Erosión + componentes conectadas + dilatación                            
  4) Fp = A/P^2 y canal b medio para los dados; umbrales de área para
     los tipos de moneda                                                      
  5) Dados: Otsu sobre L, componentes conectadas, área y Fp de cada punto

"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

#segmentación automática

# mostrar imágenes

def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=True, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)

# reconstruccion morfológica

def imreconstruct(marker, mask, kernel=None):
    if kernel is None:
        kernel = np.ones((3, 3), np.uint8)
    while True:
        expanded = cv2.dilate(marker, kernel)
        expanded_intersection = cv2.bitwise_and(src1=expanded, src2=mask)
        if (marker == expanded_intersection).all():
            break
        marker = expanded_intersection
    return expanded_intersection

# relleno

def imfillhole(img):
    mask = np.zeros_like(img)
    mask = cv2.copyMakeBorder(mask[1:-1, 1:-1], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=int(255))
    marker = cv2.bitwise_not(img, mask=mask)
    img_c = cv2.bitwise_not(img)
    img_r = imreconstruct(marker=marker, mask=img_c)
    img_fh = cv2.bitwise_not(img_r)
    return img_fh

def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

# parámetros

IMG_PATH = 'monedas.jpg'
AREA_MIN = 10000    # area minima (px) para aceptar un objeto

# 1) imagen original 

img_bgr = cv2.imread(IMG_PATH)
print(f"Imagen original: {img_bgr.shape[1]}x{img_bgr.shape[0]} px")
esc = 2576 / img_bgr.shape[1]    # Los kernels estan calibrados para 2576 px de ancho
img_bgr = cv2.resize(img_bgr, (2576, round(img_bgr.shape[0] * esc)))
print(f"Imagen redimensionada (factor {esc:.2f}) para que los kernels queden calibrados")
img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
H, W = img.shape[:2]
imshow(img, color_img=True, colorbar=False, title='1) Imagen original')
print(f"1) Imagen de trabajo: {W}x{H} px")

# 2) Pasaje a CIELAB y suavizado

blur = cv2.GaussianBlur(img, (5, 5), 0)
lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB)

plt.figure()
ax1 = plt.subplot(221); imshow(img, new_fig=False, color_img=True, colorbar=False, title='RGB')
plt.subplot(222, sharex=ax1, sharey=ax1), imshow(lab[:, :, 0], new_fig=False, colorbar=False, title='L')
plt.subplot(223, sharex=ax1, sharey=ax1), imshow(lab[:, :, 1], new_fig=False, colorbar=False, title='a')
plt.subplot(224, sharex=ax1, sharey=ax1), imshow(lab[:, :, 2], new_fig=False, colorbar=False, title='b')
plt.show(block=False)
print("2) Imagen suavizada (Gaussiana 5x5) y convertida a CIELAB")

# 3) Croma + gradiente 

L = lab[:, :, 0]
# El fondo es gris (a y b cerca de 128): objeto = todo lo que se sale de ese rango
fondo = cv2.inRange(lab, (0, 120, 120), (255, 136, 136))
mask_C = cv2.bitwise_not(fondo)

grad = cv2.morphologyEx(L, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
th_G, mask_G = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
mask_G = cv2.morphologyEx(mask_G, cv2.MORPH_CLOSE, ellipse(31))
mask_G = imfillhole(mask_G)

mask = cv2.bitwise_or(mask_C, mask_G)

plt.figure()
ax1 = plt.subplot(131); imshow(mask_C, new_fig=False, colorbar=False, title='Mascara croma')
plt.subplot(132, sharex=ax1, sharey=ax1), imshow(mask_G, new_fig=False, colorbar=False, title='Mascara gradiente')
plt.subplot(133, sharex=ax1, sharey=ax1), imshow(mask, new_fig=False, colorbar=False, title='3) croma OR gradiente')
plt.show(block=False)
print(f"3) Otsu gradiente = {th_G:.1f} | {(mask > 0).mean()*100:.1f}% marcado como objeto")

# --- 4) morfologia: cierre -> relleno -> apertura 

m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(9))
m = imfillhole(m)
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ellipse(41))

plt.figure()
ax1 = plt.subplot(121); imshow(mask, new_fig=False, colorbar=False, title='Antes')
plt.subplot(122, sharex=ax1, sharey=ax1), imshow(m, new_fig=False, colorbar=False, title='4) Cierre + relleno + apertura')
plt.show(block=False)
print("4) Morfologia aplicada (cierre 9x9, relleno de huecos, apertura 41x41)")

# --- 5) separacion de objetos: erosion -> componentes -> dilatacion -----------------

er = cv2.erode(m, ellipse(41))
num, lab_er, _, _ = cv2.connectedComponentsWithStats(er)

mask_obj = np.zeros((H, W), np.uint8)
objetos = []         
for i in range(1, num):
    nucleo = (lab_er == i).astype(np.uint8) * 255
    obj = cv2.dilate(nucleo, ellipse(41))
    obj = cv2.bitwise_and(obj, m)

# estadisticas del objeto (componentes conectadas)

    n_o, _, st, _ = cv2.connectedComponentsWithStats(obj)
    if n_o < 2:
        continue
    x, y = st[1, cv2.CC_STAT_LEFT], st[1, cv2.CC_STAT_TOP]
    bw, bh = st[1, cv2.CC_STAT_WIDTH], st[1, cv2.CC_STAT_HEIGHT]
    area = int(st[1, cv2.CC_STAT_AREA])

# descarto objetos chicos y los que tocan el borde de la imagen

    if area < AREA_MIN:
        continue
    if x == 0 or y == 0 or x + bw >= W or y + bh >= H:
        continue

# recorte del objeto (con margen) para procesar solo esa zona

    M = 100
    y0, y1 = max(y - M, 0), min(y + bh + M, H)
    x0, x1 = max(x - M, 0), min(x + bw + M, W)
    obj = obj[y0:y1, x0:x1]

# cierre + relleno de huecos para regularizar el contorno
    obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, ellipse(101))
    obj = imfillhole(obj)

# mismo tratamiento para todos los objetos: apertura -> cierre (recupera zonas oscuras)

    obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, ellipse(81))
    obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, ellipse(151))

    # saco la zona de los otros objetos para que no se unan

    otros = cv2.bitwise_and(er[y0:y1, x0:x1], cv2.bitwise_not(nucleo[y0:y1, x0:x1]))
    otros = cv2.dilate(otros, ellipse(68))
    obj = cv2.bitwise_and(obj, cv2.bitwise_not(otros))

    mask_obj[y0:y1, x0:x1] = mask_obj[y0:y1, x0:x1] | obj
    objetos.append((x + bw / 2, y + bh / 2, area, bw, bh))

plt.figure()
ax1 = plt.subplot(131); imshow(m, new_fig=False, colorbar=False, title='Antes de separar')
plt.subplot(132, sharex=ax1, sharey=ax1), imshow(er, new_fig=False, colorbar=False, title='5) Erosion 41x41')
plt.subplot(133, sharex=ax1, sharey=ax1), imshow(mask_obj, new_fig=False, colorbar=False, title='Objetos reconstruidos')
plt.show(block=False)
print(f"5) Objetos separados por erosion 41x41: {len(objetos)} (area >= {AREA_MIN})")

# 6) resultado final 

seg = img.copy()
seg[mask_obj == 0] = 0
cont, _ = cv2.findContours(mask_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
img_cont = img.copy()
cv2.drawContours(img_cont, cont, -1, (255, 0, 0), 4)

plt.figure()
ax1 = plt.subplot(131); imshow(mask_obj, new_fig=False, colorbar=False, title='6) Mascara final')
plt.subplot(132, sharex=ax1, sharey=ax1), imshow(seg, new_fig=False, color_img=True, colorbar=False, title='Objetos segmentados')
plt.subplot(133, sharex=ax1, sharey=ax1), imshow(img_cont, new_fig=False, color_img=True, colorbar=False, title='Contornos')
plt.show(block=False)

for k, (cx, cy, area, bw, bh) in enumerate(objetos, 1):
    print(f"   Objeto {k:2d}: centro = ({cx:6.1f}, {cy:6.1f}) | area = {area:6d} px | bbox = {bw}x{bh}")

# B. clasificacion de monedas y conteo automatico

# detección de dados por factor de forma y color (b)

FP_DADO = 0.0676       # Fp = A/P^2 (circulo = 0.0796) | equivale a rho = 0.85
B_DADO = 129
AREA_10C_1P = 34000     
AREA_1P_50C = 44000     

colores = {'Dado': (255, 255, 0),
           '10 centavos': (0, 0, 255),
           '1 peso': (0, 255, 0),
           '50 centavos': (255, 0, 0)}
conteo = {tipo: 0 for tipo in colores}
ids_dados = []        # etiquetas de los objetos clasificados como dado (se usan en el punto C)

num_f, labels_f, stats_f, centroids_f = cv2.connectedComponentsWithStats(mask_obj)
labeled_image = np.zeros_like(img)

# --- Caracteristicas de cada objeto ---------------------------------------
datos = {}
for i in range(1, num_f):
    obj = (labels_f == i).astype(np.uint8)
    area = stats_f[i, cv2.CC_STAT_AREA]
    cnt, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fp = cv2.contourArea(cnt[0]) / cv2.arcLength(cnt[0], True) ** 2
    b_med = lab[:, :, 2][obj == 1].mean()
    datos[i] = (area, fp, b_med)

ids_dados = [i for i, (a, f, b) in datos.items() if f < FP_DADO and b < B_DADO]
ids_monedas = [i for i in datos if i not in ids_dados]

# --- Tipo de moneda segun el area (umbrales fijos, como clasifico_celulas) ---
tipo_moneda = {}
for i in ids_monedas:
    area = datos[i][0]
    if area < AREA_10C_1P:
        tipo_moneda[i] = '10 centavos'
    elif area < AREA_1P_50C:
        tipo_moneda[i] = '1 peso'
    else:
        tipo_moneda[i] = '50 centavos'

# Figura de la etapa: area de cada moneda con sus umbrales
plt.figure()
areas_m = [datos[i][0] for i in ids_monedas]
plt.scatter(areas_m, np.zeros(len(areas_m)))
plt.axvline(AREA_10C_1P, color='r', linestyle='dashed')
plt.axvline(AREA_1P_50C, color='r', linestyle='dashed')
plt.xlabel('Area [px]'), plt.yticks([])
plt.title('B) Area de las monedas y umbrales de clasificacion')
plt.show(block=False)

# --- Clasificacion --------------------------------------------------------
print("B) Clasificacion por objeto")
for i in range(1, num_f):
    area, fp, b_med = datos[i]
    tipo = 'Dado' if i in ids_dados else tipo_moneda[i]

    conteo[tipo] += 1
    labeled_image[labels_f == i] = colores[tipo]
    print(f"   Objeto {i:2d}: area = {area:6d} | Fp = {fp:6.4f} | b = {b_med:5.1f} --> {tipo}")

    # Numero del objeto sobre la imagen
    cx, cy = centroids_f[i]
    cv2.putText(labeled_image, str(i), (int(cx) - 30, int(cy) + 20), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)

imshow(labeled_image, color_img=True, colorbar=False, title='B) Clasificacion (amarillo: dados | azul: 10 cvos | verde: 1 peso | rojo: 50 cvos)')

total_monedas = sum(v for k, v in conteo.items() if k != 'Dado')
print("B) Conteo automatico:")
for tipo, n in conteo.items():
    print(f"   {tipo}: {n}")
print(f"   Total de monedas: {total_monedas}")

# =============================================================================
# Punto C: valor de la cara superior de cada dado y conteo automatico
# =============================================================================
L_img = lab[:, :, 0]
AREA_PUNTO_MIN = 600   # cara superior: area >= 901 | laterales: area <= 361 | tiras: area ~650
FP_PUNTO = 0.0597      # Fp = A/P^2 | cara superior: Fp >= 0.0700 | laterales: Fp <= 0.0477 | tiras: Fp ~0.0080
valores = []
img_dados = img.copy()

for k, i in enumerate(ids_dados, 1):
    # Mascara del dado, erosionada para no tomar el borde oscuro contra el fondo
    dado = (labels_f == i).astype(np.uint8)
    dado_er = cv2.erode(dado, ellipse(15))

    # Recorte del dado con su bounding box (como en clasifico_Letras_AB)
    x, y = stats_f[i, cv2.CC_STAT_LEFT], stats_f[i, cv2.CC_STAT_TOP]
    w, h = stats_f[i, cv2.CC_STAT_WIDTH], stats_f[i, cv2.CC_STAT_HEIGHT]
    roi_rgb = img[y:y + h, x:x + w]
    roi_L = L_img[y:y + h, x:x + w]
    roi_m = dado_er[y:y + h, x:x + w]

# puntos = pixeles oscuros dentro del dado
    roi_Lm = roi_L.copy()
    roi_Lm[roi_m == 0] = 255       
    th_p, _ = cv2.threshold(roi_Lm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    puntos = np.uint8(roi_Lm < th_p) * 255

# candidatos: componentes conectadas de la mascara de puntos

    n_p, lab_p, st_p, cen_p = cv2.connectedComponentsWithStats(puntos)
    print(f"C) Dado {k} (objeto {i}): umbral Otsu = {th_p:.0f} | {n_p - 1} candidatos (incluye ruido)")

    roi_num = roi_rgb.copy()
    valor = 0
    for j in range(1, n_p):
        area_p = st_p[j, cv2.CC_STAT_AREA]
        if area_p < 30:       # descarto ruido minimo
            continue

        # Factor de forma
        comp = (lab_p == j).astype(np.uint8)
        cnt_p, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fp_p = cv2.contourArea(cnt_p[0]) / cv2.arcLength(cnt_p[0], True) ** 2

        es_punto = area_p > AREA_PUNTO_MIN and fp_p > FP_PUNTO
        if es_punto:
            valor += 1
        px, py = cen_p[j]
        cv2.circle(roi_num, (int(px), int(py)), 16, (0, 255, 0) if es_punto else (255, 0, 0), 3)
        print(f"   Candidato {j:2d}: area = {area_p:5d} | Fp = {fp_p:6.4f} --> {'punto' if es_punto else 'descartado'}")

    valores.append(valor)
    print(f"C) Dado {k}: valor de la cara superior = {valor}")
    cv2.putText(img_dados, str(valor), (x + w // 2 - 25, y + h // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 0, 0), 8)

    plt.figure()
    ax1 = plt.subplot(131); imshow(roi_rgb, new_fig=False, color_img=True, colorbar=False, title=f'Dado {k}')
    plt.subplot(132, sharex=ax1, sharey=ax1), imshow(puntos, new_fig=False, colorbar=False, title='Candidatos a puntos')
    plt.subplot(133, sharex=ax1, sharey=ax1), imshow(roi_num, new_fig=False, color_img=True, colorbar=False, title=f'Dado {k}: valor = {valor} (verde: punto | rojo: descartado)')
    plt.show(block=False)

imshow(img_dados, color_img=True, colorbar=False, title='C) Valor de la cara superior de cada dado')
print(f"C) Conteo automatico: {len(valores)} dados | valores = {valores} | suma = {sum(valores)}")

def cerrar_con_espacio(event):
    if event.key == ' ':
        plt.close('all')

for n in plt.get_fignums():
    plt.figure(n).canvas.mpl_connect('key_press_event', cerrar_con_espacio)

plt.show()