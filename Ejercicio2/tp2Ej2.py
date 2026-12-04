import cv2
import numpy as np
import matplotlib.pyplot as plt

#Definimos imshow para mostrar las imagenes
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

#Definimos una funcion que usa componentes conectadas para separar las cajas que tienen forma de caracter segun los requisitos de
# info_patentes: relación de aspecto alto/ancho entre 1.5 y 3.0 y una altura razonable.
def candidatos_caracter(img_bin, h_min, h_max):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img_bin, 8, cv2.CV_32S)
    cands = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if 1.5 <= h / w <= 3.0 and h_min <= h <= h_max and area >= 15:
            cands.append((x, y, w, h))
    return cands


# Dos caracteres de la misma patente tienen altura parecida, estan a la misma altura (centro en y) y cerca en x. Las comparamos de a pares, asi una patente
# inclinada igual queda unida: cada caracter solo tiene que estar alineado con su vecino.
def son_vecinos(a, b):
    xa, ya, wa, ha = a
    xb, yb, wb, hb = b
    h = max(ha, hb)
    misma_altura = abs(ha - hb) <= 0.25 * h
    alineados = abs((ya + ha / 2) - (yb + hb / 2)) <= 0.5 * h
    cercanos = abs((xa + wa / 2) - (xb + wb / 2)) <= 2.0 * h
    return misma_altura and alineados and cercanos

# Esta funcion junta en un mismo grupo los candidatos unidos por una cadena de vecinos.
def agrupar(cands):
    grupos = []
    for c in cands:
        unidos = [g for g in grupos if any(son_vecinos(c, otro) for otro in g)]
        nuevo = [c]
        for g in unidos:
            nuevo += g
            grupos.remove(g)
        grupos.append(nuevo)
    return sorted(grupos, key=len, reverse=True)

# Establecemos un umbral global, un mismo T para toda la imagen, para quedarnos con las letras que son blancas.
def binarias_global(gray, umbrales):
    for T in umbrales:
        _, img_bin = cv2.threshold(gray, T, 255, cv2.THRESH_BINARY)
        yield f'global T={T}', img_bin


#Como el umbral global puede fallar si una letra esta muy cerca del marco, agregamos uno local. Cada pixel se compara con su entorno.
def binarias_local(gray, bloque, constantes):
    for C in constantes:
        img_bin = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                        cv2.THRESH_BINARY, bloque, C)
        yield f'local bloque={bloque} C={C}', img_bin

# Como la iluminacion cambia entre imagenes, no hay un umbral fijo que sirva para todas. 
# Para cada binarizacion armamos el grupo mas grande de caracteres y se elige el que mas se acerque a 6.
def mejor_grupo(binarias, h_min, h_max):
    mejor_desc, mejor_bin, mejor_G = None, None, []
    for desc, img_bin in binarias:
        grupos = agrupar(candidatos_caracter(img_bin, h_min, h_max))
        if not grupos or len(grupos[0]) > 6:
            continue
        if len(grupos[0]) > len(mejor_G):
            mejor_desc, mejor_bin, mejor_G = desc, img_bin, grupos[0]
        if len(mejor_G) == 6:
            break
    return mejor_desc, mejor_bin, mejor_G
# Deteccion de la placa
def detectar_patente(gray):
    desc, img_bin, G = mejor_grupo(binarias_global(gray, range(80, 200, 10)), h_min=8, h_max=25)
    if not G:
        return None, None, None, []
    # La placa es la caja que contiene a los caracteres, con un margen alrededor.
    h = int(np.median([c[3] for c in G]))
    x0 = max(min(c[0] for c in G) - h, 0)
    y0 = max(min(c[1] for c in G) - h // 2, 0)
    x1 = min(max(c[0] + c[2] for c in G) + h, gray.shape[1])
    y1 = min(max(c[1] + c[3] for c in G) + h // 2, gray.shape[0])
    return (x0, y0, x1, y1), desc, img_bin, G


# Segmentacion de caracteres
def segmentar_caracteres(placa_gray):
    # Umbral global con barrido, ahora solo dentro de la placa (alcanza en la mayoría de las patentes).
    desc, img_bin, G = mejor_grupo(binarias_global(placa_gray, range(70, 200, 10)), h_min=8, h_max=25)
    # Si no aparecen los 6 caracteres, algún caracter quedo pegado al marco asi que usamos umbral local.
    if len(G) < 6:
        desc_l, bin_l, G_l = mejor_grupo(binarias_local(placa_gray, 13, range(-5, -35, -5)), h_min=8, h_max=25)
        if len(G_l) > len(G):
            desc, img_bin, G = desc_l, bin_l, G_l

    G = sorted(G, key=lambda c: c[0])   # de izquierda a derecha
    return desc, img_bin, G


resumen = []
for n in range(1, 13):
    nombre = f'img{n:02d}.png'
    img = cv2.imread(nombre)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # A
    caja, desc_a, bin_a, G_a = detectar_patente(gray)
    if caja is None:
        print(f'{nombre}: no se encontró la patente')
        continue
    x0, y0, x1, y1 = caja
    im_cands = img_rgb.copy()
    for (x, y, w, h) in candidatos_caracter(bin_a, 8, 25):
        cv2.rectangle(im_cands, (x, y), (x + w, y + h), (255, 0, 0), 1)
    for (x, y, w, h) in G_a:
        cv2.rectangle(im_cands, (x, y), (x + w, y + h), (0, 255, 0), 2)
    im_placa = img_rgb.copy()
    cv2.rectangle(im_placa, (x0, y0), (x1, y1), (0, 255, 0), 2)

    # B
    placa_gray = gray[y0:y1, x0:x1]
    desc_b, bin_b, G_b = segmentar_caracteres(placa_gray)
    im_chars = cv2.cvtColor(placa_gray, cv2.COLOR_GRAY2RGB)
    for (x, y, w, h) in G_b:
        cv2.rectangle(im_chars, (x, y), (x + w, y + h), (0, 255, 0), 1)

    print(f'{nombre}: A) {desc_a}, caracteres usados para ubicar la placa={len(G_a)}, '
          f'placa=({x0},{y0})-({x1},{y1}) | B) {desc_b}, caracteres segmentados={len(G_b)}')
    resumen.append((nombre, im_chars, len(G_b)))

    plt.figure(figsize=(14, 7))
    plt.suptitle(nombre)
    plt.subplot(231), plt.imshow(gray, cmap='gray'), plt.title('A1. Escala de grises'), plt.axis('off')
    plt.subplot(232), plt.imshow(bin_a, cmap='gray'), plt.title(f'A2. Umbral {desc_a}'), plt.axis('off')
    plt.subplot(233), plt.imshow(im_cands), plt.title('A3. Candidatos (rojo) y grupo (verde)'), plt.axis('off')
    plt.subplot(234), plt.imshow(im_placa), plt.title('A4. Placa detectada'), plt.axis('off')
    plt.subplot(235), plt.imshow(bin_b, cmap='gray'), plt.title(f'B1. Placa, umbral {desc_b}'), plt.axis('off')
    plt.subplot(236), plt.imshow(im_chars), plt.title(f'B2. Caracteres: {len(G_b)}'), plt.axis('off')
    plt.show(block=False)

#Resumen de las 12 patentes
plt.figure(figsize=(14, 8))
for k, (nombre, im_chars, cant) in enumerate(resumen, start=1):
    plt.subplot(4, 3, k), plt.imshow(im_chars), plt.title(f'{nombre}: {cant} caracteres'), plt.axis('off')
plt.suptitle('Resumen: caracteres segmentados por patente')
plt.show(block=True)
