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