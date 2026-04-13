from PIL import Image  # Librería para abrir y manipular imágenes
import numpy as np     # Librería para trabajar con arrays (matrices)


def obtener_canales_rgb(ruta_imagen):
    """
    Carga una imagen y devuelve los arrays R, G y B

    Parámetros:
        ruta_imagen (str): ruta del archivo de imagen

    Retorna:
        R, G, B (numpy.ndarray): matrices 2D con intensidades de cada canal
    """

    # -------------------------
    # 1. ABRIR IMAGEN
    # -------------------------
    # Abrimos la imagen desde la ruta
    # convert("RGB") asegura que tenga 3 canales (rojo, verde, azul)
    img = Image.open(ruta_imagen).convert("RGB")

    # -------------------------
    # 2. CONVERTIR A NUMPY
    # -------------------------
    # Transformamos la imagen en una matriz
    # Dimensiones típicas: (alto, ancho, 3)
    matriz = np.array(img)

    # -------------------------
    # 3. SEPARAR CANALES
    # -------------------------
    # matriz[:, :, 0] → todos los píxeles del canal rojo
    R = matriz[:, :, 0]

    # matriz[:, :, 1] → canal verde
    G = matriz[:, :, 1]

    # matriz[:, :, 2] → canal azul
    B = matriz[:, :, 2]

    # -------------------------
    # 4. RETORNAR RESULTADO
    # -------------------------
    # Devolvemos los 3 canales por separado
    return R, G, B


# -------------------------
# BLOQUE DE PRUEBA
# -------------------------
# Este código solo se ejecuta si corrés este archivo directamente
if __name__ == "__main__":

    # Llamamos a la función con una imagen de prueba
    R, G, B = obtener_canales_rgb("lena.jpg")

    # -------------------------
    # INFO GENERAL
    # -------------------------
    # Mostramos las dimensiones de cada canal
    print("Shape R:", R.shape)
    print("Shape G:", G.shape)
    print("Shape B:", B.shape)

    # -------------------------
    # DEBUG DE VALORES
    # -------------------------
    # Mostramos una pequeña parte del canal rojo (5x5)
    print("\nEjemplo valores R:")
    print(R[:5, :5])