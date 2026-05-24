from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import random

def restar_imagenes(img1, img2):
    """
    Realiza la resta de dos imágenes para obtener la diferencia.

    Parámetros:
        img1 (PIL.Image): Primera imagen
        img2 (PIL.Image): Segunda imagen

    Retorna:
        PIL.Image: Imagen resultante de la diferencia absoluta
    """
    # Convertir a arrays numpy
    arr1 = np.array(img1)
    arr2 = np.array(img2)

    # Asegurar que ambas imágenes tengan el mismo tamaño
    if arr1.shape != arr2.shape:
        raise ValueError("Las imágenes deben tener el mismo tamaño")

    # Calcular la diferencia absoluta para evitar valores negativos
    diff = np.abs(arr1.astype(np.int16) - arr2.astype(np.int16))

    # Recortar valores entre 0 y 255
    diff = np.clip(diff, 0, 255).astype(np.uint8)

    # Convertir de vuelta a imagen PIL
    return Image.fromarray(diff)


def leer_imagen_raw(ruta, ancho, alto, modo='L', dtype=np.uint8):
    """
    Lee una imagen RAW sin cabecera y la devuelve como PIL.Image.

    Parámetros:
        ruta (str): Ruta del archivo .raw
        ancho (int): Ancho de la imagen en píxeles
        alto (int): Alto de la imagen en píxeles
        modo (str): Modo de imagen PIL, por ejemplo 'L', 'RGB' o 'RGBA'
        dtype: Tipo de dato de los píxeles (por defecto np.uint8)

    Retorna:
        PIL.Image: Imagen cargada desde el archivo RAW
    """
    if modo == 'L':
        canales = 1
    elif modo == 'RGB':
        canales = 3
    elif modo == 'RGBA':
        canales = 4
    else:
        raise ValueError("mal definido los canales")

    expected_size = ancho * alto * canales
    data = np.fromfile(ruta, dtype=dtype)

    if data.size != expected_size:
        raise ValueError(
            f"Tamaño de archivo inesperado: se esperaban {expected_size} valores, "
            f"pero se encontraron {data.size}."
        )

    if canales == 1:
        arr = data.reshape((alto, ancho))
    else:
        arr = data.reshape((alto, ancho, canales))

    return Image.fromarray(arr, mode=modo)


def aplicar_filtro_potencia(img, lambda_val, c=1.0):
    """
    Aplica un filtro de potencia (transformación gamma) a una imagen.

    Parámetros:
        img (PIL.Image): Imagen de entrada.
        lambda_val (float): Exponente de potencia (gamma). Valores > 1 atenúan la imagen;
            valores < 1 la aclaran.
        c (float): Constante de escala. Por defecto 1.0.

    Retorna:
        PIL.Image: Imagen con el filtro de potencia aplicado.

    Lógica:
        1. Convierte la imagen a un array numpy para operar píxel a píxel.
        2. Normaliza los valores de píxel a [0,1] dividiendo por 255.
        3. Aplica la función de potencia c * x^lambda_val.
        4. Reconstruye la imagen con valores en el rango [0,255].
    """
    # Convertir la imagen PIL a un array numpy en punto flotante
    arr = np.array(img).astype(np.float32)

    # Normalizar a rango [0, 1] para aplicar la transformación de potencia
    arr_norm = arr / 255.0

    # Aplicar el filtro de potencia
    arr_potencia = c * np.power(arr_norm, lambda_val)

    # Clave: recortar los valores resultantes al rango válido [0,1]
    arr_potencia = np.clip(arr_potencia, 0.0, 1.0)

    # Volver a convertir a 0-255 como uint8 para PIL
    arr_resultado = (arr_potencia * 255).astype(np.uint8)

    return Image.fromarray(arr_resultado)


def histograma_grises(img):
    """
    Calcula el histograma de niveles de grises de una imagen.

    Parámetros:
        img (PIL.Image): Imagen de entrada. Puede ser en color o en escala de grises.

    Retorna:
        numpy.ndarray: Arreglo de 256 valores donde cada posición i indica
            la cantidad de píxeles con nivel de gris i.

    Lógica:
        1. Si la imagen está en color, se convierte a escala de grises.
        2. Se convierte la imagen a un array numpy de valores enteros.
        3. Se cuentan los píxeles para cada nivel de gris de 0 a 255.
    """
    # Convertir la imagen a escala de grises si es necesario
    if img.mode != 'L':
        img_gray = img.convert('L')
    else:
        img_gray = img

    # Convertir la imagen a array numpy
    arr = np.array(img_gray)

    # Calcular el histograma de 256 niveles de gris
    hist, _ = np.histogram(arr, bins=256, range=(0, 255))

    return hist


def plot_histograma_grises(hist):
    """
    Muestra un gráfico de barras del histograma de niveles de grises.

    Parámetros:
        hist (numpy.ndarray): Histograma de 256 valores devuelto por histograma_grises.

    Retorna:
        None: Solo muestra el gráfico.

    Lógica:
        1. Usa los 256 niveles de gris como eje x.
        2. Dibuja una barra para la cantidad de píxeles en cada nivel.
        3. Etiqueta los ejes y agrega un título.
    """
    # Asegurarse de que el histograma tenga exactamente 256 valores
    if hist.shape[0] != 256:
        raise ValueError("El histograma debe tener 256 valores")

    niveles = np.arange(256)

    plt.figure()
    plt.bar(niveles, hist, width=1, color='gray')
    plt.xlabel('Nivel de gris')
    plt.ylabel('Cantidad de píxeles')
    plt.title('Histograma de niveles de grises')
    plt.xlim(0, 255)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.show()


def binarizar_imagen(img, umbral):
    """
    Convierte una imagen a binaria usando un umbral.

    Parámetros:
        img (PIL.Image): Imagen de entrada en escala de grises o color.
        umbral (int): Valor de umbral entre 0 y 255.

    Retorna:
        PIL.Image: Imagen binaria donde los píxeles con nivel >= umbral
            se convierten en 255 y los demás en 0.

    Lógica:
        1. Si la imagen no está en escala de grises, se convierte a 'L'.
        2. Se convierte a un array numpy y se compara cada píxel con el umbral.
        3. Los valores que pasan el umbral se asignan a 255; los demás a 0.
        4. Se crea una imagen PIL de salida en modo 'L'.
    """
    # Convertir la imagen a escala de grises si es necesario
    if img.mode != 'L':
        img_gray = img.convert('L')
    else:
        img_gray = img

    # Convertir a array numpy
    arr = np.array(img_gray)

    # Aplicar el umbral: True si el píxel es mayor o igual al umbral
    arr_bin = np.where(arr >= umbral, 255, 0).astype(np.uint8)

    # Convertir a imagen PIL en modo 'L'
    return Image.fromarray(arr_bin, mode='L')


def ecualizar_imagen(img):
    """
    Ecualiza una imagen normalizando el contraste de forma lineal.

    Parámetros:
        img (PIL.Image): Imagen de entrada en escala de grises o color.

    Retorna:
        PIL.Image: Imagen ecualizada con contraste mejorado.

    Lógica:
        1. Convierte la imagen a escala de grises si es necesario.
        2. Encuentra el valor mínimo (smin) y máximo (smax) de píxeles.
        3. Normaliza cada píxel usando: (s - smin) / (smax - smin).
        4. Escala a [0, 255] multiplicando por 255.
        5. Esto mejora el contraste distribuyendo los valores en todo el rango.
    """
    # Convertir la imagen a escala de grises si es necesario
    if img.mode != 'L':
        img_gray = img.convert('L')
    else:
        img_gray = img

    # Convertir a array numpy en punto flotante
    arr = np.array(img_gray).astype(np.float32)

    # Obtener los valores mínimo y máximo
    smin = np.min(arr)
    smax = np.max(arr)

    # Evitar división por cero
    if smax == smin:
        return Image.fromarray(arr.astype(np.uint8), mode='L')

    # Aplicar la ecualización lineal
    arr_ecualizado = (arr - smin) / (smax - smin)

    # Escalar a [0, 255]
    arr_ecualizado = (arr_ecualizado * 255).astype(np.uint8)

    return Image.fromarray(arr_ecualizado, mode='L')


def ruido_gaussiano(media=0, desvio=25, cantidad=1):
    """
    Genera números aleatorios con distribución gaussiana.

    Parámetros:
        media (float): Media de la distribución. Por defecto 0.
        desvio (float): Desviación estándar. Por defecto 25.
        cantidad (int): Cantidad de números a generar. Por defecto 1.

    Retorna:
        float o numpy.ndarray: Un número aleatorio si cantidad=1, 
            o array de números si cantidad>1.

    Lógica:
        1. Utiliza np.random.normal() para generar valores gaussianos.
        2. Devuelve números individuales para usar en cálculos.
    """
    if cantidad == 1:
        return np.random.normal(media, desvio)
    else:
        return np.random.normal(media, desvio, cantidad)


def ruido_exponencial(lambda_param=1.0, cantidad=1):
    """
    Genera números aleatorios con distribución exponencial.

    Parámetros:
        lambda_param (float): Parámetro lambda de la distribución.
            A mayor lambda, más concentrados los valores. Por defecto 1.0.
        cantidad (int): Cantidad de números a generar. Por defecto 1.

    Retorna:
        float o numpy.ndarray: Un número aleatorio si cantidad=1,
            o array de números si cantidad>1.

    Lógica:
        1. Utiliza np.random.exponential() para generar valores exponenciales.
        2. Escala por 1/lambda_param para ajustar la dispersión.
        3. Devuelve números individuales para usar en cálculos.
    """
    if cantidad == 1:
        return np.random.exponential(1 / lambda_param)
    else:
        return np.random.exponential(1 / lambda_param, cantidad)


def generar_ruido_salpimienta(arr, probabilidad=0.05):
    """
    Genera un mapa de ruido Sal y Pimienta para un array de imagen.

    Parámetros:
        arr (numpy.ndarray): Array de la imagen en escala de grises.
        probabilidad (float): Probabilidad de cambiar cada píxel.
            Por defecto 0.05 (5%).

    Retorna:
        numpy.ndarray: Array de tipo int16 con la misma forma que arr.
            -1 indica píxel sin ruido,
            0 indica pimienta,
            255 indica sal.

    Lógica:
        1. Recorre cada píxel con dos bucles for.
        2. Si el número aleatorio es menor a probabilidad, cambia el píxel.
        3. Cambia a 255 o 0 con probabilidad 50/50.
    """
    alto, ancho = arr.shape
    ruido = np.empty((alto, ancho), dtype=np.int16)

    for y in range(alto):
        for x in range(ancho):
            if random.random() < probabilidad:
                ruido[y, x] = 255 if random.random() < 0.5 else 0
            else:
                ruido[y, x] = -1

    return ruido


def contaminar_salpimienta(img, probabilidad=0.05):
    """
    Contamina una imagen con ruido Sal y Pimienta usando bucles.

    Parámetros:
        img (PIL.Image): Imagen de entrada en escala de grises o color.
        probabilidad (float): Probabilidad de cambiar cada píxel.
            Por defecto 0.05 (5%).

    Retorna:
        PIL.Image: Imagen contaminada con ruido Sal y Pimienta.

    Lógica:
        1. Convierte la imagen a escala de grises si es necesario.
        2. Convierte la imagen a array y copia el resultado.
        3. Genera un mapa de ruido con generar_ruido_salpimienta().
        4. Recorre cada píxel y aplica 255 o 0 cuando corresponde.
    """
    # Convertir la imagen a escala de grises si es necesario
    if img.mode != 'L':
        img_gray = img.convert('L')
    else:
        img_gray = img

    arr = np.array(img_gray).astype(np.int16)
    ruido = generar_ruido_salpimienta(arr, probabilidad)
    arr_contaminada = np.copy(arr)

    alto, ancho = arr.shape
    for y in range(alto):
        for x in range(ancho):
            if ruido[y, x] != -1:
                arr_contaminada[y, x] = ruido[y, x]

    return Image.fromarray(arr_contaminada.astype(np.uint8), mode='L')

def contaminar_gaussiano(img, media=0, desvio=25):
    """
    Contamina una imagen agregando ruido gaussiano.

    Parámetros:
        img (PIL.Image): Imagen de entrada en escala de grises o color.
        media (float): Media de la distribución. Por defecto 0.
        desvio (float): Desviación estándar. Por defecto 25.

    Retorna:
        PIL.Image: Imagen contaminada con ruido gaussiano.

    Lógica:
        1. Convierte la imagen a escala de grises si es necesario.
        2. Obtiene las dimensiones (alto, ancho) de la imagen.
        3. REUTILIZA ruido_gaussiano() para generar ruido del mismo tamaño.
        4. Suma el ruido a cada píxel de la imagen.
        5. Recorta valores a [0, 255] para mantener rango válido.
    """
    # Convertir la imagen a escala de grises si es necesario
    if img.mode != 'L':
        img_gray = img.convert('L')
    else:
        img_gray = img

    # Convertir a array numpy en punto flotante para operaciones
    arr = np.array(img_gray).astype(np.float32)
    alto, ancho = arr.shape

    # REUTILIZAR: Generar ruido gaussiano del tamaño de la imagen
    ruido = ruido_gaussiano(media=media, desvio=desvio, cantidad=alto * ancho)
    ruido = ruido.reshape((alto, ancho))

    # Sumar el ruido a la imagen
    arr_contaminada = arr + ruido

    # Recortar valores a [0, 255] para asegurar rango válido
    arr_contaminada = np.clip(arr_contaminada, 0, 255).astype(np.uint8)

    return Image.fromarray(arr_contaminada, mode='L')


def contaminar_exponencial(img, lambda_param=1.0):
    """
    Contamina una imagen agregando ruido exponencial.

    Parámetros:
        img (PIL.Image): Imagen de entrada en escala de grises o color.
        lambda_param (float): Parámetro lambda. Por defecto 1.0.

    Retorna:
        PIL.Image: Imagen contaminada con ruido exponencial.

    Lógica:
        1. Convierte la imagen a escala de grises si es necesario.
        2. Obtiene las dimensiones (alto, ancho) de la imagen.
        3. REUTILIZA ruido_exponencial() para generar ruido del mismo tamaño.
        4. Suma el ruido a cada píxel de la imagen.
        5. Recorta valores a [0, 255] para mantener rango válido.
    """
    # Convertir la imagen a escala de grises si es necesario
    if img.mode != 'L':
        img_gray = img.convert('L')
    else:
        img_gray = img

    # Convertir a array numpy en punto flotante para operaciones
    arr = np.array(img_gray).astype(np.float32)
    alto, ancho = arr.shape

    # REUTILIZAR: Generar ruido exponencial del tamaño de la imagen
    ruido = ruido_exponencial(lambda_param=lambda_param, cantidad=alto * ancho)
    ruido = ruido.reshape((alto, ancho))

    # Sumar el ruido a la imagen
    arr_contaminada = arr + ruido

    # Recortar valores a [0, 255] para asegurar rango válido
    arr_contaminada = np.clip(arr_contaminada, 0, 255).astype(np.uint8)

    return Image.fromarray(arr_contaminada, mode='L')


def ventana_deslizante_media(img, tam=3):
    """
    Aplica un filtro de media usando ventana deslizante.

    Parámetros:
        img (PIL.Image): Imagen de entrada.
        tam (int): Tamaño de la ventana cuadrada. Por defecto 3.

    Retorna:
        PIL.Image: Imagen filtrada.

    Lógica:
        1. Para cada píxel de la imagen.
        2. Extrae la ventana cuadrada alrededor del píxel.
        3. Calcula el promedio de los píxeles en la ventana.
        4. Asigna ese promedio al píxel de salida.
    """
    if img.mode != 'L':
        img = img.convert('L')
    
    arr = np.array(img).astype(np.float32)
    alto, ancho = arr.shape
    resultado = np.copy(arr)
    
    borde = tam // 2
    
    for y in range(borde, alto - borde):
        for x in range(borde, ancho - borde):
            ventana = arr[y - borde:y + borde + 1, x - borde:x + borde + 1]
            resultado[y, x] = np.mean(ventana)
    
    resultado = np.clip(resultado, 0, 255).astype(np.uint8)
    return Image.fromarray(resultado, mode='L')


def ventana_deslizante_mediana(img, tam=3):
    """
    Aplica un filtro de mediana usando ventana deslizante.

    Parámetros:
        img (PIL.Image): Imagen de entrada.
        tam (int): Tamaño de la ventana cuadrada. Por defecto 3.

    Retorna:
        PIL.Image: Imagen filtrada.

    Lógica:
        1. Para cada píxel de la imagen.
        2. Extrae la ventana cuadrada alrededor del píxel.
        3. Ordena los píxeles y toma el valor central (mediana).
        4. Asigna esa mediana al píxel de salida.
    """
    if img.mode != 'L':
        img = img.convert('L')
    
    arr = np.array(img).astype(np.float32)
    alto, ancho = arr.shape
    resultado = np.copy(arr)
    
    borde = tam // 2
    
    for y in range(borde, alto - borde):
        for x in range(borde, ancho - borde):
            ventana = arr[y - borde:y + borde + 1, x - borde:x + borde + 1]
            resultado[y, x] = np.median(ventana)
    
    resultado = np.clip(resultado, 0, 255).astype(np.uint8)
    return Image.fromarray(resultado, mode='L')


def ventana_deslizante_mediana_ponderada(img, tam=3):
    """
    Aplica un filtro de mediana ponderada usando ventana deslizante.

    Parámetros:
        img (PIL.Image): Imagen de entrada.
        tam (int): Tamaño de la ventana cuadrada. Por defecto 3.

    Retorna:
        PIL.Image: Imagen filtrada.

    Lógica:
        1. Para cada píxel de la imagen.
        2. Extrae la ventana cuadrada alrededor del píxel.
        3. Los píxeles del centro tienen mayor peso (x2).
        4. Calcula la mediana ponderada.
    """
    if img.mode != 'L':
        img = img.convert('L')
    
    arr = np.array(img).astype(np.float32)
    alto, ancho = arr.shape
    resultado = np.copy(arr)
    
    borde = tam // 2
    
    for y in range(borde, alto - borde):
        for x in range(borde, ancho - borde):
            ventana = arr[y - borde:y + borde + 1, x - borde:x + borde + 1]
            valores = []
            
            for dy in range(tam):
                for dx in range(tam):
                    valor = ventana[dy, dx]
                    distancia = abs(dy - borde) + abs(dx - borde)
                    peso = 3 - distancia
                    
                    for _ in range(peso):
                        valores.append(valor)
            
            resultado[y, x] = np.median(valores)
    
    resultado = np.clip(resultado, 0, 255).astype(np.uint8)
    return Image.fromarray(resultado, mode='L')


def ventana_deslizante_gauss(img, tam=3, sigma=1.0):
    """
    Aplica un filtro gaussiano usando ventana deslizante.

    Parámetros:
        img (PIL.Image): Imagen de entrada.
        tam (int): Tamaño de la ventana cuadrada. Por defecto 3.
        sigma (float): Desviación estándar de la gaussiana. Por defecto 1.0.

    Retorna:
        PIL.Image: Imagen filtrada.

    Lógica:
        1. Genera una máscara gaussiana con media 0 y desviación sigma.
        2. Para cada píxel, multiplica la ventana por la máscara gaussiana.
        3. Suma el resultado ponderado.
    """
    if img.mode != 'L':
        img = img.convert('L')
    
    arr = np.array(img).astype(np.float32)
    alto, ancho = arr.shape
    resultado = np.copy(arr)
    
    borde = tam // 2
    
    mascara = np.zeros((tam, tam), dtype=np.float32)
    suma_mascara = 0.0
    
    for dy in range(tam):
        for dx in range(tam):
            y_rel = dy - borde
            x_rel = dx - borde
            valor = np.exp(-(y_rel**2 + x_rel**2) / (2 * sigma**2))
            mascara[dy, dx] = valor
            suma_mascara += valor
    
    mascara = mascara / suma_mascara
    
    for y in range(borde, alto - borde):
        for x in range(borde, ancho - borde):
            ventana = arr[y - borde:y + borde + 1, x - borde:x + borde + 1]
            resultado[y, x] = np.sum(ventana * mascara)
    
    resultado = np.clip(resultado, 0, 255).astype(np.uint8)
    return Image.fromarray(resultado, mode='L')


def ventana_deslizante_realce_bordes(img, tam=3):
    """
    Aplica un filtro de realce de bordes usando ventana deslizante.

    Parámetros:
        img (PIL.Image): Imagen de entrada.
        tam (int): Tamaño de la ventana cuadrada. Por defecto 3.

    Retorna:
        PIL.Image: Imagen con bordes realzados.

    Lógica:
        1. Para cada píxel, extrae la ventana.
        2. Calcula diferencias con píxeles vecinos.
        3. Amplifica los cambios (bordes).
        4. Suma el píxel original con las diferencias amplificadas.
    """
    if img.mode != 'L':
        img = img.convert('L')
    
    arr = np.array(img).astype(np.float32)
    alto, ancho = arr.shape
    resultado = np.copy(arr)
    
    borde = tam // 2
    
    for y in range(borde, alto - borde):
        for x in range(borde, ancho - borde):
            ventana = arr[y - borde:y + borde + 1, x - borde:x + borde + 1]
            centro = ventana[borde, borde]
            
            suma_diferencias = 0.0
            for dy in range(tam):
                for dx in range(tam):
                    if dy != borde or dx != borde:
                        diferencia = centro - ventana[dy, dx]
                        suma_diferencias += diferencia
            
            resultado[y, x] = centro + suma_diferencias
    
    resultado = np.clip(resultado, 0, 255).astype(np.uint8)
    return Image.fromarray(resultado, mode='L')
