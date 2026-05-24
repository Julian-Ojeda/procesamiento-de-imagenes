import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from filtros import (
    ventana_deslizante_media,
    ventana_deslizante_mediana,
    ventana_deslizante_mediana_ponderada,
    ventana_deslizante_gauss,
    ventana_deslizante_realce_bordes,
    binarizar_imagen,
    ecualizar_imagen,
    aplicar_filtro_potencia,
    contaminar_salpimienta,
    contaminar_gaussiano,
    contaminar_exponencial
)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Procesador de Imagenes")
        self.root.geometry("1200x700")

        # Variables
        self.img_original = None
        self.img_procesada = None

        # Panel izquierdo
        self.panel_izq = tk.Frame(root, bg="lightgray", width=250)
        self.panel_izq.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10)

        tk.Label(self.panel_izq, text="CONTROLES", font=("Arial", 12, "bold"), bg="lightgray").pack()

        self.btn_cargar = tk.Button(self.panel_izq, text="Cargar Imagen", command=self.cargar_imagen, width=20)
        self.btn_cargar.pack(pady=5)

        tk.Label(self.panel_izq, text="Seleccionar Filtro:", font=("Arial", 10), bg="lightgray").pack()

        self.filtro_var = tk.StringVar(value="media")
        filtros = ["media", "mediana", "mediana_pond", "gauss", "realce_bordes", "binarizar", "ecualizar", 
                   "potencia", "salpimienta", "gaussiano_ruido", "exponencial_ruido"]
        
        for filtro in filtros:
            tk.Radiobutton(self.panel_izq, text=filtro, variable=self.filtro_var, value=filtro, 
                          bg="lightgray").pack(anchor=tk.W, padx=20)

        tk.Label(self.panel_izq, text="Parametros:", font=("Arial", 10), bg="lightgray").pack(pady=(15, 5))

        tk.Label(self.panel_izq, text="Tamano (3,5,7...):", bg="lightgray").pack()
        self.entrada_tam = tk.Entry(self.panel_izq, width=20)
        self.entrada_tam.insert(0, "3")
        self.entrada_tam.pack()

        tk.Label(self.panel_izq, text="Sigma (Gauss):", bg="lightgray").pack()
        self.entrada_sigma = tk.Entry(self.panel_izq, width=20)
        self.entrada_sigma.insert(0, "1.0")
        self.entrada_sigma.pack()

        tk.Label(self.panel_izq, text="Umbral (0-255):", bg="lightgray").pack()
        self.entrada_umbral = tk.Entry(self.panel_izq, width=20)
        self.entrada_umbral.insert(0, "128")
        self.entrada_umbral.pack()

        self.btn_aplicar = tk.Button(self.panel_izq, text="Aplicar Filtro", command=self.aplicar_filtro, 
                                     width=20, bg="lightgreen")
        self.btn_aplicar.pack(pady=15)

        self.btn_guardar = tk.Button(self.panel_izq, text="Guardar Procesada", command=self.guardar_imagen, 
                                    width=20, bg="lightyellow")
        self.btn_guardar.pack(pady=5)

        # Panel central
        self.panel_centro = tk.Frame(root)
        self.panel_centro.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        tk.Label(self.panel_centro, text="Imagen Original", font=("Arial", 12, "bold")).pack()
        self.canvas_original = tk.Canvas(self.panel_centro, bg="white", width=400, height=500)
        self.canvas_original.pack()

        # Panel derecho
        self.panel_der = tk.Frame(root)
        self.panel_der.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        tk.Label(self.panel_der, text="Imagen Procesada", font=("Arial", 12, "bold")).pack()
        self.canvas_procesada = tk.Canvas(self.panel_der, bg="white", width=400, height=500)
        self.canvas_procesada.pack()

    def cargar_imagen(self):
        ruta = filedialog.askopenfilename(filetypes=[("Imagen", "*.jpg *.png *.bmp"), ("Todos", "*.*")])
        if ruta:
            self.img_original = Image.open(ruta).convert('L')
            self.img_procesada = self.img_original.copy()
            self.mostrar_imagenes()

    def mostrar_imagenes(self):
        self.canvas_original.delete("all")
        self.canvas_procesada.delete("all")

        if self.img_original:
            img1 = self.img_original.copy()
            img1.thumbnail((400, 500))
            self.tk_img1 = ImageTk.PhotoImage(img1)
            self.canvas_original.create_image(200, 250, image=self.tk_img1)

        if self.img_procesada:
            img2 = self.img_procesada.copy()
            img2.thumbnail((400, 500))
            self.tk_img2 = ImageTk.PhotoImage(img2)
            self.canvas_procesada.create_image(200, 250, image=self.tk_img2)

    def aplicar_filtro(self):
        if self.img_original is None:
            messagebox.showerror("Error", "Carga una imagen primero")
            return

        try:
            filtro = self.filtro_var.get()
            tam = int(self.entrada_tam.get())
            sigma = float(self.entrada_sigma.get())
            umbral = int(self.entrada_umbral.get())

            if filtro == "media":
                self.img_procesada = ventana_deslizante_media(self.img_original, tam)
            elif filtro == "mediana":
                self.img_procesada = ventana_deslizante_mediana(self.img_original, tam)
            elif filtro == "mediana_pond":
                self.img_procesada = ventana_deslizante_mediana_ponderada(self.img_original, tam)
            elif filtro == "gauss":
                self.img_procesada = ventana_deslizante_gauss(self.img_original, tam, sigma)
            elif filtro == "realce_bordes":
                self.img_procesada = ventana_deslizante_realce_bordes(self.img_original, tam)
            elif filtro == "binarizar":
                self.img_procesada = binarizar_imagen(self.img_original, umbral)
            elif filtro == "ecualizar":
                self.img_procesada = ecualizar_imagen(self.img_original)
            elif filtro == "potencia":
                self.img_procesada = aplicar_filtro_potencia(self.img_original, sigma)
            elif filtro == "salpimienta":
                prob = sigma / 100
                self.img_procesada = contaminar_salpimienta(self.img_original, prob)
            elif filtro == "gaussiano_ruido":
                self.img_procesada = contaminar_gaussiano(self.img_original, media=0, desvio=sigma)
            elif filtro == "exponencial_ruido":
                self.img_procesada = contaminar_exponencial(self.img_original, lambda_param=sigma)

            self.mostrar_imagenes()
            messagebox.showinfo("Exito", f"Filtro '{filtro}' aplicado correctamente")

        except Exception as e:
            messagebox.showerror("Error", f"Error al aplicar filtro: {str(e)}")

    def guardar_imagen(self):
        if self.img_procesada is None:
            messagebox.showerror("Error", "No hay imagen procesada para guardar")
            return

        ruta = filedialog.asksaveasfilename(defaultextension=".png", 
                                           filetypes=[("PNG", "*.png"), ("JPG", "*.jpg"), ("Todos", "*.*")])
        if ruta:
            self.img_procesada.save(ruta)
            messagebox.showinfo("Exito", f"Imagen guardada en {ruta}")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
