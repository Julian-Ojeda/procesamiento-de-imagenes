import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Editor de Imágenes")
        self.root.geometry("900x500")

        # Estado del menú
        self.menu_abierto = False

        # -------------------------
        # FRAME MENÚ LATERAL
        # -------------------------
        self.menu_frame = tk.Frame(root, bg="lightgray", width=0)
        self.menu_frame.pack(side="left", fill="y")

        # Botón toggle menú
        self.toggle_btn = tk.Button(root, text="☰", command=self.toggle_menu)
        self.toggle_btn.place(x=10, y=10)

        # -------------------------
        # FRAME CENTRAL
        # -------------------------
        self.main_frame = tk.Frame(root)
        self.main_frame.pack(expand=True)

        # Labels imágenes
        self.img_original_label = tk.Label(self.main_frame)
        self.img_original_label.grid(row=0, column=0, padx=20)

        self.img_filtrada_label = tk.Label(self.main_frame)
        self.img_filtrada_label.grid(row=0, column=1, padx=20)

        # Botón cargar imagen
        self.load_btn = tk.Button(
            self.main_frame,
            text="Cargar Imagen",
            command=self.cargar_imagen
        )
        self.load_btn.grid(row=1, column=0, columnspan=2, pady=10)

        # Variables imagen
        self.img_original = None
        self.img_filtrada = None

        # Crear botones del menú (vacíos por ahora)
        self.crear_botones_menu()

    # -------------------------
    # MENÚ DESPLEGABLE
    # -------------------------
    def toggle_menu(self):
        if self.menu_abierto:
            self.menu_frame.config(width=0)
        else:
            self.menu_frame.config(width=200)

        self.menu_abierto = not self.menu_abierto

    def crear_botones_menu(self):
        # Por ahora solo placeholders
        botones = [
            ("Filtro 1", self.placeholder),
            ("Filtro 2", self.placeholder),
            ("Filtro 3", self.placeholder)
        ]

        for texto, comando in botones:
            btn = tk.Button(self.menu_frame, text=texto, command=comando)
            btn.pack(pady=10, fill="x")

    def placeholder(self):
        print("Filtro no implementado todavía")

    # -------------------------
    # CARGAR IMAGEN
    # -------------------------
    def cargar_imagen(self):
        ruta = filedialog.askopenfilename()

        if ruta:
            self.img_original = Image.open(ruta)
            self.img_filtrada = self.img_original.copy()

            self.mostrar_imagenes()

    def mostrar_imagenes(self):
        img1 = self.img_original.resize((300, 300))
        img2 = self.img_filtrada.resize((300, 300))

        self.tk_img1 = ImageTk.PhotoImage(img1)
        self.tk_img2 = ImageTk.PhotoImage(img2)

        self.img_original_label.config(image=self.tk_img1)
        self.img_filtrada_label.config(image=self.tk_img2)