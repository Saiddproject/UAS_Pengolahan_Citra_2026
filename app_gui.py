"""
============================================================
  APLIKASI PENGOLAHAN CITRA DIGITAL - TEMA KENDARAAN
  Mata Kuliah : Pengolahan Citra Digital
  Universitas  : Pelita Bangsa - Fakultas Teknik
============================================================
  Versi Modern Dark Theme - FULLY FIXED
"""

import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ─── CEK LIBRARY TAMBAHAN ───
try:
    from skimage.filters import prewitt
    from skimage.segmentation import watershed
    LIB_EXTRA = True
except ImportError:
    LIB_EXTRA = False
    print("⚠️  Library skimage/scipy belum terinstall.")
    print("   Jalankan: pip install scikit-image scipy")


# ──────────────────────────────────────────────
#  FUNGSI-FUNGSI PENGOLAHAN CITRA
# ──────────────────────────────────────────────

class PengolahanCitra:
    """Kumpulan semua metode pengolahan citra digital."""

    @staticmethod
    def rgb_ke_grayscale(image_bgr):
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def rgb_ke_biner(image_bgr, threshold=127):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, biner = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        return biner

    @staticmethod
    def histogram_equalization(image_bgr):
        img_yuv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YUV)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

    @staticmethod
    def contrast_stretching(image_bgr):
        img_float = image_bgr.astype(np.float32)
        min_val = img_float.min()
        max_val = img_float.max()
        if max_val - min_val == 0:
            return image_bgr
        stretched = (img_float - min_val) / (max_val - min_val) * 255
        return stretched.astype(np.uint8)

    @staticmethod
    def brightness_adjustment(image_bgr, beta=50):
        return cv2.convertScaleAbs(image_bgr, alpha=1.0, beta=beta)

    @staticmethod
    def sharpening(image_bgr):
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(image_bgr, -1, kernel)

    @staticmethod
    def mean_filter(image_bgr, ksize=5):
        return cv2.blur(image_bgr, (ksize, ksize))

    @staticmethod
    def median_filter(image_bgr, ksize=5):
        return cv2.medianBlur(image_bgr, ksize)

    @staticmethod
    def gaussian_filter(image_bgr, ksize=5, sigma=1):
        return cv2.GaussianBlur(image_bgr, (ksize, ksize), sigma)

    @staticmethod
    def sobel_edge(image_bgr):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(sobelx, sobely)
        return cv2.convertScaleAbs(magnitude)

    @staticmethod
    def canny_edge(image_bgr, low=50, high=150):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.Canny(gray, low, high)

    @staticmethod
    def prewitt_edge(image_bgr):
        if not LIB_EXTRA:
            return PengolahanCitra.sobel_edge(image_bgr)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(float) / 255.0
        edges = prewitt(gray)
        return (edges * 255).astype(np.uint8)

    @staticmethod
    def thresholding_otsu(image_bgr):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    @staticmethod
    def kmeans_segmentation(image_bgr, k=3):
        data = image_bgr.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        centers = np.uint8(centers)
        return centers[labels.flatten()].reshape(image_bgr.shape)

    @staticmethod
    def watershed_segmentation(image_bgr):
        if not LIB_EXTRA:
            return PengolahanCitra.kmeans_segmentation(image_bgr, k=3)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        result = image_bgr.copy()
        result[cv2.watershed(result, markers) == -1] = [0, 0, 255]
        return result


# ──────────────────────────────────────────────
#  GUI MODERN DARK THEME - FIXED
# ──────────────────────────────────────────────

class AplikasiCitraModern(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🚗 Digital Image Processing - Vehicle Theme")
        self.geometry("1400x800")
        self.configure(bg="#0d1117")
        self.resizable(True, True)
        self.minsize(1200, 700)

        self.image_original = None
        self.image_current = None
        self.nama_file = ""

        # Color scheme
        self.colors = {
            'bg': '#0d1117',
            'bg_card': '#161b22',
            'bg_card_hover': '#1c2333',
            'bg_sidebar': '#0d1117',
            'bg_header': '#0d1117',
            'primary': '#58a6ff',
            'secondary': '#f0883e',
            'success': '#3fb950',
            'danger': '#f85149',
            'warning': '#d29922',
            'text': '#c9d1d9',
            'text_light': '#8b949e',
            'text_dark': '#0d1117',
            'border': '#30363d',
            'accent': '#1f6feb',
        }

        self._build_ui()

    def _build_ui(self):
        # ── HEADER ──────────────────────────────────────
        header = tk.Frame(self, bg=self.colors['bg_header'], height=75)
        header.pack(fill="x")
        header.pack_propagate(False)

        left_header = tk.Frame(header, bg=self.colors['bg_header'])
        left_header.pack(side="left", fill="y", padx=25)

        tk.Label(left_header, text="🚗", font=("Segoe UI", 30),
                 bg=self.colors['bg_header'], fg=self.colors['primary']).pack(side="left", padx=(0, 12))

        title_box = tk.Frame(left_header, bg=self.colors['bg_header'])
        title_box.pack(side="left")
        tk.Label(title_box, text="Digital Image Processing",
                 font=("Segoe UI", 18, "bold"), bg=self.colors['bg_header'],
                 fg=self.colors['text']).pack(anchor="w")
        tk.Label(title_box, text="Vehicle Theme • Universitas Pelita Bangsa",
                 font=("Segoe UI", 10), bg=self.colors['bg_header'],
                 fg=self.colors['text_light']).pack(anchor="w")

        tk.Label(header, text="v2.0", font=("Segoe UI", 10),
                 bg=self.colors['bg_header'], fg=self.colors['text_light'],
                 padx=20).pack(side="right")

        tk.Frame(self, bg=self.colors['border'], height=1).pack(fill="x")

        # ── TOOLBAR ──────────────────────────────────────
        toolbar = tk.Frame(self, bg=self.colors['bg_card'], height=55)
        toolbar.pack(fill="x", pady=(0, 1))
        toolbar.pack_propagate(False)

        btn_style = {
            'bg': self.colors['bg_card'],
            'fg': self.colors['text'],
            'font': ("Segoe UI", 10),
            'relief': "flat",
            'padx': 20,
            'pady': 8,
            'cursor': "hand2",
            'bd': 0
        }

        buttons = [
            ("📂 Open Image", self.buka_gambar, self.colors['primary']),
            ("💾 Save Result", self.simpan_hasil, self.colors['success']),
            ("🔄 Reset", self.reset_gambar, self.colors['warning']),
            ("📊 Histogram", self.tampilkan_histogram, self.colors['secondary']),
            ("📋 Batch Process", self.batch_process, self.colors['primary']),
        ]

        for text, cmd, color in buttons:
            btn = tk.Button(toolbar, text=text, command=cmd, **btn_style)
            btn.pack(side="left", padx=4)

            def on_enter(e, b=btn, c=color):
                b.config(bg='#1c2333', fg=c)
            def on_leave(e, b=btn):
                b.config(bg=self.colors['bg_card'], fg=self.colors['text'])
            btn.bind("<Enter>", on_enter)
            btn.bind("<Leave>", on_leave)

        # ── MAIN CONTENT ──────────────────────────────────
        main = tk.Frame(self, bg=self.colors['bg'])
        main.pack(fill="both", expand=True, padx=10, pady=10)

        # ── SIDEBAR ──────────────────────────────────────
        sidebar = tk.Frame(main, bg=self.colors['bg_card'], width=280)
        sidebar.pack(side="left", fill="y", padx=(0, 10))
        sidebar.pack_propagate(False)

        self._build_sidebar(sidebar)

        # ── IMAGE PANEL ──────────────────────────────────
        image_panel = tk.Frame(main, bg=self.colors['bg'])
        image_panel.pack(side="left", fill="both", expand=True)

        self._build_image_panel(image_panel)

        # ── STATUS BAR ──────────────────────────────────
        status = tk.Frame(self, bg=self.colors['bg_card'], height=32)
        status.pack(fill="x", side="bottom")
        status.pack_propagate(False)

        self.status_var = tk.StringVar(
            value="🚗 Welcome! Open a vehicle image to start processing."
        )
        tk.Label(status, textvariable=self.status_var,
                 font=("Segoe UI", 9), bg=self.colors['bg_card'],
                 fg=self.colors['text_light'], anchor="w",
                 padx=18).pack(fill="x")

        status_dot = tk.Label(status, text="●", font=("Segoe UI", 10),
                              bg=self.colors['bg_card'], fg=self.colors['success'])
        status_dot.pack(side="right", padx=15)

    def _build_sidebar(self, parent):
        """Sidebar dengan scroll yang berfungsi."""
        # Title
        title_frame = tk.Frame(parent, bg=self.colors['bg_card'])
        title_frame.pack(fill="x", padx=15, pady=(15, 8))

        tk.Label(title_frame, text="⚡ PROCESSING MENU",
                 font=("Segoe UI", 11, "bold"), fg=self.colors['primary'],
                 bg=self.colors['bg_card']).pack(anchor="w")

        tk.Frame(parent, bg=self.colors['border'], height=1).pack(fill="x", padx=15, pady=5)

        # ── SCROLLABLE AREA ──────────────────────────────
        scroll_frame = tk.Frame(parent, bg=self.colors['bg_card'])
        scroll_frame.pack(fill="both", expand=True, padx=5, pady=5)

        canvas = tk.Canvas(scroll_frame, bg=self.colors['bg_card'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(scroll_frame, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=self.colors['bg_card'])

        canvas.configure(yscrollcommand=scrollbar.set)
        canvas_window = canvas.create_window((0, 0), window=inner, anchor="nw", width=250)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # ── BIND EVENTS ──────────────────────────────────
        def _configure_inner(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(canvas_window, width=canvas.winfo_width())

        def _configure_canvas(event):
            canvas.itemconfig(canvas_window, width=event.width)

        inner.bind("<Configure>", _configure_inner)
        canvas.bind("<Configure>", _configure_canvas)

        # ── MOUSE WHEEL SCROLL ──────────────────────────
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_mousewheel(event):
            canvas.bind_all("<MouseWheel>", _on_mousewheel)

        def _unbind_mousewheel(event):
            canvas.unbind_all("<MouseWheel>")

        canvas.bind("<Enter>", _bind_mousewheel)
        canvas.bind("<Leave>", _unbind_mousewheel)

        # ── KATEGORI ──────────────────────────────────────
        categories = [
            ("🔄 Conversion", [
                ("RGB → Grayscale", "grayscale"),
                ("RGB → Binary", "biner"),
            ]),
            ("✨ Enhancement", [
                ("Histogram Equalization", "hist_eq"),
                ("Contrast Stretching", "contrast"),
                ("Brightness +50", "brightness"),
                ("Sharpening", "sharpen"),
            ]),
            ("🌀 Filtering", [
                ("Mean Filter", "mean"),
                ("Median Filter", "median"),
                ("Gaussian Filter", "gaussian"),
            ]),
            ("🔍 Edge Detection", [
                ("Sobel", "sobel"),
                ("Canny", "canny"),
                ("Prewitt", "prewitt"),
            ]),
            ("🧩 Segmentation", [
                ("Otsu Thresholding", "otsu"),
                ("K-Means (k=3)", "kmeans"),
                ("Watershed", "watershed"),
            ]),
        ]

        for cat_name, items in categories:
            cat_frame = tk.Frame(inner, bg=self.colors['bg_card'])
            cat_frame.pack(fill="x", padx=8, pady=(10, 2))

            tk.Label(cat_frame, text=cat_name,
                     font=("Segoe UI", 9, "bold"),
                     fg=self.colors['secondary'], bg=self.colors['bg_card'],
                     anchor="w").pack(fill="x", padx=8)

            for btn_text, method in items:
                btn = tk.Button(inner, text=f"  {btn_text}",
                                command=lambda m=method: self.proses(m),
                                font=("Segoe UI", 9),
                                bg=self.colors['bg_card'],
                                fg=self.colors['text'],
                                relief="flat", anchor="w",
                                padx=18, pady=6, bd=0,
                                cursor="hand2")
                btn.pack(fill="x", padx=12, pady=1)

                def on_enter(e, b=btn):
                    b.config(bg=self.colors['bg_card_hover'], fg=self.colors['primary'])
                def on_leave(e, b=btn):
                    b.config(bg=self.colors['bg_card'], fg=self.colors['text'])
                btn.bind("<Enter>", on_enter)
                btn.bind("<Leave>", on_leave)

            tk.Frame(inner, bg=self.colors['border'], height=1).pack(
                fill="x", padx=15, pady=4)

        # Update scroll region
        inner.update_idletasks()
        canvas.configure(scrollregion=canvas.bbox("all"))

    def _build_image_panel(self, parent):
        """Panel gambar modern."""
        container = tk.Frame(parent, bg=self.colors['bg_card'], relief="flat", bd=0)
        container.pack(fill="both", expand=True)

        title_bar = tk.Frame(container, bg=self.colors['bg_card'], height=35)
        title_bar.pack(fill="x", padx=10, pady=(8, 0))

        tk.Label(title_bar, text="🖼️ Image Viewer",
                 font=("Segoe UI", 10, "bold"), bg=self.colors['bg_card'],
                 fg=self.colors['text']).pack(side="left")

        self.info_var = tk.StringVar(value="No image loaded")
        tk.Label(title_bar, textvariable=self.info_var,
                 font=("Segoe UI", 9), bg=self.colors['bg_card'],
                 fg=self.colors['text_light']).pack(side="right")

        tk.Frame(container, bg=self.colors['border'], height=1).pack(fill="x", padx=10)

        display = tk.Frame(container, bg=self.colors['bg'])
        display.pack(fill="both", expand=True, padx=10, pady=10)

        # Original
        orig_frame = tk.LabelFrame(display,
                                   text=" 📷 ORIGINAL ",
                                   font=("Segoe UI", 9, "bold"),
                                   fg=self.colors['primary'],
                                   bg=self.colors['bg_card'],
                                   relief="flat", bd=1)
        orig_frame.pack(side="left", fill="both", expand=True, padx=4, pady=4)

        self.label_orig = tk.Label(orig_frame, bg=self.colors['bg'],
                                   text="No Image\n\n📂 Click 'Open Image'",
                                   fg=self.colors['text_light'],
                                   font=("Segoe UI", 12))
        self.label_orig.pack(fill="both", expand=True, padx=5, pady=5)

        # Result
        result_frame = tk.LabelFrame(display,
                                     text=" ✅ RESULT ",
                                     font=("Segoe UI", 9, "bold"),
                                     fg=self.colors['success'],
                                     bg=self.colors['bg_card'],
                                     relief="flat", bd=1)
        result_frame.pack(side="left", fill="both", expand=True, padx=4, pady=4)

        self.label_hasil = tk.Label(result_frame, bg=self.colors['bg'],
                                    text="No Result\n\n⚡ Select a process",
                                    fg=self.colors['text_light'],
                                    font=("Segoe UI", 12))
        self.label_hasil.pack(fill="both", expand=True, padx=5, pady=5)

    # ── HELPERS ─────────────────────────────────────────
    def _tampilkan_gambar(self, label_widget, img_bgr_or_gray, max_w=580, max_h=440):
        if img_bgr_or_gray is None:
            return
        if len(img_bgr_or_gray.shape) == 2:
            img_rgb = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2RGB)

        h, w = img_rgb.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        nw, nh = int(w * scale), int(h * scale)

        img_pil = Image.fromarray(img_rgb).resize((nw, nh), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img_pil)
        label_widget.configure(image=photo, text="")
        label_widget.image = photo

    def _set_status(self, msg):
        self.status_var.set(f"🚗 {msg}")
        self.update_idletasks()

    # ── AKSI UTAMA ──────────────────────────────────────
    def buka_gambar(self):
        path = filedialog.askopenfilename(
            title="Select Vehicle Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff")]
        )
        if not path:
            return

        self.image_original = cv2.imread(path)
        if self.image_original is None:
            messagebox.showerror("Error", "Failed to load image!")
            return

        self.image_current = self.image_original.copy()
        self.nama_file = os.path.basename(path)

        self._tampilkan_gambar(self.label_orig, self.image_original)
        self.label_hasil.configure(image="", text="No Result\n\n⚡ Select a process")

        h, w = self.image_original.shape[:2]
        self.info_var.set(f"📁 {self.nama_file}  |  {w}×{h} px")
        self._set_status(f"Image loaded: {self.nama_file}")

    def simpan_hasil(self):
        if self.image_current is None:
            messagebox.showwarning("Warning", "No result to save!")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")]
        )
        if path:
            cv2.imwrite(path, self.image_current)
            self._set_status(f"Saved: {os.path.basename(path)}")

    def reset_gambar(self):
        if self.image_original is None:
            return
        self.image_current = self.image_original.copy()
        self._tampilkan_gambar(self.label_orig, self.image_original)
        self.label_hasil.configure(image="", text="No Result\n\n⚡ Select a process")
        self._set_status("Image reset to original")

    def proses(self, metode):
        if self.image_original is None:
            messagebox.showwarning("Warning", "Please open an image first!")
            return

        pc = PengolahanCitra
        map_metode = {
            "grayscale": (pc.rgb_ke_grayscale, "Grayscale"),
            "biner": (pc.rgb_ke_biner, "Binary"),
            "hist_eq": (pc.histogram_equalization, "Histogram Equalization"),
            "contrast": (pc.contrast_stretching, "Contrast Stretching"),
            "brightness": (pc.brightness_adjustment, "Brightness +50"),
            "sharpen": (pc.sharpening, "Sharpening"),
            "mean": (pc.mean_filter, "Mean Filter"),
            "median": (pc.median_filter, "Median Filter"),
            "gaussian": (pc.gaussian_filter, "Gaussian Filter"),
            "sobel": (pc.sobel_edge, "Sobel Edge"),
            "canny": (pc.canny_edge, "Canny Edge"),
            "prewitt": (pc.prewitt_edge, "Prewitt Edge"),
            "otsu": (pc.thresholding_otsu, "Otsu Thresholding"),
            "kmeans": (pc.kmeans_segmentation, "K-Means (k=3)"),
            "watershed": (pc.watershed_segmentation, "Watershed"),
        }

        func, label = map_metode[metode]
        try:
            hasil = func(self.image_original.copy())
        except Exception as e:
            messagebox.showerror("Error", f"Process failed:\n{e}")
            return

        self.image_current = hasil
        self._tampilkan_gambar(self.label_hasil, hasil)
        self._set_status(f"Done: {label}")

    def tampilkan_histogram(self):
        if self.image_original is None:
            messagebox.showwarning("Warning", "Open an image first!")
            return

        win = tk.Toplevel(self)
        win.title("📊 Histogram Comparison")
        win.configure(bg=self.colors['bg'])
        win.geometry("900x450")

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), facecolor=self.colors['bg'])
        images = [("Original Image", self.image_original),
                  ("Result Image", self.image_current)]

        for ax, (title, img) in zip(axes, images):
            ax.set_facecolor(self.colors['bg_card'])
            ax.set_title(title, color=self.colors['text'], fontsize=11, fontweight="bold")
            ax.tick_params(colors=self.colors['text_light'])
            for spine in ax.spines.values():
                spine.set_edgecolor(self.colors['border'])
            if img is None:
                continue
            if len(img.shape) == 2:
                ax.plot(cv2.calcHist([img], [0], None, [256], [0, 256]),
                        color=self.colors['primary'], linewidth=2)
            else:
                colors = ["#f85149", "#3fb950", "#58a6ff"]
                labels = ["Red", "Green", "Blue"]
                for ch, col, lbl in zip([0, 1, 2], colors, labels):
                    hist = cv2.calcHist([img], [ch], None, [256], [0, 256])
                    ax.plot(hist, color=col, label=lbl, linewidth=1.5, alpha=0.8)
                ax.legend(facecolor=self.colors['bg_card'],
                         labelcolor=self.colors['text'], fontsize=8)

        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    def batch_process(self):
        folder = filedialog.askdirectory(title="Select Vehicle Images Folder")
        if not folder:
            return

        out_folder = os.path.join(folder, "processed_results")
        os.makedirs(out_folder, exist_ok=True)

        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
        files = [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts]

        if not files:
            messagebox.showinfo("Info", "No images found in this folder.")
            return

        pc = PengolahanCitra
        proses_list = [
            ("grayscale", pc.rgb_ke_grayscale),
            ("biner", pc.rgb_ke_biner),
            ("hist_eq", pc.histogram_equalization),
            ("sharpen", pc.sharpening),
            ("mean", pc.mean_filter),
            ("median", pc.median_filter),
            ("gaussian", pc.gaussian_filter),
            ("sobel", pc.sobel_edge),
            ("canny", pc.canny_edge),
            ("prewitt", pc.prewitt_edge),
            ("otsu", pc.thresholding_otsu),
            ("kmeans", pc.kmeans_segmentation),
            ("watershed", pc.watershed_segmentation),
        ]

        win = tk.Toplevel(self)
        win.title("🚗 Batch Processing")
        win.configure(bg=self.colors['bg'])
        win.geometry("450x150")

        tk.Label(win, text="Processing Images...",
                 font=("Segoe UI", 12, "bold"), bg=self.colors['bg'],
                 fg=self.colors['text']).pack(pady=15)

        progress = ttk.Progressbar(win, length=380, mode="determinate",
                                   maximum=len(files))
        progress.pack(pady=5)

        info_lbl = tk.Label(win, text="", bg=self.colors['bg'],
                            fg=self.colors['text_light'],
                            font=("Segoe UI", 9))
        info_lbl.pack()

        for idx, fname in enumerate(files):
            img_path = os.path.join(folder, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            name, _ = os.path.splitext(fname)
            for tag, func in proses_list:
                try:
                    result = func(img.copy())
                    cv2.imwrite(os.path.join(out_folder, f"{name}_{tag}.png"), result)
                except Exception:
                    pass
            progress["value"] = idx + 1
            info_lbl.config(text=f"Processing: {fname} ({idx+1}/{len(files)})")
            win.update()

        win.destroy()
        messagebox.showinfo(
            "Complete",
            f"✅ Batch processing complete!\n"
            f"{len(files)} images processed.\n"
            f"Results saved in:\n{out_folder}"
        )
        self._set_status(f"Batch processed {len(files)} images")


# ──────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("🚗 DIGITAL IMAGE PROCESSING - VEHICLE THEME")
    print("   Universitas Pelita Bangsa")
    print("-" * 50)
    if not LIB_EXTRA:
        print("⚠️  Optional: Install scikit-image & scipy for Prewitt & Watershed")
        print("   pip install scikit-image scipy")
    print("-" * 50)
    app = AplikasiCitraModern()
    app.mainloop()