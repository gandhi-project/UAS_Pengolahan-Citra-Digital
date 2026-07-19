import os
import glob
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

import image_processing as ip

# ---------------------------------------------------------------------
# Palet warna (mengikuti nuansa "Pixel Editor" pada project UTS)
# ---------------------------------------------------------------------
PRIMARY = "#6C63FF"
SECONDARY = "#4CAFEF"
BG_COLOR = "#F5F7FA"
CARD_COLOR = "#FFFFFF"
TEXT_DARK = "#1F2937"
SUCCESS = "#00C853"
DANGER = "#FF6B6B"

VIEW_SIZE = 340  # ukuran kotak preview gambar (px)


class CVApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Computer Vision Studio - UAS Pengolahan Citra Digital")
        self.geometry("1500x820")
        self.configure(bg=BG_COLOR)
        self.minsize(1300, 750)

        # State
        self.dataset_folder = None
        self.current_path = None
        self.img_bgr = None            # citra asli (BGR, dari cv2)
        self.stage_img = None          # citra hasil tahap praproses terakhir (grayscale)
        self.binary_img = None         # hasil segmentasi
        self.output_display_img = None  # citra terakhir yang ditampilkan di panel output
        self.input_photo = None
        self.output_photo = None

        self._build_style()
        self._build_layout()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG_COLOR)
        style.configure("Card.TFrame", background=CARD_COLOR)
        style.configure(
            "Header.TLabel",
            background=BG_COLOR,
            foreground=PRIMARY,
            font=("Segoe UI", 16, "bold"),
        )
        style.configure(
            "SubHeader.TLabel",
            background=BG_COLOR,
            foreground=TEXT_DARK,
            font=("Segoe UI", 11, "bold"),
        )
        style.configure(
            "Body.TLabel",
            background=BG_COLOR,
            foreground=TEXT_DARK,
            font=("Segoe UI", 9),
        )

    def _build_layout(self):
        root = ttk.Frame(self, style="TFrame")
        root.pack(fill="both", expand=True, padx=10, pady=10)

        self._build_sidebar(root)
        self._build_input_panel(root)
        self._build_tools_panel(root)
        self._build_output_panel(root)
        self._build_footer()

    # ---- Sidebar: folder browser + daftar citra --------------------
    def _build_sidebar(self, root):
        frame = ttk.Frame(root, style="TFrame", width=260)
        frame.pack(side="left", fill="y", padx=(0, 10))
        frame.pack_propagate(False)

        ttk.Label(frame, text="CV STUDIO", style="Header.TLabel").pack(
            anchor="w", pady=(0, 15)
        )

        browse_row = ttk.Frame(frame, style="TFrame")
        browse_row.pack(fill="x", pady=(0, 10))
        tk.Button(
            browse_row,
            text="BUKA FOLDER DATASET",
            command=self.on_browse_folder,
            bg=PRIMARY,
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        ).pack(fill="x", ipady=6)

        ttk.Label(frame, text="KOLEKSI CITRA", style="SubHeader.TLabel").pack(
            anchor="w", pady=(5, 5)
        )

        list_frame = tk.Frame(frame, bg="white", bd=1, relief="solid")
        list_frame.pack(fill="both", expand=True)

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side="right", fill="y")

        self.img_listbox = tk.Listbox(
            list_frame,
            yscrollcommand=scrollbar.set,
            font=("Segoe UI", 9),
            bg="white",
            fg="black",
            bd=0,
            highlightthickness=0,
        )
        self.img_listbox.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.img_listbox.yview)
        self.img_listbox.bind("<<ListboxSelect>>", self.on_select_image)

        tk.Button(
            frame,
            text="UJI AKURASI DATASET (BATCH TEST)",
            command=self.on_batch_test,
            bg=SECONDARY,
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        ).pack(fill="x", pady=(10, 0), ipady=6)

    # ---- Panel citra input -------------------------------------------
    def _build_input_panel(self, root):
        frame = ttk.Frame(root, style="TFrame", width=380)
        frame.pack(side="left", fill="y", padx=(0, 10))
        frame.pack_propagate(False)

        ttk.Label(frame, text="INPUT IMAGE", style="Header.TLabel").pack(anchor="w")

        card = tk.Frame(frame, bg="white", bd=1, relief="solid")
        card.pack(pady=10)
        self.input_canvas = tk.Label(
            card, bg="white", width=VIEW_SIZE, height=VIEW_SIZE
        )
        self.input_canvas.pack()

        self.filepath_label = ttk.Label(
            frame, text="", style="Body.TLabel", wraplength=360
        )
        self.filepath_label.pack(anchor="w")

        self.info_label = ttk.Label(frame, text="", style="Body.TLabel")
        self.info_label.pack(anchor="w", pady=(5, 0))

    # ---- Panel tools (pipeline) ---------------------------------------
    def _build_tools_panel(self, root):
        frame = ttk.Frame(root, style="TFrame", width=280)
        frame.pack(side="left", fill="y", padx=(0, 10))
        frame.pack_propagate(False)

        ttk.Label(frame, text="PIPELINE", style="Header.TLabel").pack(anchor="w")

        ttk.Label(
            frame, text="Lapisan 1 - Praproses", style="SubHeader.TLabel"
        ).pack(anchor="w", pady=(10, 5))

        self._tool_button(frame, "Restorasi / Denoising (Median)", self.on_denoise)
        self._tool_button(frame, "Blur / Smoothing (Gaussian)", self.on_blur)
        self._tool_button(frame, "Sharpening (Unsharp Mask)", self.on_sharpen)
        self._tool_button(frame, "Edge Detection (Canny)", self.on_edge)
        self._tool_button(frame, "Operasi Morfologi (Opening)", self.on_morph)

        ttk.Label(
            frame, text="Lapisan 2 - Segmentasi", style="SubHeader.TLabel"
        ).pack(anchor="w", pady=(15, 5))
        self._tool_button(
            frame, "Segmentasi (Otsu Threshold)", self.on_segment, color=SECONDARY
        )

        ttk.Label(
            frame, text="Lapisan 3 - Pengenalan Pola", style="SubHeader.TLabel"
        ).pack(anchor="w", pady=(15, 5))
        self._tool_button(
            frame, "Ekstrak Fitur && Klasifikasi", self.on_classify, color=SUCCESS
        )

        ttk.Label(frame, text="Lainnya", style="SubHeader.TLabel").pack(
            anchor="w", pady=(15, 5)
        )
        self._tool_button(
            frame, "Jalankan Pipeline Lengkap", self.on_run_full, color=PRIMARY
        )
        self._tool_button(frame, "Reset ke Citra Asli", self.on_reset, color=DANGER)

    def _tool_button(self, parent, text, command, color=None):
        color = color or "#455A64"
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=color,
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            wraplength=250,
            justify="left",
            anchor="w",
        )
        btn.pack(fill="x", pady=3, ipady=6, padx=2)
        return btn

    # ---- Panel output + hasil -----------------------------------------
    def _build_output_panel(self, root):
        frame = ttk.Frame(root, style="TFrame")
        frame.pack(side="left", fill="both", expand=True)

        ttk.Label(frame, text="OUTPUT IMAGE", style="Header.TLabel").pack(anchor="w")

        card = tk.Frame(frame, bg="white", bd=1, relief="solid")
        card.pack(pady=10)
        self.output_canvas = tk.Label(
            card, bg="white", width=VIEW_SIZE, height=VIEW_SIZE
        )
        self.output_canvas.pack()

        self.stage_label = ttk.Label(
            frame, text="Ready", style="SubHeader.TLabel", foreground=PRIMARY
        )
        self.stage_label.pack(anchor="w")

        ttk.Label(frame, text="HASIL / FITUR", style="SubHeader.TLabel").pack(
            anchor="w", pady=(10, 5)
        )
        self.result_text = tk.Text(
            frame, height=10, width=50, font=("Consolas", 10), bg="white", bd=1,
            relief="solid",
        )
        self.result_text.pack(fill="both", expand=True)

    def _build_footer(self):
        footer = tk.Frame(self, bg=BG_COLOR)
        footer.pack(fill="x", pady=(0, 5))
        tk.Frame(footer, bg="#D6D6D6", height=1).pack(fill="x", pady=(0, 8))
        tk.Label(
            footer,
            text="UAS Pengolahan Citra Digital - Tema A: Bentuk Geometris "
                 "(Lingkaran, Persegi, Segitiga, Bintang)",
            bg=BG_COLOR,
            fg=PRIMARY,
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=5)

    # ------------------------------------------------------------------
    # Helpers tampilan citra
    # ------------------------------------------------------------------
    @staticmethod
    def _cv_to_photo(cv_img):
        """cv2 image (gray / BGR) -> ImageTk.PhotoImage, di-fit ke VIEW_SIZE."""
        rgb = ip.to_display_rgb(cv_img)
        pil_img = Image.fromarray(rgb)
        pil_img.thumbnail((VIEW_SIZE - 10, VIEW_SIZE - 10))
        return ImageTk.PhotoImage(pil_img)

    def _show_input(self, cv_img):
        self.input_photo = self._cv_to_photo(cv_img)
        self.input_canvas.configure(image=self.input_photo)

    def _show_output(self, cv_img, stage_text):
        self.output_photo = self._cv_to_photo(cv_img)
        self.output_canvas.configure(image=self.output_photo)
        self.stage_label.configure(text=stage_text)
        self.output_display_img = cv_img

    def _log(self, text, clear=True):
        if clear:
            self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, text)

    def _require_image(self):
        if self.img_bgr is None:
            messagebox.showwarning("Belum ada citra", "Silakan pilih citra terlebih dahulu.")
            return False
        return True

    # ------------------------------------------------------------------
    # Event handlers - sidebar
    # ------------------------------------------------------------------
    def on_browse_folder(self):
        folder = filedialog.askdirectory(title="Pilih folder dataset")
        if not folder:
            return
        self.dataset_folder = folder

        patterns = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        files = []
        for pattern in patterns:
            files.extend(glob.glob(os.path.join(folder, "**", pattern), recursive=True))
        files = sorted(files)

        self.img_listbox.delete(0, tk.END)
        self._listbox_paths = files
        for f in files:
            rel = os.path.relpath(f, folder)
            self.img_listbox.insert(tk.END, rel)

        if not files:
            messagebox.showinfo(
                "Tidak ada citra",
                "Tidak ditemukan file citra (.png/.jpg/.jpeg/.bmp) di folder ini.",
            )

    def on_select_image(self, event):
        selection = self.img_listbox.curselection()
        if not selection:
            return
        path = self._listbox_paths[selection[0]]
        self._load_image(path)

    def _load_image(self, path):
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Gagal membuka citra", f"Tidak bisa membaca file:\n{path}")
            return

        self.current_path = path
        self.img_bgr = img
        self.stage_img = ip.to_gray(img)
        self.binary_img = None

        self._show_input(img)
        self._show_output(img, "Ready")
        self.filepath_label.configure(text=path)

        h, w = img.shape[:2]
        self.info_label.configure(text=f"Ukuran: {w} x {h} px | Channel: {img.shape[2] if img.ndim==3 else 1}")
        self._log(f"Citra dimuat: {os.path.basename(path)}\nUkuran: {w}x{h}\n")

    # ------------------------------------------------------------------
    # Event handlers - Lapisan 1 (Praproses)
    # ------------------------------------------------------------------
    def on_denoise(self):
        if not self._require_image():
            return
        self.stage_img = ip.restore_denoise(self.stage_img, ksize=5)
        self._show_output(self.stage_img, "Restorasi / Denoising (Median Filter)")
        self._log("Teknik: Restorasi/Denoising (Median Filter, ksize=5)\n"
                   "Kegunaan: menghilangkan noise salt-and-pepper.")

    def on_blur(self):
        if not self._require_image():
            return
        self.stage_img = ip.blur_smoothing(self.stage_img, ksize=5)
        self._show_output(self.stage_img, "Blur / Smoothing (Gaussian Filter)")
        self._log("Teknik: Blur/Smoothing (Gaussian Filter, ksize=5)\n"
                   "Kegunaan: meredam noise & menghaluskan citra sebelum segmentasi.")

    def on_sharpen(self):
        if not self._require_image():
            return
        self.stage_img = ip.sharpening(self.stage_img, amount=1.5)
        self._show_output(self.stage_img, "Sharpening (Unsharp Masking)")
        self._log("Teknik: Sharpening (Unsharp Masking, amount=1.5)\n"
                   "Kegunaan: mempertegas tepi objek.")

    def on_edge(self):
        if not self._require_image():
            return
        edges = ip.edge_detection(self.stage_img)
        self._show_output(edges, "Edge Detection (Canny)")
        self._log("Teknik: Edge Detection (Canny, t1=50, t2=150)\n"
                   "Kegunaan: menampilkan tepi/kontur objek.")

    def on_morph(self):
        if not self._require_image():
            return
        # Operasi morfologi butuh citra biner -> threshold cepat dulu
        _, binary = cv2.threshold(self.stage_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        opened = ip.morphology_op(binary, op="opening", ksize=5)
        self._show_output(opened, "Operasi Morfologi (Opening)")
        self._log("Teknik: Operasi Morfologi - Opening (Erosi lalu Dilasi, ksize=5)\n"
                   "Kegunaan: menghapus bintik noise kecil pada citra biner.")

    # ------------------------------------------------------------------
    # Event handlers - Lapisan 2 (Segmentasi)
    # ------------------------------------------------------------------
    def on_segment(self):
        if not self._require_image():
            return
        self.binary_img = ip.segment_threshold(self.stage_img)
        self._show_output(self.binary_img, "Segmentasi (Otsu Thresholding)")
        self._log("Metode Segmentasi: Thresholding (Otsu, otomatis)\n"
                   "+ Morphological cleanup (closing -> opening).")

    # ------------------------------------------------------------------
    # Event handlers - Lapisan 3 (Pengenalan Pola)
    # ------------------------------------------------------------------
    def on_classify(self):
        if not self._require_image():
            return
        if self.binary_img is None:
            self.binary_img = ip.segment_threshold(self.stage_img)

        features = ip.extract_features(self.binary_img)
        label, detail = ip.classify_shape(features)

        vis = self._draw_result(self.img_bgr, features, label)
        self._show_output(vis, f"Prediksi: {label}")

        if features is None:
            self._log("Tidak ada objek terdeteksi pada hasil segmentasi.")
            return

        report = (
            f"=== FITUR BENTUK (Representasi & Deskripsi Citra) ===\n"
            f"Area           : {features['area']:.1f}\n"
            f"Perimeter      : {features['perimeter']:.1f}\n"
            f"Circularity    : {features['circularity']}\n"
            f"Jumlah Sudut   : {features['vertices']}\n"
            f"Aspect Ratio   : {features['aspect_ratio']}\n"
            f"Solidity       : {features['solidity']}\n\n"
            f"=== PENGENALAN POLA (Rule-Based) ===\n"
            f"Prediksi Kelas : {label}\n"
            f"Aturan dipakai : {detail.get('aturan', '-')}\n"
            f"Detail fitur   : {detail.get('alasan', '-')}\n"
        )
        self._log(report)

    def _draw_result(self, img_bgr, features, label):
        vis = img_bgr.copy()
        if features is not None:
            cv2.drawContours(vis, [features["contour"]], -1, (0, 200, 0), 3)
            x, y, w, h = features["bbox"]
            cv2.putText(
                vis, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (255, 0, 0), 3, cv2.LINE_AA,
            )
        return vis

    # ------------------------------------------------------------------
    # Pipeline lengkap & reset
    # ------------------------------------------------------------------
    def on_run_full(self):
        if not self._require_image():
            return
        result = ip.run_full_pipeline(self.img_bgr)
        self.stage_img = result["sharpened"]
        self.binary_img = result["binary"]

        vis = self._draw_result(self.img_bgr, result["features"], result["label"])
        self._show_output(vis, f"Pipeline selesai -> Prediksi: {result['label']}")

        if result["features"]:
            f = result["features"]
            report = (
                "=== PIPELINE LENGKAP ===\n"
                "1. Restorasi/Denoising (Median)\n"
                "2. Blur/Smoothing (Gaussian)\n"
                "3. Sharpening (Unsharp Masking)\n"
                "4. Segmentasi (Otsu Threshold + morfologi)\n"
                "5. Ekstraksi Fitur & Klasifikasi\n\n"
                f"Area={f['area']:.1f}  Perimeter={f['perimeter']:.1f}  "
                f"Circularity={f['circularity']}\n"
                f"Vertices={f['vertices']}  AspectRatio={f['aspect_ratio']}  "
                f"Solidity={f['solidity']}\n\n"
                f"HASIL KLASIFIKASI: {result['label']}\n"
                f"Aturan: {result['detail'].get('aturan', '-')}"
            )
        else:
            report = "Pipeline selesai, namun tidak ada objek terdeteksi."
        self._log(report)

    def on_reset(self):
        if not self._require_image():
            return
        self.stage_img = ip.to_gray(self.img_bgr)
        self.binary_img = None
        self._show_output(self.img_bgr, "Ready")
        self._log("Direset ke citra asli.")

    # ------------------------------------------------------------------
    # Batch test / evaluasi akurasi dataset (untuk laporan)
    # ------------------------------------------------------------------
    def on_batch_test(self):
        if not self.dataset_folder:
            messagebox.showwarning(
                "Folder belum dipilih", "Buka folder dataset terlebih dahulu."
            )
            return

        class_dirs = [
            d for d in sorted(glob.glob(os.path.join(self.dataset_folder, "*")))
            if os.path.isdir(d)
        ]
        if not class_dirs:
            messagebox.showinfo(
                "Struktur tidak sesuai",
                "Batch test membutuhkan struktur folder per-kelas, contoh:\n"
                "dataset/Lingkaran/*.png, dataset/Persegi/*.png, dst.",
            )
            return

        total = 0
        correct = 0
        per_class = {}
        wrong_list = []

        for class_dir in class_dirs:
            class_name = os.path.basename(class_dir)
            files = sorted(
                glob.glob(os.path.join(class_dir, "*.png"))
                + glob.glob(os.path.join(class_dir, "*.jpg"))
            )
            per_class[class_name] = [0, 0]  # [benar, total]

            for f in files:
                img = cv2.imread(f)
                if img is None:
                    continue
                result = ip.run_full_pipeline(img)
                pred = result["label"]

                total += 1
                per_class[class_name][1] += 1
                if pred == class_name:
                    correct += 1
                    per_class[class_name][0] += 1
                else:
                    wrong_list.append((os.path.basename(f), class_name, pred))

        lines = ["=== HASIL UJI AKURASI (BATCH TEST) ===\n"]
        for cls, (c, t) in per_class.items():
            acc = (c / t * 100) if t else 0
            lines.append(f"{cls:12s}: {c}/{t} benar ({acc:.1f}%)")

        overall = (correct / total * 100) if total else 0
        lines.append(f"\nTOTAL: {correct}/{total} benar -> Akurasi {overall:.1f}%\n")

        if wrong_list:
            lines.append("Kasus salah kenali:")
            for fname, true_c, pred_c in wrong_list:
                lines.append(f"  - {fname}: asli={true_c}, prediksi={pred_c}")
        else:
            lines.append("Tidak ada kasus salah kenali pada dataset ini.")

        self._log("\n".join(lines))
        self.stage_label.configure(text=f"Batch Test selesai - Akurasi {overall:.1f}%")


if __name__ == "__main__":
    app = CVApp()
    app.mainloop()
