import cv2
import numpy as np


# =====================================================================
# Util
# =====================================================================

def to_gray(img_bgr):
    """Konversi citra BGR (OpenCV) ke grayscale."""
    if len(img_bgr.shape) == 2:
        return img_bgr.copy()
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def to_display_rgb(img):
    """Konversi citra (gray atau BGR) ke RGB untuk ditampilkan di GUI (PIL)."""
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# =====================================================================
# LAPISAN 1 - PRAPROSES CITRA  (5 dari 7 teknik wajib diimplementasikan)
# Teknik yang dipilih:
#   1. Blur / Smoothing   -> Gaussian Filter
#   2. Sharpening         -> Unsharp Masking
#   3. Edge Detection     -> Canny
#   4. Restorasi/Denoising-> Median Filter (untuk noise Salt-and-Pepper)
#   5. Operasi Morfologi  -> Opening & Closing
# (Adaptive Thresholding & Histogram Equalization TIDAK dipakai agar
#  tidak tumpang-tindih dengan teknik segmentasi Otsu Thresholding
#  pada Lapisan 2 - dataset sintetis sudah berkontras tinggi.)
# =====================================================================

def add_salt_and_pepper_noise(img_gray, amount=0.03):
    """Menambahkan noise salt-and-pepper, dipakai untuk demo Restorasi."""
    noisy = img_gray.copy()
    h, w = noisy.shape
    n_salt = int(amount * h * w * 0.5)
    n_pepper = int(amount * h * w * 0.5)

    ys = np.random.randint(0, h, n_salt)
    xs = np.random.randint(0, w, n_salt)
    noisy[ys, xs] = 255

    ys = np.random.randint(0, h, n_pepper)
    xs = np.random.randint(0, w, n_pepper)
    noisy[ys, xs] = 0

    return noisy


def blur_smoothing(img_gray, ksize=5):
    """1. Blur / Smoothing Filter -> Gaussian Filter."""
    k = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(img_gray, (k, k), 0)


def sharpening(img_gray, amount=1.5, radius=5):
    """2. Sharpening Filter -> Unsharp Masking.

    hasil = original + amount * (original - blur(original))
    """
    blurred = cv2.GaussianBlur(img_gray, (radius, radius), 0)
    sharpened = cv2.addWeighted(img_gray, 1 + amount, blurred, -amount, 0)
    return sharpened


def edge_detection(img_gray, t1=50, t2=150):
    """3. Edge Detection -> Canny."""
    return cv2.Canny(img_gray, t1, t2)


def restore_denoise(img_gray, ksize=5):
    """4. Restorasi / Denoising -> Median Filter (efektif utk Salt-and-Pepper)."""
    k = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.medianBlur(img_gray, k)


def morphology_op(binary_img, op="opening", ksize=5, iterations=1):
    """5. Operasi Morfologi -> Erosi, Dilasi, Opening, Closing."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if op == "erosion":
        return cv2.erode(binary_img, kernel, iterations=iterations)
    if op == "dilation":
        return cv2.dilate(binary_img, kernel, iterations=iterations)
    if op == "opening":
        return cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, kernel, iterations=iterations)
    if op == "closing":
        return cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    raise ValueError(f"Operasi morfologi tidak dikenali: {op}")


PREPROCESS_TECHNIQUES = {
    "Blur / Smoothing (Gaussian)": blur_smoothing,
    "Sharpening (Unsharp Masking)": sharpening,
    "Edge Detection (Canny)": edge_detection,
    "Restorasi / Denoising (Median)": restore_denoise,
}
# Operasi Morfologi ditangani terpisah karena butuh input biner.


# =====================================================================
# LAPISAN 2 - SEGMENTASI & REPRESENTASI/DESKRIPSI CITRA
# Metode segmentasi : Thresholding (Otsu, otomatis & cocok untuk objek
#                      dengan latar belakang polos seperti dataset bentuk
#                      geometris).
# =====================================================================

def segment_threshold(img_gray, use_morph_cleanup=True):
    """Segmentasi biner memakai Otsu Thresholding.

    Objek diasumsikan lebih gelap dari latar (latar putih polos), sehingga
    memakai THRESH_BINARY_INV. Diikuti operasi morfologi Closing lalu
    Opening untuk membersihkan hasil (mengisi lubang kecil & menghapus
    bintik noise).
    """
    _, binary = cv2.threshold(
        img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    if use_morph_cleanup:
        binary = morphology_op(binary, op="closing", ksize=5)
        binary = morphology_op(binary, op="opening", ksize=3)

    return binary


def find_main_contour(binary_img):
    """Mengambil kontur terbesar (objek utama) dari citra biner."""
    contours, _ = cv2.findContours(
        binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def extract_features(binary_img):
    """Ekstraksi fitur bentuk (shape feature) dari hasil segmentasi.

    Fitur yang diekstrak:
        - area        : luas kontur
        - perimeter   : keliling kontur
        - circularity : 4*pi*area / perimeter^2  (1.0 = lingkaran sempurna)
        - vertices    : jumlah titik sudut hasil approxPolyDP
        - aspect_ratio : rasio lebar/tinggi bounding box
        - solidity    : area / area convex hull (mendeteksi bentuk cekung
                         seperti bintang)

    Return None jika tidak ada objek terdeteksi.
    """
    contour = find_main_contour(binary_img)
    if contour is None or cv2.contourArea(contour) < 50:
        return None

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    circularity = 0.0
    if perimeter > 0:
        circularity = (4 * np.pi * area) / (perimeter ** 2)

    epsilon = 0.02 * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, True)
    vertices = len(approx)

    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = w / float(h) if h > 0 else 0.0

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0.0

    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": round(circularity, 3),
        "vertices": vertices,
        "aspect_ratio": round(aspect_ratio, 3),
        "solidity": round(solidity, 3),
        "contour": contour,
        "bbox": (x, y, w, h),
    }


# =====================================================================
# LAPISAN 3 - PENGENALAN POLA (Menu Utama)
# Teknik : Rule-based menggunakan rentang nilai fitur (circularity,
#          jumlah sudut, dan solidity).
#
# Logika :
#   - solidity rendah (<0.85)  -> bentuk cekung -> BINTANG
#   - circularity tinggi (>0.80) & vertices banyak -> LINGKARAN
#   - vertices == 3            -> SEGITIGA
#   - vertices == 4 & aspect_ratio mendekati 1 -> PERSEGI
#   - selain itu -> TIDAK DIKENALI
# =====================================================================

CLASSES = ["Lingkaran", "Persegi", "Segitiga", "Bintang"]


def classify_shape(features):
    """Klasifikasi rule-based berbasis rentang nilai fitur bentuk."""
    if features is None:
        return "Tidak ada objek", {}

    circularity = features["circularity"]
    vertices = features["vertices"]
    aspect_ratio = features["aspect_ratio"]
    solidity = features["solidity"]

    reason = (
        f"vertices={vertices}, circularity={circularity}, "
        f"aspect_ratio={aspect_ratio}, solidity={solidity}"
    )

    # Bintang: kontur cekung -> convex hull jauh lebih besar dari area asli
    if solidity < 0.85:
        return "Bintang", {"alasan": reason, "aturan": "solidity < 0.85"}

    # Lingkaran: sangat mendekati bentuk bulat sempurna
    if circularity > 0.80:
        return "Lingkaran", {"alasan": reason, "aturan": "circularity > 0.80"}

    # Segitiga: tepat 3 sudut
    if vertices == 3:
        return "Segitiga", {"alasan": reason, "aturan": "vertices == 3"}

    # Persegi: 4 sudut dengan sisi hampir sama panjang
    if vertices == 4 and 0.80 <= aspect_ratio <= 1.25:
        return "Persegi", {"alasan": reason, "aturan": "vertices == 4 & aspect_ratio ~ 1"}

    return "Tidak Dikenali", {"alasan": reason, "aturan": "-"}


# =====================================================================
# PIPELINE LENGKAP (dipakai untuk mode batch / pengujian akurasi)
# =====================================================================

def run_full_pipeline(img_bgr):
    """Menjalankan seluruh pipeline: praproses -> segmentasi -> fitur -> klasifikasi.

    Return dict berisi citra tiap tahap + hasil fitur & klasifikasi,
    supaya bisa ditampilkan di GUI maupun dipakai untuk pengujian batch.
    """
    gray = to_gray(img_bgr)

    denoised = restore_denoise(gray, ksize=3)
    blurred = blur_smoothing(denoised, ksize=5)
    sharpened = sharpening(blurred, amount=1.2)

    binary = segment_threshold(sharpened)
    features = extract_features(binary)
    label, detail = classify_shape(features)

    return {
        "gray": gray,
        "denoised": denoised,
        "blurred": blurred,
        "sharpened": sharpened,
        "edges": edge_detection(sharpened),
        "binary": binary,
        "features": features,
        "label": label,
        "detail": detail,
    }
