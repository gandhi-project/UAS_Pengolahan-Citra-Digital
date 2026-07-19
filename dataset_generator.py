import os
import cv2
import numpy as np

IMG_SIZE = 300
N_PER_CLASS = 12
OUT_DIR = "dataset"

rng = np.random.default_rng(42)


def blank_canvas():
    """Latar belakang polos (nyaris putih, dengan sedikit variasi warna
    supaya tidak terlalu 'sempurna')."""
    base = rng.integers(235, 250)
    canvas = np.full((IMG_SIZE, IMG_SIZE, 3), base, dtype=np.uint8)
    return canvas


def random_object_color():
    # Warna objek gelap acak (supaya kontras jelas terhadap latar terang)
    return tuple(int(v) for v in rng.integers(20, 90, size=3))


def rotate_image(img, angle):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    border_val = tuple(int(v) for v in img[0, 0])
    return cv2.warpAffine(img, m, (w, h), borderValue=border_val)


def draw_circle(canvas):
    color = random_object_color()
    r = rng.integers(60, 110)
    cx = rng.integers(IMG_SIZE // 2 - 30, IMG_SIZE // 2 + 30)
    cy = rng.integers(IMG_SIZE // 2 - 30, IMG_SIZE // 2 + 30)
    cv2.circle(canvas, (int(cx), int(cy)), int(r), color, -1, lineType=cv2.LINE_AA)
    return canvas


def draw_square(canvas):
    color = random_object_color()
    side = rng.integers(110, 180)
    cx = IMG_SIZE // 2
    cy = IMG_SIZE // 2
    x1, y1 = cx - side // 2, cy - side // 2
    x2, y2 = cx + side // 2, cy + side // 2
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
    angle = rng.integers(0, 45)
    return rotate_image(canvas, int(angle))


def draw_triangle(canvas):
    color = random_object_color()
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    size = rng.integers(90, 140)
    pts = np.array([
        [cx, cy - size],
        [cx - size, cy + size * 0.75],
        [cx + size, cy + size * 0.75],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], color, lineType=cv2.LINE_AA)
    angle = rng.integers(0, 360)
    return rotate_image(canvas, int(angle))


def draw_star(canvas, points=5):
    color = random_object_color()
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    r_outer = rng.integers(90, 130)
    r_inner = r_outer * 0.42

    pts = []
    for i in range(points * 2):
        angle = i * np.pi / points - np.pi / 2
        r = r_outer if i % 2 == 0 else r_inner
        x = cx + r * np.cos(angle)
        y = cy + r * np.sin(angle)
        pts.append([x, y])
    pts = np.array(pts, dtype=np.int32)
    cv2.fillPoly(canvas, [pts], color, lineType=cv2.LINE_AA)
    angle = rng.integers(0, 360)
    return rotate_image(canvas, int(angle))


def add_light_noise(canvas):
    noise = rng.normal(0, 4, canvas.shape).astype(np.int16)
    noisy = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy


GENERATORS = {
    "Lingkaran": draw_circle,
    "Persegi": draw_square,
    "Segitiga": draw_triangle,
    "Bintang": draw_star,
}


def generate_dataset():
    os.makedirs(OUT_DIR, exist_ok=True)

    for class_name, gen_fn in GENERATORS.items():
        class_dir = os.path.join(OUT_DIR, class_name)
        os.makedirs(class_dir, exist_ok=True)

        for i in range(1, N_PER_CLASS + 1):
            canvas = blank_canvas()
            img = gen_fn(canvas)
            img = add_light_noise(img)

            filename = f"{class_name.lower()}_{i:02d}.png"
            filepath = os.path.join(class_dir, filename)
            cv2.imwrite(filepath, img)

        print(f"[OK] {N_PER_CLASS} citra kelas '{class_name}' dibuat di {class_dir}")

    print(f"\nSelesai. Dataset tersimpan di folder '{OUT_DIR}/'.")


if __name__ == "__main__":
    generate_dataset()
