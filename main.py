# ===============================
# 2. Import library
# ===============================
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from PIL import Image
import matplotlib.pyplot as plt
import pytesseract
from pdf2image import convert_from_path
import re
import os
import sys
import time
from datetime import datetime

# 👇 Tambahkan baris ini di bawah import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\tesseract-ocr-w64-setup-5.5.0.20241111.exe"

# ===============================
# 3. Jalankan model Faster R-CNN
# ===============================
print("🔹 Memuat model Faster R-CNN...")
model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.eval()
print("✅ Model berhasil dimuat!\n")

# ===============================
# 4. Input PDF lokal & konversi menjadi gambar
# ===============================
pdf_path = input("Masukkan path file PDF (contoh: dokumen.pdf): ").strip()

if not os.path.exists(pdf_path):
    print(f"❌ File '{pdf_path}' tidak ditemukan.")
    sys.exit(1)

print("\n📄 Mengonversi PDF menjadi gambar (maks. 5 halaman)...")
pages = convert_from_path(pdf_path, dpi=300, first_page=1, last_page=5)
print(f"✅ Jumlah halaman yang diproses: {len(pages)}\n")

# ===============================
# 5–6. Loop per halaman: deteksi Faster R-CNN + OCR
# ===============================
all_text = ""

def correct_orientation(img):
    """Deteksi dan perbaiki rotasi teks sebelum OCR"""
    try:
        osd = pytesseract.image_to_osd(img)
        rotation = int(re.search(r'Rotate: (\d+)', osd).group(1))
        if rotation != 0:
            img = img.rotate(-rotation, expand=True)
    except Exception:
        pass
    return img

def ocr_with_rotation_variants(img):
    """Coba OCR dengan beberapa rotasi (0°, 90°, 180°, 270°) dan ambil hasil terbaik"""
    rotations = [0, 90, 180, 270]
    best_text = ""
    for angle in rotations:
        rotated = img.rotate(angle, expand=True)
        text = pytesseract.image_to_string(rotated)
        text = ' '.join(text.split())
        if len(text) > len(best_text):
            best_text = text
    return best_text


print("🔍 Memulai ekstraksi teks halaman demi halaman...\n")

# ⏱️ Catat waktu mulai
start_time = time.time()

for page_num, image in enumerate(pages, start=1):
    print(f"➡️  Memproses halaman {page_num}...")
    image = image.convert("RGB")
    image_tensor = F.to_tensor(image)

    with torch.no_grad():
        outputs = model([image_tensor])

    boxes = outputs[0]['boxes']
    scores = outputs[0]['scores']
    detected = any(score > 0.8 for score in scores)

    if detected:
        print(f"   ✅ Objek terdeteksi, melakukan OCR pada {sum(score > 0.8 for score in scores)} area...")
        for i, (box, score) in enumerate(zip(boxes, scores)):
            if score > 0.8:
                x1, y1, x2, y2 = map(int, box)
                cropped = image.crop((x1, y1, x2, y2))
                cropped = correct_orientation(cropped)
                text = ocr_with_rotation_variants(cropped)
                all_text += text + "\n"
    else:
        print("   ⚠️ Tidak ada deteksi signifikan, OCR seluruh halaman...")
        image = correct_orientation(image)
        text = ocr_with_rotation_variants(image)
        all_text += text + "\n"

# ⏱️ Catat waktu selesai
end_time = time.time()
duration = end_time - start_time

print("\n📝 Ekstraksi selesai!\n")

# ===============================
# 7. Simpan ke file .TXT
# ===============================
output_file = "ekstraksi_teks_ADJI.txt"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(all_text)

print(f"✅ Teks berhasil disimpan ke file: {output_file}")

# ===============================
# 8. Tampilkan hasil di terminal + durasi
# ===============================
print("\n===== HASIL EKSTRAKSI TEKS =====\n")
print(all_text)

# Format waktu mulai & selesai
start_clock = datetime.fromtimestamp(start_time).strftime("%H:%M:%S")
end_clock = datetime.fromtimestamp(end_time).strftime("%H:%M:%S")

minutes = int(duration // 60)
seconds = int(duration % 60)

print(f"\n🕒 Waktu mulai   : {start_clock}")
print(f"🕓 Waktu selesai : {end_clock}")
print(f"⏱️ Durasi proses : {minutes} menit {seconds} detik")
