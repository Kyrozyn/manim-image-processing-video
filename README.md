# Bagaimana Komputer Melihat Sebuah Gambar (Image Processing)

Video edukasi animasi **1080p 60fps** (~83 detik) yang dibuat secara prosedural menggunakan **Manim Community Edition (`manim`)**, **OpenCV (`cv2`)**, dan **NumPy** — tanpa aset eksternal dan tanpa ketergantungan LaTeX.

Hasil video siap tonton tersedia di [`output/image_processing_1080p60.mp4`](output/image_processing_1080p60.mp4).

## Alur Storyboard (5 Babak)
1. **Babak 1 — Persepsi Manusia vs Komputer (`0:00 – 0:15`):** Membandingkan tampilan visual apel `16×16` dengan representasi matriks angka di komputer.
2. **Babak 2 — Zoom ke Piksel & Grayscale (`0:15 – 0:30`):** *Camera zoom* ke area `6×6` piksel beserta nilai intensitas cahaya `0` (hitam pekat) hingga `255` (putih terang).
3. **Babak 3 — Dekonstruksi Warna RGB (`0:30 – 0:50`):** Memecah gambar berwarna menjadi 3 channel terpisah (**R**, **G**, **B**), menyorot satu piksel `[235, 64, 52]`, lalu menggabungkannya kembali.
4. **Babak 4 — Konvolusi & Deteksi Tepi (`0:50 – 1:11`):** Animasi *sliding window* kernel Sobel `3×3` dengan perhitungan *dot product* visual hingga menghasilkan *edge map*.
5. **Babak 5 — Kesimpulan (`1:11 – 1:23`):** Alur ringkas `Gambar Asli` → `Matriks Angka (RGB)` → `Filter / Konvolusi` → `Deteksi Fitur / AI`.

## Instalasi

### Ubuntu / Debian
```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libcairo2-dev libpango1.0-dev pkg-config python3-dev
pip install -r requirements.txt
```

### macOS (Homebrew)
```bash
brew install py3cairo ffmpeg pango pkg-config
pip install -r requirements.txt
```

### Windows
```powershell
winget install Gyan.FFmpeg
pip install -r requirements.txt
```

## Cara Render

```bash
# Video penuh 1080p 60fps
manim -pqh image_processing_video.py MainScene

# Preview cepat 480p 15fps
manim -pql image_processing_video.py MainScene

# Render babak tertentu secara terpisah
manim -pqh image_processing_video.py Act1Perception
manim -pqh image_processing_video.py Act2GrayscaleZoom
manim -pqh image_processing_video.py Act3RGBDeconstruction
manim -pqh image_processing_video.py Act4ConvolutionEdge
manim -pqh image_processing_video.py Act5Conclusion
```

## Menambahkan Narasi (Open-Source Piper TTS) & Musik Latar

Video di [`output/image_processing_1080p60.mp4`](output/image_processing_1080p60.mp4) sudah dilengkapi narasi Bahasa Indonesia menggunakan **Piper TTS** (`id_ID-news_tts-medium`, 100% open-source & lokal) serta musik latar ambient stereo prosedural (NumPy + SciPy) dengan *automatic sidechain ducking*.

Untuk meregenerasi audio:
```bash
# Unduh model suara Bahasa Indonesia (open-source)
python3 -m piper.download_voices --download-dir ./piper_models id_ID-news_tts-medium

# Sintesis narasi + musik ambient & gabungkan ke MP4
python3 add_audio.py
```

## Naskah Narasi (*Voice-Over Script*)

- **Babak 1 (`0:00 – 0:15`):** "Saat kita melihat gambar ini, otak kita langsung mengenali sebuah apel merah. Namun komputer tidak melihat warna maupun bentuk seperti manusia. Bagi komputer, sebuah gambar hanyalah kumpulan angka yang tersusun rapi di dalam matriks."
- **Babak 2 (`0:15 – 0:30`):** "Jika kita perbesar ke area kecil 6 kali 6 piksel, setiap kotak menyimpan satu nilai intensitas cahaya. Angka 0 berarti hitam pekat, 255 berarti putih paling terang, dan angka di antaranya membentuk gradasi abu-abu."
- **Babak 3 (`0:30 – 0:50`):** "Lalu bagaimana dengan gambar berwarna? Komputer memecahnya menjadi tiga lapisan matriks terpisah: channel Red, Green, dan Blue. Perhatikan satu piksel ini: gabungan nilai merah 235, hijau 64, dan biru 52 menghasilkan warna merah apel yang spesifik. Ketika ketiga channel digabung kembali, terbentuklah gambar berwarna utuh."
- **Babak 4 (`0:50 – 1:11`):** "Untuk memahami bentuk objek, komputer menggunakan operasi konvolusi dengan sebuah filter atau kernel 3 kali 3, seperti Sobel. Kernel ini digeser ke seluruh gambar sambil mengalikan setiap piksel yang dilewatinya. Di area datar hasilnya nol atau gelap, tetapi saat melewati batas objek, nilainya melonjak terang—menghasilkan peta tepi atau edge map."
- **Babak 5 (`1:11 – 1:23`):** "Singkatnya, komputer mengubah gambar asli menjadi matriks angka RGB, mengekstrak polanya lewat filter konvolusi, lalu memanfaatkannya untuk deteksi fitur dan kecerdasan buatan. Dari piksel sederhana hingga AI, semuanya berawal dari matematika matriks."
