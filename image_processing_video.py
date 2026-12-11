"""
Video Edukasi Animasi: "Bagaimana Komputer Melihat Sebuah Gambar (Image Processing)"
====================================================================================
Dibuat dengan Manim Community Edition (manim), OpenCV (cv2), dan NumPy.
Target output: 1080p, 60fps, durasi ± 75-90 detik.

Cara render video lengkap (1080p 60fps):
    manim -pqh image_processing_video.py MainScene

Cara render preview cepat (480p 15fps):
    manim -pql image_processing_video.py MainScene

Cara render per babak secara terpisah:
    manim -pqh image_processing_video.py Act1Perception
    manim -pqh image_processing_video.py Act2GrayscaleZoom
    manim -pqh image_processing_video.py Act3RGBDeconstruction
    manim -pqh image_processing_video.py Act4ConvolutionEdge
    manim -pqh image_processing_video.py Act5Conclusion
"""

from __future__ import annotations

import cv2
import numpy as np
from manim import (
    BOLD,
    DOWN,
    LEFT,
    NORMAL,
    ORIGIN,
    RESAMPLING_ALGORITHMS,
    RIGHT,
    UP,
    Arrow,
    Create,
    FadeIn,
    FadeOut,
    GrowArrow,
    ImageMobject,
    Indicate,
    LaggedStart,
    Line,
    MovingCameraScene,
    ReplacementTransform,
    Restore,
    RoundedRectangle,
    Square,
    SurroundingRectangle,
    Text,
    Transform,
    VGroup,
    Write,
    config,
    rgb_to_color,
)

# ==============================================================================
# KONFIGURASI GLOBAL & PALET WARNA (DARK MODE MODERN)
# ==============================================================================
BG_COLOR = "#0F172A"       # Slate 900 - Latar belakang utama
CARD_BG = "#1E293B"        # Slate 800 - Kartu / panel
BORDER_COLOR = "#334155"   # Slate 700 - Garis tepi halus
TEXT_PRIMARY = "#F8FAFC"   # Slate 50  - Teks utama
TEXT_MUTED = "#94A3B8"     # Slate 400 - Teks sekunder

CYAN = "#22D3EE"           # Aksen primer
EMERALD = "#34D399"        # Aksen sekunder / positif
AMBER = "#FBBF24"          # Sorotan / highlight
CORAL = "#FB7185"          # Aksen kontras / AI

RED_CH = "#EF4444"         # Channel Merah
GREEN_CH = "#22C55E"       # Channel Hijau
BLUE_CH = "#3B82F6"        # Channel Biru

# Default konfigurasi Manim (1080p 60fps saat dirender dengan -qh)
config.background_color = BG_COLOR


# ==============================================================================
# GENERATOR GAMBAR PROSEDURAL (NUMPY + OPENCV)
# ==============================================================================
def generate_apple_rgb(size: int = 16) -> np.ndarray:
    """
    Menghasilkan gambar apel berwarna secara prosedural menggunakan OpenCV & NumPy
    tanpa membutuhkan aset gambar eksternal.

    Menggambar di kanvas resolusi tinggi (160x160) lalu menurunkannya ke `size x size`
    dengan interpolasi INTER_AREA agar bentuk siluet tetap tajam sekaligus memiliki
    gradasi intensitas yang alami.
    """
    hi_res = 160
    canvas = np.zeros((hi_res, hi_res, 3), dtype=np.uint8)

    # Warna dalam format RGB (karena Manim & konvensi kita menggunakan RGB)
    apple_red = (235, 64, 52)      # Merah koral khas apel
    apple_dark = (185, 38, 34)     # Bayangan sisi kanan bawah apel
    stem_brown = (180, 120, 60)    # Tangkai coklat hangat
    leaf_green = (52, 211, 153)    # Daun hijau zamrud
    highlight_col = (248, 250, 255)  # Kilau cahaya putih kebiruan

    # 1. Badan apel (dua elips sedikit tumpang tindih membentuk lekukan apel)
    cv2.ellipse(canvas, (64, 96), (38, 44), 0, 0, 360, apple_red, -1)
    cv2.ellipse(canvas, (96, 96), (38, 44), 0, 0, 360, apple_red, -1)

    # Bayangan lembut di sisi kanan bawah untuk dimensi visual
    cv2.ellipse(canvas, (104, 108), (24, 30), 15, 0, 360, apple_dark, -1)

    # Lekukan kecil di bagian atas apel
    cv2.circle(canvas, (80, 48), 11, (0, 0, 0), -1)

    # 2. Tangkai apel
    cv2.line(canvas, (80, 56), (84, 24), stem_brown, thickness=9, lineType=cv2.LINE_AA)

    # 3. Daun hijau di sebelah kanan tangkai
    cv2.ellipse(canvas, (106, 36), (22, 11), -28, 0, 360, leaf_green, -1)

    # 4. Kilau cahaya (specular highlight) di kiri atas badan apel
    cv2.ellipse(canvas, (54, 78), (11, 16), 20, 0, 360, highlight_col, -1)

    # Downsample ke ukuran target (misal 16x16 atau 8x8)
    resized = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)

    # Pastikan piksel latar belakang yang sangat gelap benar-benar 0
    dark_mask = resized.max(axis=2) < 12
    resized[dark_mask] = 0

    # Kalibrasi piksel kunci agar nilai demonstrasi (0, 255, dan [235, 64, 52]) presisi
    if size == 16:
        resized[0, 0] = [0, 0, 0]           # Hitam pekat (0)
        resized[7, 5] = [255, 255, 255]     # Putih terang (255)
        resized[10, 6] = [235, 64, 52]      # Merah apel khas
    elif size == 8:
        resized[0, 0] = [0, 0, 0]
        resized[3, 2] = [255, 255, 255]
        resized[4, 2] = [235, 64, 52]       # Piksel sorotan untuk Babak 3

    return resized


def rgb_to_grayscale(rgb_img: np.ndarray) -> np.ndarray:
    """Konversi gambar RGB (H, W, 3) ke Grayscale (H, W) menggunakan OpenCV."""
    return cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)


def compute_sobel_x_patch(patch: np.ndarray, kernel: np.ndarray) -> tuple[int, int]:
    """
    Menghitung dot product 3x3 antara patch gambar dan kernel.
    Mengembalikan (nilai_mentah, nilai_absolut_terklip_0_255).
    """
    raw_val = int(np.sum(patch.astype(np.int32) * kernel.astype(np.int32)))
    clamped = int(np.clip(abs(raw_val), 0, 255))
    return raw_val, clamped


# ==============================================================================
# KOMPONEN VISUAL REUSABLE (MANIM HELPERS)
# ==============================================================================
def make_header(act_badge: str, title: str, accent: str = CYAN) -> VGroup:
    """Membuat header babak di bagian atas layar dengan gaya modern & bersih."""
    badge_text = Text(act_badge, font_size=18, weight=BOLD, color=BG_COLOR)
    badge_bg = RoundedRectangle(
        corner_radius=0.12,
        width=badge_text.width + 0.36,
        height=badge_text.height + 0.18,
        fill_color=accent,
        fill_opacity=1.0,
        stroke_width=0,
    )
    badge = VGroup(badge_bg, badge_text)

    title_text = Text(title, font_size=28, weight=BOLD, color=TEXT_PRIMARY)
    row = VGroup(badge, title_text).arrange(RIGHT, buff=0.28)
    underline = Line(
        LEFT * 6.2,
        RIGHT * 6.2,
        stroke_width=1.5,
        color=BORDER_COLOR,
    ).next_to(row, DOWN, buff=0.16)

    header = VGroup(row, underline)
    header.to_edge(UP, buff=0.28)
    return header


def make_pixel_grid(
    matrix: np.ndarray,
    cell_size: float = 0.28,
    mode: str = "gray",
    show_numbers: bool = True,
    font_size: float | None = None,
    stroke_color: str = "#334155",
    stroke_width: float = 0.8,
) -> tuple[VGroup, list[list[VGroup]]]:
    """
    Membangun grid piksel 2D dari matriks NumPy.

    Parameter `mode`:
      - "gray": matriks 2D (H, W), warna abu-abu
      - "edge": matriks 2D (H, W), warna cyan bercahaya di atas gelap
      - "red" / "green" / "blue": matriks 2D (H, W), warna channel RGB masing-masing
      - "rgb": matriks 3D (H, W, 3), warna RGB asli
    """
    rows, cols = matrix.shape[:2]
    if font_size is None:
        font_size = max(7.0, cell_size * 34.0)

    grid_group = VGroup()
    cells_2d: list[list[VGroup]] = []

    for r in range(rows):
        row_cells: list[VGroup] = []
        for c in range(cols):
            if mode == "rgb":
                rv, gv, bv = [int(v) for v in matrix[r, c]]
                fill_col = rgb_to_color([rv / 255.0, gv / 255.0, bv / 255.0])
                lum = 0.299 * rv + 0.587 * gv + 0.114 * bv
                val_str = ""
            else:
                val = int(matrix[r, c])
                val_str = str(val)
                norm = val / 255.0
                if mode == "gray":
                    fill_col = rgb_to_color([norm, norm, norm])
                    lum = val
                elif mode == "red":
                    fill_col = rgb_to_color([norm, 0.04 * norm, 0.04 * norm])
                    lum = 0.35 * val
                elif mode == "green":
                    fill_col = rgb_to_color([0.04 * norm, norm, 0.08 * norm])
                    lum = 0.65 * val
                elif mode == "blue":
                    fill_col = rgb_to_color([0.04 * norm, 0.12 * norm, norm])
                    lum = 0.28 * val
                elif mode == "edge":
                    # Gradien gelap ke Cyan terang untuk peta tepi
                    fill_col = rgb_to_color([0.06 + 0.08 * norm, 0.09 + 0.74 * norm, 0.16 + 0.78 * norm])
                    lum = 0.75 * val
                else:
                    fill_col = rgb_to_color([norm, norm, norm])
                    lum = val

            sq = Square(
                side_length=cell_size,
                fill_color=fill_col,
                fill_opacity=1.0,
                stroke_color=stroke_color,
                stroke_width=stroke_width,
            )
            sq.move_to(np.array([c * cell_size, -r * cell_size, 0.0]))

            cell = VGroup(sq)
            if show_numbers and mode != "rgb":
                txt_col = "#0F172A" if lum > 145 else "#F8FAFC"
                num = Text(val_str, font_size=font_size, color=txt_col)
                num.move_to(sq.get_center())
                cell.add(num)

            row_cells.append(cell)
            grid_group.add(cell)
        cells_2d.append(row_cells)

    grid_group.move_to(ORIGIN)
    return grid_group, cells_2d


def make_grayscale_legend(height: float = 4.2, width: float = 0.42) -> VGroup:
    """Membuat legenda batang gradien intensitas Grayscale 0 (Hitam) s.d. 255 (Putih)."""
    steps = 16
    seg_h = height / steps
    bars = VGroup()
    for i in range(steps):
        intensity = i / (steps - 1)
        rect = RoundedRectangle(
            corner_radius=0.0,
            width=width,
            height=seg_h + 0.005,
            fill_color=rgb_to_color([intensity, intensity, intensity]),
            fill_opacity=1.0,
            stroke_width=0,
        )
        bars.add(rect)
    bars.arrange(UP, buff=0.0)

    border = RoundedRectangle(
        corner_radius=0.06,
        width=width + 0.04,
        height=height + 0.04,
        stroke_color=BORDER_COLOR,
        stroke_width=1.5,
        fill_opacity=0.0,
    ).move_to(bars.get_center())

    lbl_top = Text("255  Putih Terang", font_size=16, color=TEXT_PRIMARY).next_to(
        border, RIGHT, buff=0.18, aligned_edge=UP
    )
    lbl_mid = Text("128  Abu-abu", font_size=16, color=TEXT_MUTED).next_to(
        border, RIGHT, buff=0.18
    )
    lbl_bot = Text("0    Hitam Pekat", font_size=16, color=TEXT_MUTED).next_to(
        border, RIGHT, buff=0.18, aligned_edge=DOWN
    )
    title = Text("Intensitas Cahaya", font_size=18, weight=BOLD, color=CYAN).next_to(
        border, UP, buff=0.22
    )

    return VGroup(bars, border, lbl_top, lbl_mid, lbl_bot, title)


def make_channel_card(
    channel_2d: np.ndarray,
    label: str,
    mode: str,
    accent: str,
    cell_size: float = 0.33,
) -> tuple[VGroup, list[list[VGroup]]]:
    """Membungkus matriks satu channel (R, G, atau B) dalam kartu bergaya 2.5D."""
    grid, cells_2d = make_pixel_grid(
        channel_2d,
        cell_size=cell_size,
        mode=mode,
        show_numbers=True,
        font_size=9.5,
        stroke_color="#1E293B",
        stroke_width=0.7,
    )

    pad = 0.22
    card_w = grid.width + pad * 2
    card_h = grid.height + 0.85

    # Bayangan offset ringan untuk kesan lapisan (layer depth)
    shadow = RoundedRectangle(
        corner_radius=0.16,
        width=card_w,
        height=card_h,
        fill_color="#020617",
        fill_opacity=0.65,
        stroke_width=0,
    ).shift(RIGHT * 0.10 + DOWN * 0.10)

    bg = RoundedRectangle(
        corner_radius=0.16,
        width=card_w,
        height=card_h,
        fill_color=CARD_BG,
        fill_opacity=0.95,
        stroke_color=accent,
        stroke_width=2.0,
    )

    title = Text(label, font_size=20, weight=BOLD, color=accent)
    title.move_to(bg.get_top() + DOWN * 0.30)
    grid.move_to(bg.get_center() + DOWN * 0.22)

    card = VGroup(shadow, bg, title, grid)
    return card, cells_2d


# ==============================================================================
# BASE SCENE DENGAN 5 BABAK MODULAR
# ==============================================================================
class ImageProcessingBase(MovingCameraScene):
    """
    Kelas dasar yang berisi 5 babak animasi terpisah.
    Dapat dipanggil sekaligus melalui `MainScene` atau dirender satu per satu.
    """

    def setup(self) -> None:
        super().setup()
        self.camera.background_color = BG_COLOR
        # Pre-generate data gambar prosedural sekali saja
        self.apple_16_rgb = generate_apple_rgb(size=16)
        self.apple_16_gray = rgb_to_grayscale(self.apple_16_rgb)
        self.apple_8_rgb = generate_apple_rgb(size=8)
        self.apple_8_gray = rgb_to_grayscale(self.apple_8_rgb)

    # --------------------------------------------------------------------------
    # BABAK 1: PERSEPSI MANUSIA VS KOMPUTER (0:00 - 0:15)
    # --------------------------------------------------------------------------
    def play_act_1(self) -> None:
        header = make_header("BABAK 1", "Persepsi Manusia vs Komputer", accent=CYAN)
        self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.8)

        # Sisi Kiri: Gambar utuh ("Yang Manusia Lihat")
        img_mob = ImageMobject(self.apple_16_rgb)
        img_mob.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        img_mob.scale_to_fit_width(3.6)
        img_mob.move_to(LEFT * 3.7 + UP * 0.15)

        left_frame = RoundedRectangle(
            corner_radius=0.16,
            width=3.95,
            height=3.95,
            fill_color=CARD_BG,
            fill_opacity=0.6,
            stroke_color=CYAN,
            stroke_width=2.2,
        ).move_to(img_mob.get_center())

        left_label = Text("Yang Manusia Lihat", font_size=22, weight=BOLD, color=CYAN)
        left_label.next_to(left_frame, DOWN, buff=0.22)

        self.play(FadeIn(left_frame), FadeIn(img_mob, scale=0.9), Write(left_label), run_time=1.4)
        self.wait(1.6)

        # Panah transisi di tengah
        arrow = Arrow(
            start=LEFT * 1.45 + UP * 0.15,
            end=RIGHT * 1.45 + UP * 0.15,
            color=AMBER,
            stroke_width=5,
            max_tip_length_to_length_ratio=0.18,
        )
        arrow_lbl = Text("Representasi Digital", font_size=16, color=AMBER).next_to(
            arrow, UP, buff=0.14
        )
        self.play(GrowArrow(arrow), FadeIn(arrow_lbl, shift=UP * 0.1), run_time=1.0)

        # Sisi Kanan: Matriks angka 16x16 ("Yang Komputer Lihat")
        grid_16, _ = make_pixel_grid(
            self.apple_16_gray,
            cell_size=0.225,
            mode="gray",
            show_numbers=True,
            font_size=6.8,
            stroke_color="#334155",
            stroke_width=0.5,
        )
        grid_16.move_to(RIGHT * 3.7 + UP * 0.15)

        right_frame = RoundedRectangle(
            corner_radius=0.16,
            width=3.95,
            height=3.95,
            fill_color=CARD_BG,
            fill_opacity=0.6,
            stroke_color=EMERALD,
            stroke_width=2.2,
        ).move_to(grid_16.get_center())

        right_label = Text("Yang Komputer Lihat", font_size=22, weight=BOLD, color=EMERALD)
        right_label.next_to(right_frame, DOWN, buff=0.22)

        self.play(
            FadeIn(right_frame),
            FadeIn(grid_16, lag_ratio=0.002),
            Write(right_label),
            run_time=1.8,
        )
        self.wait(2.2)

        # Teks penjelas singkat di bawah
        caption_txt = Text(
            "Bagi komputer, gambar hanyalah kumpulan angka dalam matriks.",
            font_size=23,
            color=TEXT_PRIMARY,
        )
        caption_bg = RoundedRectangle(
            corner_radius=0.14,
            width=caption_txt.width + 0.7,
            height=caption_txt.height + 0.34,
            fill_color=CARD_BG,
            fill_opacity=0.95,
            stroke_color=BORDER_COLOR,
            stroke_width=1.5,
        )
        caption_group = VGroup(caption_bg, caption_txt).to_edge(DOWN, buff=0.35)

        self.play(FadeIn(caption_group, shift=UP * 0.2), run_time=1.0)
        self.wait(3.8)

        # Bersihkan layar menuju Babak 2
        self.play(
            FadeOut(header),
            FadeOut(left_frame),
            FadeOut(img_mob),
            FadeOut(left_label),
            FadeOut(arrow),
            FadeOut(arrow_lbl),
            FadeOut(right_frame),
            FadeOut(grid_16),
            FadeOut(right_label),
            FadeOut(caption_group),
            run_time=0.9,
        )

    # --------------------------------------------------------------------------
    # BABAK 2: ZOOM KE PIKSEL & GRAYSCALE (0:15 - 0:30)
    # --------------------------------------------------------------------------
    def play_act_2(self) -> None:
        header = make_header("BABAK 2", "Zoom ke Piksel & Intensitas Grayscale", accent=EMERALD)
        self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.7)

        # Matriks 16x16 di sisi kiri-tengah & legenda gradien di kanan
        grid_16, cells_16 = make_pixel_grid(
            self.apple_16_gray,
            cell_size=0.30,
            mode="gray",
            show_numbers=True,
            font_size=8.8,
            stroke_color="#475569",
            stroke_width=0.6,
        )
        grid_16.move_to(LEFT * 1.45 + DOWN * 0.15)

        legend = make_grayscale_legend(height=4.3, width=0.44)
        legend.move_to(RIGHT * 3.85 + DOWN * 0.15)

        self.play(FadeIn(grid_16, scale=0.95), FadeIn(legend, shift=LEFT * 0.2), run_time=1.2)
        self.wait(1.2)

        # Pilih area 6x6 piksel yang memuat latar hitam (0), tepi apel, badan apel, dan kilau (255)
        r_start, c_start = 4, 2
        sub_cells = VGroup(
            *[
                cells_16[r][c]
                for r in range(r_start, r_start + 6)
                for c in range(c_start, c_start + 6)
            ]
        )
        zoom_box = SurroundingRectangle(
            sub_cells,
            color=AMBER,
            stroke_width=3.0,
            buff=0.02,
        )
        zoom_tag = Text("Area 6×6 Piksel", font_size=16, weight=BOLD, color=AMBER).next_to(
            zoom_box, UP, buff=0.10
        )

        self.play(Create(zoom_box), FadeIn(zoom_tag), run_time=0.9)
        self.wait(1.0)

        # Simpan posisi kamera lalu lakukan camera zoom ke area 6x6
        self.camera.frame.save_state()
        target_center = sub_cells.get_center() + RIGHT * 0.92

        self.play(
            FadeOut(zoom_tag),
            self.camera.frame.animate.set_width(sub_cells.width * 2.85).move_to(target_center),
            run_time=1.8,
        )
        self.wait(1.0)

        # Sorot 3 piksel representatif: 0 (Hitam), Abu-abu sedang, 255 (Putih)
        dark_cell = cells_16[4][2]
        mid_cell = cells_16[9][6]
        bright_cell = cells_16[7][5]

        hl_dark = SurroundingRectangle(dark_cell, color=CYAN, stroke_width=2.8, buff=0.0)
        hl_mid = SurroundingRectangle(mid_cell, color=AMBER, stroke_width=2.8, buff=0.0)
        hl_bright = SurroundingRectangle(bright_cell, color=EMERALD, stroke_width=2.8, buff=0.0)

        val_dark = int(self.apple_16_gray[4, 2])
        val_mid = int(self.apple_16_gray[9, 6])
        val_bright = int(self.apple_16_gray[7, 5])

        info_lines = VGroup(
            Text(f"● {val_dark} = Hitam Pekat", font_size=8.5, weight=BOLD, color=CYAN),
            Text(f"● {val_mid} = Abu-abu Sedang", font_size=8.5, weight=BOLD, color=AMBER),
            Text(f"● {val_bright} = Putih Terang", font_size=8.5, weight=BOLD, color=EMERALD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)

        info_box = RoundedRectangle(
            corner_radius=0.08,
            width=info_lines.width + 0.28,
            height=info_lines.height + 0.24,
            fill_color=CARD_BG,
            fill_opacity=0.95,
            stroke_color=BORDER_COLOR,
            stroke_width=1.2,
        )
        info_panel = VGroup(info_box, info_lines)
        info_panel.next_to(zoom_box, RIGHT, buff=0.22)

        self.play(
            Create(hl_dark),
            Create(hl_mid),
            Create(hl_bright),
            FadeIn(info_panel, shift=LEFT * 0.1),
            run_time=1.3,
        )
        self.wait(3.2)

        # Zoom out kembali ke tampilan penuh lalu fade out
        self.play(
            FadeOut(hl_dark),
            FadeOut(hl_mid),
            FadeOut(hl_bright),
            FadeOut(info_panel),
            FadeOut(zoom_box),
            Restore(self.camera.frame),
            run_time=1.5,
        )
        self.play(FadeOut(header), FadeOut(grid_16), FadeOut(legend), run_time=0.8)

    # --------------------------------------------------------------------------
    # BABAK 3: DEKONSTRUKSI WARNA RGB (0:30 - 0:50)
    # --------------------------------------------------------------------------
    def play_act_3(self) -> None:
        header = make_header("BABAK 3", "Dekonstruksi Warna RGB (3 Channel Matriks)", accent=CORAL)
        self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.7)

        # Tampilkan gambar apel berwarna (8x8 agar angka tiap channel sangat jelas)
        rgb_grid, rgb_cells = make_pixel_grid(
            self.apple_8_rgb,
            cell_size=0.38,
            mode="rgb",
            show_numbers=False,
            stroke_color="#1E293B",
            stroke_width=0.9,
        )
        rgb_grid.move_to(UP * 0.25)

        rgb_frame = RoundedRectangle(
            corner_radius=0.16,
            width=rgb_grid.width + 0.36,
            height=rgb_grid.height + 0.36,
            fill_color=CARD_BG,
            fill_opacity=0.7,
            stroke_color=TEXT_PRIMARY,
            stroke_width=2.0,
        ).move_to(rgb_grid.get_center())

        rgb_lbl = Text("Gambar Berwarna (RGB)", font_size=22, weight=BOLD, color=TEXT_PRIMARY)
        rgb_lbl.next_to(rgb_frame, DOWN, buff=0.22)

        rgb_group = VGroup(rgb_frame, rgb_grid, rgb_lbl)
        self.play(FadeIn(rgb_group, scale=0.9), run_time=1.2)
        self.wait(1.5)

        # Ekstrak 3 channel warna: Red, Green, Blue
        r_ch = self.apple_8_rgb[:, :, 0]
        g_ch = self.apple_8_rgb[:, :, 1]
        b_ch = self.apple_8_rgb[:, :, 2]

        card_r, cells_r = make_channel_card(r_ch, "Channel Red (R)", "red", RED_CH, cell_size=0.33)
        card_g, cells_g = make_channel_card(g_ch, "Channel Green (G)", "green", GREEN_CH, cell_size=0.33)
        card_b, cells_b = make_channel_card(b_ch, "Channel Blue (B)", "blue", BLUE_CH, cell_size=0.33)

        card_r.move_to(LEFT * 4.35 + UP * 0.45)
        card_g.move_to(ORIGIN + UP * 0.45)
        card_b.move_to(RIGHT * 4.35 + UP * 0.45)

        # Animasi memecah 1 gambar menjadi 3 layer matriks terpisah
        rgb_copies = VGroup(rgb_group.copy(), rgb_group.copy(), rgb_group.copy())
        self.remove(rgb_group)
        self.play(
            ReplacementTransform(rgb_copies[0], card_r),
            ReplacementTransform(rgb_copies[1], card_g),
            ReplacementTransform(rgb_copies[2], card_b),
            run_time=1.8,
        )
        self.wait(2.0)

        # Sorot satu piksel spesifik (4, 2) yang bernilai [235, 64, 52]
        pr, pc = 4, 2
        rv, gv, bv = [int(v) for v in self.apple_8_rgb[pr, pc]]

        box_r = SurroundingRectangle(cells_r[pr][pc], color=AMBER, stroke_width=3.2, buff=0.01)
        box_g = SurroundingRectangle(cells_g[pr][pc], color=AMBER, stroke_width=3.2, buff=0.01)
        box_b = SurroundingRectangle(cells_b[pr][pc], color=AMBER, stroke_width=3.2, buff=0.01)

        self.play(Create(box_r), Create(box_g), Create(box_b), run_time=0.9)
        self.play(
            Indicate(cells_r[pr][pc], color=AMBER, scale_factor=1.25),
            Indicate(cells_g[pr][pc], color=AMBER, scale_factor=1.25),
            Indicate(cells_b[pr][pc], color=AMBER, scale_factor=1.25),
            run_time=0.9,
        )

        # Panel kombinasi nilai [R, G, B] -> 1 warna spesifik di bagian bawah
        def make_pill(txt: str, border_col: str, txt_col: str) -> VGroup:
            t = Text(txt, font_size=22, weight=BOLD, color=txt_col)
            bg = RoundedRectangle(
                corner_radius=0.12,
                width=t.width + 0.42,
                height=0.58,
                fill_color=CARD_BG,
                fill_opacity=1.0,
                stroke_color=border_col,
                stroke_width=2.0,
            )
            return VGroup(bg, t)

        pill_r = make_pill(f"R = {rv}", RED_CH, RED_CH)
        plus_1 = Text("+", font_size=26, weight=BOLD, color=TEXT_MUTED)
        pill_g = make_pill(f"G = {gv}", GREEN_CH, GREEN_CH)
        plus_2 = Text("+", font_size=26, weight=BOLD, color=TEXT_MUTED)
        pill_b = make_pill(f"B = {bv}", BLUE_CH, BLUE_CH)
        eq_sign = Text("=", font_size=26, weight=BOLD, color=TEXT_PRIMARY)

        swatch = RoundedRectangle(
            corner_radius=0.10,
            width=0.56,
            height=0.56,
            fill_color=rgb_to_color([rv / 255.0, gv / 255.0, bv / 255.0]),
            fill_opacity=1.0,
            stroke_color=TEXT_PRIMARY,
            stroke_width=2.0,
        )
        tuple_txt = Text(f"[{rv}, {gv}, {bv}]", font_size=22, weight=BOLD, color=AMBER)
        result_box = VGroup(swatch, tuple_txt).arrange(RIGHT, buff=0.18)

        formula_row = VGroup(
            pill_r, plus_1, pill_g, plus_2, pill_b, eq_sign, result_box
        ).arrange(RIGHT, buff=0.24)
        formula_bg = RoundedRectangle(
            corner_radius=0.16,
            width=formula_row.width + 0.65,
            height=formula_row.height + 0.36,
            fill_color="#111C33",
            fill_opacity=0.96,
            stroke_color=BORDER_COLOR,
            stroke_width=1.5,
        )
        formula_panel = VGroup(formula_bg, formula_row).to_edge(DOWN, buff=0.38)

        self.play(FadeIn(formula_panel, shift=UP * 0.25), run_time=1.1)
        self.wait(3.5)

        # Gabungkan kembali ketiga channel menjadi gambar berwarna utuh
        recombined_grid, _ = make_pixel_grid(
            self.apple_8_rgb,
            cell_size=0.40,
            mode="rgb",
            show_numbers=False,
            stroke_color="#1E293B",
            stroke_width=0.9,
        )
        recombined_grid.move_to(UP * 0.25)
        recombined_frame = RoundedRectangle(
            corner_radius=0.16,
            width=recombined_grid.width + 0.36,
            height=recombined_grid.height + 0.36,
            fill_color=CARD_BG,
            fill_opacity=0.7,
            stroke_color=EMERALD,
            stroke_width=2.4,
        ).move_to(recombined_grid.get_center())
        recombined_lbl = Text(
            "Gabungan 3 Channel → Gambar Utuh", font_size=22, weight=BOLD, color=EMERALD
        ).next_to(recombined_frame, DOWN, buff=0.22)
        recombined_group = VGroup(recombined_frame, recombined_grid, recombined_lbl)

        self.play(
            FadeOut(box_r),
            FadeOut(box_g),
            FadeOut(box_b),
            FadeOut(formula_panel),
            run_time=0.6,
        )
        self.play(
            ReplacementTransform(VGroup(card_r, card_g, card_b), recombined_group),
            run_time=1.8,
        )
        self.wait(2.2)

        self.play(FadeOut(header), FadeOut(recombined_group), run_time=0.8)

    # --------------------------------------------------------------------------
    # BABAK 4: KONVOLUSI & EDGE DETECTION (0:50 - 1:15)
    # --------------------------------------------------------------------------
    def play_act_4(self) -> None:
        header = make_header("BABAK 4", "Konvolusi & Deteksi Tepi (Edge Detection)", accent=AMBER)
        self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.7)

        # Input: matriks grayscale 8x8 -> Output valid 3x3: matriks 6x6
        in_mat = self.apple_8_gray
        kernel = np.array(
            [
                [-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1],
            ],
            dtype=np.int32,
        )
        out_rows = in_mat.shape[0] - 2  # 6
        out_cols = in_mat.shape[1] - 2  # 6
        out_mat = np.zeros((out_rows, out_cols), dtype=np.uint8)

        # 1. Grid Input 8x8 di kiri
        in_grid, in_cells = make_pixel_grid(
            in_mat,
            cell_size=0.40,
            mode="gray",
            show_numbers=True,
            font_size=10.5,
            stroke_color="#475569",
            stroke_width=0.7,
        )
        in_grid.move_to(LEFT * 4.35 + UP * 0.25)
        in_title = Text("Input Grayscale (8×8)", font_size=19, weight=BOLD, color=CYAN).next_to(
            in_grid, UP, buff=0.20
        )

        # 2. Kernel Sobel 3x3 di tengah
        k_cells = VGroup()
        k_size = 0.56
        for r in range(3):
            for c in range(3):
                kv = int(kernel[r, c])
                if kv > 0:
                    fill_c = "#064E3B"   # Emerald gelap
                    txt_c = EMERALD
                elif kv < 0:
                    fill_c = "#4C0519"   # Coral gelap
                    txt_c = CORAL
                else:
                    fill_c = CARD_BG
                    txt_c = TEXT_MUTED

                sq = Square(
                    side_length=k_size,
                    fill_color=fill_c,
                    fill_opacity=1.0,
                    stroke_color=AMBER,
                    stroke_width=1.4,
                )
                sq.move_to(np.array([c * k_size, -r * k_size, 0.0]))
                lbl = Text(str(kv), font_size=18, weight=BOLD, color=txt_c).move_to(sq.get_center())
                k_cells.add(VGroup(sq, lbl))

        k_cells.move_to(ORIGIN + UP * 0.35)
        k_title = Text("Kernel Sobel 3×3", font_size=19, weight=BOLD, color=AMBER).next_to(
            k_cells, UP, buff=0.22
        )
        k_sub = Text("(Deteksi Tepi Vertikal)", font_size=14, color=TEXT_MUTED).next_to(
            k_cells, DOWN, buff=0.16
        )

        # 3. Grid Output 6x6 di kanan (awalnya kosong)
        out_grid, out_cells = make_pixel_grid(
            out_mat,
            cell_size=0.52,
            mode="edge",
            show_numbers=False,
            stroke_color="#334155",
            stroke_width=0.9,
        )
        out_grid.move_to(RIGHT * 4.35 + UP * 0.25)
        out_title = Text("Output Edge Map (6×6)", font_size=19, weight=BOLD, color=EMERALD).next_to(
            out_grid, UP, buff=0.20
        )

        # Panah kecil: Input -> Kernel -> Output
        arr_l = Arrow(
            in_grid.get_right() + RIGHT * 0.12,
            k_cells.get_left() + LEFT * 0.12,
            color=BORDER_COLOR,
            stroke_width=3.5,
            max_tip_length_to_length_ratio=0.22,
        )
        arr_r = Arrow(
            k_cells.get_right() + RIGHT * 0.12,
            out_grid.get_left() + LEFT * 0.12,
            color=BORDER_COLOR,
            stroke_width=3.5,
            max_tip_length_to_length_ratio=0.22,
        )

        self.play(
            FadeIn(in_grid),
            FadeIn(in_title),
            FadeIn(k_cells),
            FadeIn(k_title),
            FadeIn(k_sub),
            GrowArrow(arr_l),
            GrowArrow(arr_r),
            FadeIn(out_grid),
            FadeIn(out_title),
            run_time=1.4,
        )
        self.wait(1.2)

        # Helper untuk memposisikan jendela geser 3x3 di atas input
        def get_patch_group(r0: int, c0: int) -> VGroup:
            return VGroup(
                *[in_cells[r0 + dr][c0 + dc] for dr in range(3) for dc in range(3)]
            )

        def fill_output_cell(r0: int, c0: int, val: int) -> VGroup:
            """Membuat tampilan sel output baru yang menyala sesuai intensitas tepi."""
            norm = val / 255.0
            fill_col = rgb_to_color(
                [0.06 + 0.08 * norm, 0.09 + 0.74 * norm, 0.16 + 0.78 * norm]
            )
            txt_col = "#0F172A" if norm > 0.55 else "#F8FAFC"
            target_sq = out_cells[r0][c0][0]
            new_sq = Square(
                side_length=0.52,
                fill_color=fill_col,
                fill_opacity=1.0,
                stroke_color=CYAN if val > 80 else "#334155",
                stroke_width=1.3 if val > 80 else 0.9,
            ).move_to(target_sq.get_center())
            new_txt = Text(str(val), font_size=12, weight=BOLD if val > 80 else NORMAL, color=txt_col)
            new_txt.move_to(new_sq.get_center())
            return VGroup(new_sq, new_txt)

        # Panel rumus dot-product di bagian bawah
        calc_bg = RoundedRectangle(
            corner_radius=0.14,
            width=12.2,
            height=1.18,
            fill_color=CARD_BG,
            fill_opacity=0.96,
            stroke_color=AMBER,
            stroke_width=1.6,
        ).to_edge(DOWN, buff=0.30)

        # --- LANGKAH DETAIL 1: Area Latar Datar (0, 0) ---
        r1, c1 = 0, 0
        patch1 = in_mat[r1 : r1 + 3, c1 : c1 + 3]
        raw1, val1 = compute_sobel_x_patch(patch1, kernel)

        window = SurroundingRectangle(get_patch_group(r1, c1), color=AMBER, stroke_width=3.2, buff=0.0)
        out_hl = SurroundingRectangle(out_cells[r1][c1], color=CYAN, stroke_width=3.0, buff=0.0)

        calc_line1 = Text(
            f"Langkah 1 (baris 0, kolom 0) — Dot Product 3×3:",
            font_size=16,
            weight=BOLD,
            color=AMBER,
        )
        calc_expr1 = Text(
            f"({patch1[0,0]}×-1) + ({patch1[0,2]}×1) + ({patch1[1,0]}×-2) + ({patch1[1,2]}×2) + "
            f"({patch1[2,0]}×-1) + ({patch1[2,2]}×1)  =  {raw1}  →  |{raw1}| = {val1}",
            font_size=15,
            color=TEXT_PRIMARY,
        )
        if calc_expr1.width > 11.6:
            calc_expr1.scale_to_fit_width(11.6)
        calc_text1 = VGroup(calc_line1, calc_expr1).arrange(DOWN, buff=0.12).move_to(calc_bg.get_center())

        self.play(Create(window), Create(out_hl), FadeIn(calc_bg), FadeIn(calc_text1), run_time=1.2)
        filled_1 = fill_output_cell(r1, c1, val1)
        self.play(Transform(out_cells[r1][c1], filled_1), run_time=0.8)
        self.wait(2.2)

        # --- LANGKAH DETAIL 2: Tepi Kiri Apel (3, 0) agar nilai tepi tinggi ---
        r2, c2 = 3, 0
        patch2 = in_mat[r2 : r2 + 3, c2 : c2 + 3]
        raw2, val2 = compute_sobel_x_patch(patch2, kernel)

        calc_line2 = Text(
            f"Langkah 2 (baris {r2}, kolom {c2}) — Menemukan Tepi Objek!",
            font_size=16,
            weight=BOLD,
            color=EMERALD,
        )
        calc_expr2 = Text(
            f"({patch2[0,0]}×-1) + ({patch2[0,2]}×1) + ({patch2[1,0]}×-2) + ({patch2[1,2]}×2) + "
            f"({patch2[2,0]}×-1) + ({patch2[2,2]}×1)  =  {raw2}  →  clip(|{raw2}|) = {val2}",
            font_size=15,
            color=TEXT_PRIMARY,
        )
        if calc_expr2.width > 11.6:
            calc_expr2.scale_to_fit_width(11.6)
        calc_text2 = VGroup(calc_line2, calc_expr2).arrange(DOWN, buff=0.12).move_to(calc_bg.get_center())

        self.play(
            window.animate.move_to(get_patch_group(r2, c2).get_center()),
            out_hl.animate.move_to(out_cells[r2][c2].get_center()),
            ReplacementTransform(calc_text1, calc_text2),
            run_time=1.1,
        )
        filled_2 = fill_output_cell(r2, c2, val2)
        self.play(
            Transform(out_cells[r2][c2], filled_2),
            Indicate(k_cells, color=AMBER, scale_factor=1.06),
            run_time=0.9,
        )
        self.wait(2.6)

        # --- PERCEPATAN SLIDING WINDOW UNTUK SELURUH MATRIKS 6x6 ---
        sweep_msg = Text(
            "Menggeser kernel ke seluruh gambar untuk memetakan semua tepi (Edge Map)...",
            font_size=19,
            weight=BOLD,
            color=CYAN,
        ).move_to(calc_bg.get_center())
        self.play(ReplacementTransform(calc_text2, sweep_msg), run_time=0.6)

        done_positions = {(r1, c1), (r2, c2)}
        step_idx = 0
        for r in range(out_rows):
            for c in range(out_cols):
                if (r, c) in done_positions:
                    continue
                patch = in_mat[r : r + 3, c : c + 3]
                _, val = compute_sobel_x_patch(patch, kernel)
                filled = fill_output_cell(r, c, val)
                # Semakin cepat secara bertahap (0.14s -> 0.055s)
                dt = max(0.055, 0.14 - step_idx * 0.004)
                self.play(
                    window.animate.move_to(get_patch_group(r, c).get_center()),
                    out_hl.animate.move_to(out_cells[r][c].get_center()),
                    Transform(out_cells[r][c], filled),
                    run_time=dt,
                )
                step_idx += 1

        # Highlight hasil akhir Edge Map
        final_msg = Text(
            "Hasil: Area seragam menjadi gelap (0), tepi objek menyala terang!",
            font_size=19,
            weight=BOLD,
            color=EMERALD,
        ).move_to(calc_bg.get_center())
        out_border = SurroundingRectangle(out_grid, color=EMERALD, stroke_width=2.8, buff=0.06)

        self.play(
            FadeOut(window),
            FadeOut(out_hl),
            Create(out_border),
            ReplacementTransform(sweep_msg, final_msg),
            run_time=0.9,
        )
        self.wait(3.2)

        # Bersihkan layar menuju Babak 5
        self.play(
            FadeOut(header),
            FadeOut(in_grid),
            FadeOut(in_title),
            FadeOut(k_cells),
            FadeOut(k_title),
            FadeOut(k_sub),
            FadeOut(arr_l),
            FadeOut(arr_r),
            FadeOut(out_grid),
            FadeOut(out_title),
            FadeOut(out_border),
            FadeOut(calc_bg),
            FadeOut(final_msg),
            run_time=0.9,
        )

    # --------------------------------------------------------------------------
    # BABAK 5: KESIMPULAN / PENUTUP (1:15 - 1:30)
    # --------------------------------------------------------------------------
    def play_act_5(self) -> None:
        header = make_header("KESIMPULAN", "Alur Pemrosesan Gambar pada Komputer", accent=CYAN)
        self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.8)

        # 4 Kartu Tahapan dari Kiri ke Kanan
        steps_spec = [
            ("1", "Gambar Asli", "Input Visual\n(Dunia Nyata)", CYAN),
            ("2", "Matriks Angka", "Channel RGB\n(Nilai 0–255)", EMERALD),
            ("3", "Filter / Konvolusi", "Kernel 3×3\n(Ekstraksi Tepi)", AMBER),
            ("4", "Deteksi Fitur / AI", "Pengenalan Objek\n& Computer Vision", CORAL),
        ]

        cards = VGroup()
        for num_str, title_str, sub_str, col in steps_spec:
            card_bg = RoundedRectangle(
                corner_radius=0.18,
                width=2.65,
                height=2.85,
                fill_color=CARD_BG,
                fill_opacity=0.96,
                stroke_color=col,
                stroke_width=2.4,
            )
            badge_sq = RoundedRectangle(
                corner_radius=0.12,
                width=0.58,
                height=0.58,
                fill_color=col,
                fill_opacity=0.18,
                stroke_color=col,
                stroke_width=1.6,
            ).move_to(card_bg.get_top() + DOWN * 0.55)
            badge_num = Text(num_str, font_size=24, weight=BOLD, color=col).move_to(
                badge_sq.get_center()
            )

            t_main = Text(title_str, font_size=17, weight=BOLD, color=TEXT_PRIMARY).move_to(
                card_bg.get_center() + DOWN * 0.05
            )
            t_sub = Text(
                sub_str, font_size=14, color=TEXT_MUTED, line_spacing=1.25
            ).next_to(t_main, DOWN, buff=0.22)

            cards.add(VGroup(card_bg, badge_sq, badge_num, t_main, t_sub))

        cards.arrange(RIGHT, buff=0.72).move_to(UP * 0.35)

        arrows = VGroup()
        for i in range(len(cards) - 1):
            arr = Arrow(
                start=cards[i].get_right() + RIGHT * 0.08,
                end=cards[i + 1].get_left() + LEFT * 0.08,
                buff=0,
                color=AMBER,
                stroke_width=4.5,
                max_tip_length_to_length_ratio=0.35,
            )
            arrows.add(arr)

        # Tampilkan alur secara berurutan dari kiri ke kanan
        self.play(FadeIn(cards[0], shift=UP * 0.25), run_time=0.8)
        for i in range(len(arrows)):
            self.play(
                GrowArrow(arrows[i]),
                FadeIn(cards[i + 1], shift=UP * 0.25),
                run_time=0.95,
            )
        self.wait(2.2)

        # Pesan penutup yang inspiratif
        closing_1 = Text(
            "Dari piksel sederhana hingga kecerdasan buatan —",
            font_size=24,
            color=TEXT_PRIMARY,
        )
        closing_2 = Text(
            "semuanya berawal dari matematika matriks.",
            font_size=26,
            weight=BOLD,
            color=CYAN,
        )
        closing_group = VGroup(closing_1, closing_2).arrange(DOWN, buff=0.16)
        closing_group.to_edge(DOWN, buff=0.65)

        self.play(FadeIn(closing_group, shift=UP * 0.2), run_time=1.2)
        self.wait(3.8)

        # Fade-out penutup yang rapi
        self.play(
            LaggedStart(
                FadeOut(closing_group),
                FadeOut(arrows),
                FadeOut(cards),
                FadeOut(header),
                lag_ratio=0.15,
            ),
            run_time=1.6,
        )
        self.wait(0.8)


# ==============================================================================
# SCENE UTAMA (GABUNGAN 5 BABAK) & SCENE INDIVIDUAL
# ==============================================================================
class MainScene(ImageProcessingBase):
    """Scene utama untuk merender seluruh video edukasi (Babak 1 s.d. Babak 5)."""

    def construct(self) -> None:
        self.play_act_1()
        self.play_act_2()
        self.play_act_3()
        self.play_act_4()
        self.play_act_5()


class Act1Perception(ImageProcessingBase):
    def construct(self) -> None:
        self.play_act_1()


class Act2GrayscaleZoom(ImageProcessingBase):
    def construct(self) -> None:
        self.play_act_2()


class Act3RGBDeconstruction(ImageProcessingBase):
    def construct(self) -> None:
        self.play_act_3()


class Act4ConvolutionEdge(ImageProcessingBase):
    def construct(self) -> None:
        self.play_act_4()


class Act5Conclusion(ImageProcessingBase):
    def construct(self) -> None:
        self.play_act_5()
