"""
Pipeline Audio Otomatis: Voice-Over Open-Source (Piper TTS) + Musik Latar Ambient
=================================================================================
Menambahkan narasi Bahasa Indonesia menggunakan Piper TTS (id_ID-news_tts-medium)
dan musik latar ambient prosedural (NumPy + SciPy) dengan automatic sidechain ducking,
lalu menggabungkannya ke video 1080p 60fps menggunakan FFmpeg.

Penggunaan:
    python3 add_audio.py
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice
from piper.config import SynthesisConfig
from scipy.signal import butter, filtfilt, resample_poly

# ==============================================================================
# KONFIGURASI PATH & AUDIO
# ==============================================================================
REPO_DIR = Path(__file__).resolve().parent
VIDEO_IN = Path("/home/antigravity/image_processing_1080p60.mp4")
if not VIDEO_IN.exists():
    VIDEO_IN = REPO_DIR / "output" / "image_processing_1080p60.mp4"

MODEL_PATH = Path("/home/antigravity/piper_models/id_ID-news_tts-medium.onnx")
OUT_VIDEO = REPO_DIR / "output" / "image_processing_1080p60.mp4"
OUT_AUDIO = REPO_DIR / "output" / "narration_and_bgm.wav"

SAMPLE_RATE = 44100

# Jadwal sinkronisasi tiap babak berdasarkan durasi animasi Manim (total ~82.98s)
# Format: (nama_babak, waktu_mulai_detik, batas_durasi_maks_detik, teks_narasi)
NARRATION_SEGMENTS: list[tuple[str, float, float, str]] = [
    (
        "babak_1",
        0.5,
        13.5,
        "Saat kita melihat gambar ini, otak kita langsung mengenali sebuah apel merah. "
        "Namun komputer tidak melihat warna maupun bentuk seperti manusia. "
        "Bagi komputer, sebuah gambar hanyalah kumpulan angka yang tersusun rapi di dalam matriks.",
    ),
    (
        "babak_2",
        15.0,
        13.5,
        "Jika kita perbesar ke area kecil enam kali enam piksel, setiap kotak menyimpan satu nilai intensitas cahaya. "
        "Angka nol berarti hitam pekat, dua ratus lima puluh lima berarti putih paling terang, "
        "dan angka di antaranya membentuk gradasi abu-abu.",
    ),
    (
        "babak_3",
        29.6,
        17.8,
        "Lalu bagaimana dengan gambar berwarna? Komputer memecahnya menjadi tiga lapisan matriks terpisah: "
        "channel Red, Green, dan Blue. "
        "Perhatikan satu piksel ini: gabungan nilai merah dua ratus tiga puluh lima, hijau enam puluh empat, "
        "dan biru lima puluh dua menghasilkan warna merah apel yang spesifik. "
        "Ketika ketiga channel digabung kembali, terbentuklah gambar berwarna utuh.",
    ),
    (
        "babak_4",
        48.6,
        19.4,
        "Untuk memahami bentuk objek, komputer menggunakan operasi konvolusi dengan sebuah filter atau kernel tiga kali tiga, "
        "seperti Sobel. Kernel ini digeser ke seluruh gambar sambil mengalikan setiap piksel yang dilewatinya. "
        "Di area datar hasilnya nol atau gelap, tetapi saat melewati batas objek, nilainya melonjak terang, "
        "menghasilkan peta tepi atau edge map.",
    ),
    (
        "babak_5",
        69.2,
        11.6,
        "Singkatnya, komputer mengubah gambar asli menjadi matriks angka RGB, "
        "mengekstrak polanya lewat filter konvolusi, lalu memanfaatkannya untuk deteksi fitur dan kecerdasan buatan. "
        "Dari piksel sederhana hingga AI, semuanya berawal dari matematika matriks.",
    ),
]


# ==============================================================================
# UTILITAS AUDIO & VIDEO
# ==============================================================================
def get_video_duration(video_path: Path) -> float:
    """Membaca durasi video (detik) menggunakan ffprobe."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(res.stdout.strip())


def lowpass_filter(signal: np.ndarray, cutoff_hz: float, sr: int, order: int = 4) -> np.ndarray:
    b, a = butter(order, cutoff_hz / (0.5 * sr), btype="low")
    return filtfilt(b, a, signal, axis=0)


def highpass_filter(signal: np.ndarray, cutoff_hz: float, sr: int, order: int = 2) -> np.ndarray:
    b, a = butter(order, cutoff_hz / (0.5 * sr), btype="high")
    return filtfilt(b, a, signal, axis=0)


# ==============================================================================
# SINTESIS VOICE-OVER (PIPER TTS OPEN-SOURCE)
# ==============================================================================
def synthesize_segment(
    voice: PiperVoice,
    text: str,
    length_scale: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Menghasilkan array float32 mono [-1, 1] dari teks menggunakan PiperVoice."""
    syn_cfg = SynthesisConfig(length_scale=length_scale, noise_scale=0.667, noise_w_scale=0.8)
    chunks: list[np.ndarray] = []
    sr = voice.config.sample_rate
    for audio_chunk in voice.synthesize(text, syn_config=syn_cfg):
        chunks.append(audio_chunk.audio_float_array)
        sr = audio_chunk.sample_rate
    if not chunks:
        return np.zeros(1, dtype=np.float32), sr
    return np.concatenate(chunks).astype(np.float32), sr


def time_stretch_audio(audio: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Mempercepat audio tanpa mengubah pitch menggunakan filter ffmpeg atempo."""
    if factor <= 1.005:
        return audio
    pcm_in = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    res = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-filter:a",
            f"atempo={min(factor, 1.5):.4f}",
            "-f",
            "s16le",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "pipe:1",
        ],
        input=pcm_in,
        capture_output=True,
        check=True,
    )
    return np.frombuffer(res.stdout, dtype=np.int16).astype(np.float64) / 32767.0


def build_voiceover_track(total_duration: float) -> np.ndarray:
    """Merangkai seluruh 5 babak narasi ke timeline mono 44.1 kHz."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model Piper tidak ditemukan di {MODEL_PATH}. "
            "Jalankan: python3 -m piper.download_voices --download-dir /home/antigravity/piper_models id_ID-news_tts-medium"
        )

    voice = PiperVoice.load(str(MODEL_PATH))
    total_samples = int(np.ceil(total_duration * SAMPLE_RATE))
    vo_track = np.zeros(total_samples, dtype=np.float64)

    for name, start_sec, max_dur, text in NARRATION_SEGMENTS:
        audio, src_sr = synthesize_segment(voice, text, length_scale=0.92)
        dur = len(audio) / src_sr

        # Resample dari sample rate Piper (22050 Hz) ke 44100 Hz
        if src_sr != SAMPLE_RATE:
            gcd = int(np.gcd(SAMPLE_RATE, src_sr))
            audio_rs = resample_poly(audio.astype(np.float64), SAMPLE_RATE // gcd, src_sr // gcd)
        else:
            audio_rs = audio.astype(np.float64)

        # Jika masih melebihi slot babak, gunakan pitch-preserving atempo agar tidak tumpang tindih
        if dur > max_dur:
            speedup = (dur / max_dur) * 1.02
            audio_rs = time_stretch_audio(audio_rs, SAMPLE_RATE, speedup)
            dur = len(audio_rs) / SAMPLE_RATE

        # Bersihkan rumble sub-80Hz & normalisasi puncak per segmen
        audio_rs = highpass_filter(audio_rs, 80.0, SAMPLE_RATE)
        peak = np.max(np.abs(audio_rs)) + 1e-8
        audio_rs = (audio_rs / peak) * 0.88

        # Fade-in/fade-out mikro 15ms agar bebas klik
        fade = int(0.015 * SAMPLE_RATE)
        if len(audio_rs) > 2 * fade:
            audio_rs[:fade] *= np.linspace(0.0, 1.0, fade)
            audio_rs[-fade:] *= np.linspace(1.0, 0.0, fade)

        start_idx = int(start_sec * SAMPLE_RATE)
        end_idx = min(total_samples, start_idx + len(audio_rs))
        vo_track[start_idx:end_idx] += audio_rs[: end_idx - start_idx]

        print(
            f"  [TTS] {name}: {start_sec:5.2f}s -> {start_sec + dur:5.2f}s "
            f"(dur={dur:5.2f}s / max={max_dur:5.2f}s)"
        )

    return vo_track


# ==============================================================================
# GENERATOR MUSIK LATAR AMBIENT PROSEDURAL (ROYALTY-FREE)
# ==============================================================================
def midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def generate_ambient_bgm(total_duration: float) -> np.ndarray:
    """
    Menghasilkan musik latar ambient modern bergaya edukasi sains/teknologi
    (stereo 44.1 kHz): warm synth pad + soft bell arpeggio + sub-bass halus.
    """
    n_samples = int(np.ceil(total_duration * SAMPLE_RATE))
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE

    # Progresi akor modern & tenang: Am9 -> Fmaj7 -> Cmaj9 -> G6 (1 bar = 4 ketuk @ 92 BPM)
    bpm = 92.0
    beat_dur = 60.0 / bpm
    bar_dur = 4.0 * beat_dur

    chords_midi = [
        [45, 57, 60, 64, 67, 71],  # Am9
        [41, 53, 57, 60, 64, 69],  # Fmaj7
        [48, 55, 60, 64, 67, 74],  # Cmaj9
        [43, 55, 59, 62, 64, 67],  # G6
    ]
    arp_patterns = [
        [64, 67, 71, 72, 71, 67, 64, 60],
        [60, 64, 69, 72, 69, 64, 60, 57],
        [64, 67, 74, 76, 74, 67, 64, 60],
        [62, 67, 71, 74, 71, 67, 64, 59],
    ]

    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)
    arp_l = np.zeros(n_samples, dtype=np.float64)
    arp_r = np.zeros(n_samples, dtype=np.float64)
    bass = np.zeros(n_samples, dtype=np.float64)

    n_bars = int(np.ceil(total_duration / bar_dur))

    for bar_idx in range(n_bars):
        chord = chords_midi[bar_idx % len(chords_midi)]
        arp = arp_patterns[bar_idx % len(arp_patterns)]
        b_start = int(bar_idx * bar_dur * SAMPLE_RATE)
        b_end = min(n_samples, int((bar_idx + 1) * bar_dur * SAMPLE_RATE))
        seg_len = b_end - b_start
        if seg_len <= 0:
            continue

        t_seg = np.arange(seg_len, dtype=np.float64) / SAMPLE_RATE

        # Amplop lembut per bar (attack 0.35s, release 0.45s)
        env = np.ones(seg_len, dtype=np.float64)
        att = min(seg_len // 2, int(0.35 * SAMPLE_RATE))
        rel = min(seg_len // 2, int(0.45 * SAMPLE_RATE))
        if att > 0:
            env[:att] = np.sin(np.linspace(0.0, np.pi / 2.0, att))
        if rel > 0:
            env[-rel:] = np.cos(np.linspace(0.0, np.pi / 2.0, rel))

        # 1. Warm detuned stereo synth pad
        for idx, note in enumerate(chord[1:]):
            f0 = midi_to_hz(note)
            detune = 0.0022 * (1 if idx % 2 == 0 else -1)
            wave_l = np.sin(2.0 * np.pi * f0 * (1.0 + detune) * t_seg)
            wave_r = np.sin(2.0 * np.pi * f0 * (1.0 - detune) * t_seg)
            # Harmonik kedua yang sangat halus untuk kehangatan
            wave_l += 0.18 * np.sin(2.0 * np.pi * 2.0 * f0 * t_seg)
            wave_r += 0.18 * np.sin(2.0 * np.pi * 2.0 * f0 * t_seg)
            pad_l[b_start:b_end] += (wave_l * env) * 0.11
            pad_r[b_start:b_end] += (wave_r * env) * 0.11

        # 2. Sub-bass lembut mengikuti nada dasar akor + denyut halus tiap 2 ketuk
        f_bass = midi_to_hz(chord[0])
        pulse = 0.65 + 0.35 * np.sin(2.0 * np.pi * (0.5 / beat_dur) * t_seg)
        bass[b_start:b_end] += np.sin(2.0 * np.pi * f_bass * t_seg) * env * pulse * 0.18

        # 3. Soft plucked bell arpeggio (1/8 note) untuk nuansa teknologi modern
        step_dur = bar_dur / len(arp)
        for s_idx, note in enumerate(arp):
            s_start = b_start + int(s_idx * step_dur * SAMPLE_RATE)
            note_len = int(min(1.1 * SAMPLE_RATE, n_samples - s_start))
            if note_len <= 0:
                continue
            tn = np.arange(note_len, dtype=np.float64) / SAMPLE_RATE
            fn = midi_to_hz(note)
            # Pluck bell envelope (attack cepat 8ms, decay eksponensial)
            n_env = (1.0 - np.exp(-tn / 0.008)) * np.exp(-tn / 0.32)
            bell = (
                np.sin(2.0 * np.pi * fn * tn)
                + 0.25 * np.sin(2.0 * np.pi * 2.0 * fn * tn) * np.exp(-tn / 0.15)
            ) * n_env * 0.095
            # Panning halus kiri-kanan bergantian
            pan = 0.35 if s_idx % 2 == 0 else 0.65
            arp_l[s_start : s_start + note_len] += bell * (1.0 - pan)
            arp_r[s_start : s_start + note_len] += bell * pan

    # Gabungkan dan beri low-pass filter halus agar tidak mengganggu kejernihan vokal
    bgm_l = lowpass_filter(pad_l + bass, 1400.0, SAMPLE_RATE) + lowpass_filter(arp_l, 4200.0, SAMPLE_RATE)
    bgm_r = lowpass_filter(pad_r + bass, 1400.0, SAMPLE_RATE) + lowpass_filter(arp_r, 4200.0, SAMPLE_RATE)

    # Fade-in 2.0s & fade-out 3.5s
    fade_in = int(2.0 * SAMPLE_RATE)
    fade_out = int(3.5 * SAMPLE_RATE)
    bgm_l[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    bgm_r[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    bgm_l[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    bgm_r[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    # Normalisasi BGM sebelum ducking
    stereo = np.stack([bgm_l, bgm_r], axis=1)
    peak = np.max(np.abs(stereo)) + 1e-8
    return (stereo / peak) * 0.34


# ==============================================================================
# MIXING (SIDECHAIN DUCKING) & MUXING FFMPEG
# ==============================================================================
def mix_voice_and_bgm(vo_mono: np.ndarray, bgm_stereo: np.ndarray) -> np.ndarray:
    """
    Mencampur narasi + BGM dengan automatic sidechain ducking:
    saat narator berbicara, volume musik turun halus ~10 dB agar suara tetap super jernih.
    """
    # Hitung envelope aktivitas suara (smoothed RMS via low-pass 3 Hz)
    vo_abs = np.abs(vo_mono)
    vo_env = lowpass_filter(vo_abs, 3.0, SAMPLE_RATE, order=2)
    vo_env = np.clip(vo_env / (np.percentile(vo_env, 95) + 1e-8), 0.0, 1.0)

    # Gain BGM: 1.0 saat jeda, turun ke 0.32 (~ -10 dB) saat narator berbicara
    duck_gain = 1.0 - 0.68 * vo_env
    bgm_ducked = bgm_stereo * duck_gain[:, None]

    # Gabungkan vokal (center stereo) + BGM ducked
    mix = bgm_ducked + np.stack([vo_mono, vo_mono], axis=1) * 0.92

    # Soft limiter agar bebas clipping
    mix = np.tanh(mix * 1.05) / np.tanh(1.05)
    peak = np.max(np.abs(mix)) + 1e-8
    if peak > 0.95:
        mix = (mix / peak) * 0.95
    return mix


def save_wav_stereo(path: Path, stereo_float: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    pcm16 = np.clip(stereo_float * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def main() -> None:
    duration = get_video_duration(VIDEO_IN)
    print(f"Durasi video sumber: {duration:.2f} detik ({VIDEO_IN})")

    print("1/3 Mensintesis narasi Bahasa Indonesia (Piper TTS id_ID-news_tts-medium)...")
    vo_mono = build_voiceover_track(duration)

    print("2/3 Menghasilkan musik latar ambient prosedural (stereo 44.1 kHz)...")
    bgm_stereo = generate_ambient_bgm(duration)

    print("3/3 Mixing dengan sidechain ducking & menggabungkan ke MP4...")
    final_mix = mix_voice_and_bgm(vo_mono, bgm_stereo)
    OUT_AUDIO.parent.mkdir(parents=True, exist_ok=True)
    save_wav_stereo(OUT_AUDIO, final_mix, SAMPLE_RATE)

    tmp_video = OUT_VIDEO.with_suffix(".tmp.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(VIDEO_IN),
            "-i",
            str(OUT_AUDIO),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(tmp_video),
        ],
        check=True,
    )
    tmp_video.replace(OUT_VIDEO)
    # Hapus file WAV sementara agar repo tetap ringkas
    OUT_AUDIO.unlink(missing_ok=True)
    print(f"Selesai! Video bernarasi + musik siap di: {OUT_VIDEO}")


if __name__ == "__main__":
    main()
