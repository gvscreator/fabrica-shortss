
import os
import sys
import math
import asyncio
import subprocess
import shutil
import json
from pathlib import Path

import numpy as np
import imageio.v2 as imageio
import edge_tts

from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parent
if ROOT.name == "src":
    ROOT = ROOT.parent

OUTPUT = ROOT / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)

VIDEO_PATH = OUTPUT / "short.mp4"
TEMP_VIDEO = OUTPUT / "temp_video.mp4"
AUDIO_PATH = OUTPUT / "voice.mp3"

WIDTH = 1080
HEIGHT = 1920
FPS = 30
DURATION = 60
TOTAL_FRAMES = FPS * DURATION

CONFIG_PATH = ROOT / "config.json"

if CONFIG_PATH.exists():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        CONFIG = json.load(file)
else:
    CONFIG = {}

TOPIC = os.getenv("TOPIC", CONFIG.get("topic", "inteligencia artificial"))
VOICE = os.getenv("VOICE", CONFIG.get("voice", "es-ES-AlvaroNeural"))
VOICE_RATE = CONFIG.get("voice_rate", "+0%")

COLORS = [
    ((12, 20, 55), (40, 75, 135)),
    ((45, 10, 65), (130, 35, 100)),
    ((5, 40, 65), (20, 115, 135)),
    ((45, 15, 20), (135, 45, 55)),
    ((15, 35, 25), (45, 115, 75)),
    ((25, 15, 65), (85, 55, 150))
]

SCENES = [
    "EL FUTURO YA ESTA AQUI",
    "DESCUBRE EL PODER DE LA IA",
    "TRABAJA DE FORMA INTELIGENTE",
    "AUTOMATIZA TUS TAREAS",
    "TRANSFORMA TUS IDEAS",
    "EMPIEZA A CREAR HOY"
]

NARRATION = (
    "¿Sabías que la inteligencia artificial puede ayudarte "
    "a transformar tu manera de trabajar? Imagina tener un "
    "asistente disponible para organizar tus ideas, investigar "
    "temas y ayudarte a crear contenido. Herramientas como "
    "Claude pueden resumir documentos, analizar información "
    "y preparar borradores en pocos minutos. Pero lo realmente "
    "interesante es aprender a utilizarlas correctamente. "
    "Primero, identifica una tarea que repites cada día. "
    "Después, explica claramente a la inteligencia artificial "
    "qué necesitas, qué resultado esperas y qué límites debe "
    "respetar. Revisa siempre sus respuestas y corrige los "
    "posibles errores. Cuando tengas un buen resultado, "
    "convierte ese proceso en una plantilla que puedas volver "
    "a utilizar. Así podrás ahorrar tiempo y dedicar más "
    "energía a tus proyectos. La inteligencia artificial "
    "no sustituye tus ideas: puede ayudarte a llevarlas "
    "mucho más lejos. Aprende, experimenta y crea algo nuevo."
)

def check_dependencies():
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg no está instalado.")

def get_font(size, bold=True):
    candidates = []

    if bold:
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
        ])
    else:
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
        ])

    for candidate in candidates:
        if os.path.isfile(candidate):
            return ImageFont.truetype(candidate, size)

    return ImageFont.load_default()

TITLE_FONT = get_font(76)
SUBTITLE_FONT = get_font(65)
SMALL_FONT = get_font(35)

def create_gradient(start, end):
    y = np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None, None]

    start_array = np.array(start, dtype=np.float32).reshape(1, 1, 3)
    end_array = np.array(end, dtype=np.float32).reshape(1, 1, 3)

    gradient = start_array * (1 - y) + end_array * y
    gradient = np.broadcast_to(gradient, (HEIGHT, WIDTH, 3))

    return np.clip(gradient, 0, 255).astype(np.uint8)

def create_scene_background(index):
    start, end = COLORS[index % len(COLORS)]
    background = create_gradient(start, end)

    image = Image.fromarray(background).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")

    center_x = WIDTH // 2
    center_y = HEIGHT // 2

    for radius in range(150, 1000, 170):
        draw.ellipse(
            (
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius
            ),
            outline=(255, 255, 255, 18),
            width=5
        )

    return image.filter(ImageFilter.GaussianBlur(1))

def draw_centered_text(draw, text, y, font, fill, max_width=900):
    words = text.split()
    lines = []
    current = ""

    for word in words:
        test = f"{current} {word}".strip()

        if draw.textbbox((0, 0), test, font=font)[2] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word

    if current:
        lines.append(current)

    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        text_width = bbox[2] - bbox[0]
        x = (WIDTH - text_width) // 2

        draw.text(
            (x + 3, y + 5),
            line,
            font=font,
            fill=(0, 0, 0, 150),
            stroke_width=2
        )

        draw.text(
            (x, y),
            line,
            font=font,
            fill=fill,
            stroke_width=1,
            stroke_fill=(0, 0, 0, 100)
        )

        y += font.size + 20

    return y

def draw_particles(draw, frame_number, scene_index):
    for particle in range(24):
        seed = particle * 71 + scene_index * 193

        x_base = (seed * 47) % WIDTH
        y_base = (seed * 83) % HEIGHT

        x = int(
            x_base + 20 * math.sin(frame_number / 35 + particle)
        ) % WIDTH

        y = int(
            y_base - frame_number * (1 + particle % 3)
        ) % HEIGHT

        radius = 3 + particle % 7

        alpha = 90 + int(
            60 * abs(math.sin(frame_number / 20 + particle))
        )

        draw.ellipse(
            (x-radius, y-radius, x+radius, y+radius),
            fill=(255, 255, 255, alpha)
        )

def draw_subtitles(image, words, current_word):
    if not words:
        return

    start = max(0, current_word - 3)
    end = min(len(words), start + 7)
    selected = words[start:end]

    draw = ImageDraw.Draw(image, "RGBA")
    font = SUBTITLE_FONT

    widths = [
        draw.textbbox((0, 0), word, font=font)[2]
        for word in selected
    ]

    total_width = sum(widths) + 18 * max(0, len(selected) - 1)

    if total_width > 950:
        font = get_font(48)
        widths = [
            draw.textbbox((0, 0), word, font=font)[2]
            for word in selected
        ]
        total_width = sum(widths) + 18 * max(0, len(selected) - 1)

    x = max(45, (WIDTH - total_width) // 2)
    y = 1450

    draw.rounded_rectangle(
        (35, 1390, WIDTH - 35, 1630),
        radius=35,
        fill=(0, 0, 0, 175),
        outline=(255, 255, 255, 45),
        width=2
    )

    for i, word in enumerate(selected):
        color = (
            (255, 220, 65, 255)
            if start + i == current_word
            else (255, 255, 255, 255)
        )

        draw.text(
            (x + 2, y + 3),
            word,
            font=font,
            fill=(0, 0, 0, 200),
            stroke_width=2
        )

        draw.text(
            (x, y),
            word,
            font=font,
            fill=color,
            stroke_width=1,
            stroke_fill=(0, 0, 0, 180)
        )

        x += widths[i] + 18

def create_frame(scene_index, local_frame, global_frame, words):
    background = create_scene_background(scene_index)

    zoom = 1.0 + 0.025 * (
        0.5 + 0.5 * math.sin(local_frame / 48)
    )

    new_width = int(WIDTH * zoom)
    new_height = int(HEIGHT * zoom)

    background = background.resize(
        (new_width, new_height),
        Image.Resampling.BICUBIC
    )

    offset_x = (new_width - WIDTH) // 2
    offset_y = (new_height - HEIGHT) // 2

    image = background.crop(
        (
            offset_x,
            offset_y,
            offset_x + WIDTH,
            offset_y + HEIGHT
        )
    ).convert("RGBA")

    draw = ImageDraw.Draw(image, "RGBA")

    draw_particles(draw, global_frame, scene_index)

    draw.rounded_rectangle(
        (45, 70, WIDTH - 45, 145),
        radius=30,
        fill=(0, 0, 0, 105),
        outline=(255, 255, 255, 45),
        width=2
    )

    draw.text(
        (75, 91),
        "AI SHORTS FACTORY",
        font=SMALL_FONT,
        fill=(255, 255, 255, 240)
    )

    draw_centered_text(
        draw,
        SCENES[scene_index],
        550,
        TITLE_FONT,
        (255, 255, 255, 255)
    )

    progress = global_frame / TOTAL_FRAMES
    bar_x = 70
    bar_y = 1780
    bar_width = WIDTH - 140

    draw.rounded_rectangle(
        (bar_x, bar_y, bar_x + bar_width, bar_y + 18),
        radius=10,
        fill=(255, 255, 255, 70)
    )

    draw.rounded_rectangle(
        (
            bar_x,
            bar_y,
            bar_x + int(bar_width * progress),
            bar_y + 18
        ),
        radius=10,
        fill=(255, 220, 65, 255)
    )

    elapsed = global_frame // FPS

    draw.text(
        (bar_x, 1820),
        f"00:{elapsed:02d} / 01:00",
        font=SMALL_FONT,
        fill=(255, 255, 255, 230)
    )

    word_position = min(
        len(words) - 1,
        int(progress * len(words))
    )

    draw_subtitles(image, words, word_position)

    return np.asarray(
        image.convert("RGB"),
        dtype=np.uint8
    )

async def generate_voice():
    communicate = edge_tts.Communicate(
        text=NARRATION,
        voice=VOICE,
        rate=VOICE_RATE
    )

    await communicate.save(str(AUDIO_PATH))

def create_video():
    words = NARRATION.split()
    frames_per_scene = TOTAL_FRAMES // len(SCENES)

    print("Generando escenas y animaciones...")

    writer = imageio.get_writer(
        str(TEMP_VIDEO),
        fps=FPS,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_log_level="error",
        output_params=[
            "-preset", "ultrafast",
            "-crf", "23",
            "-movflags", "+faststart"
        ]
    )

    try:
        for frame_number in range(TOTAL_FRAMES):
            scene_index = min(
                len(SCENES) - 1,
                frame_number // frames_per_scene
            )

            local_frame = frame_number % frames_per_scene

            frame = create_frame(
                scene_index,
                local_frame,
                frame_number,
                words
            )

            writer.append_data(frame)

            if frame_number % 150 == 0:
                print(
                    f"Progreso: "
                    f"{100 * frame_number / TOTAL_FRAMES:.1f}%"
                )

    finally:
        writer.close()

    print("Animación terminada.")

def combine_audio_and_video():
    command = [
        "ffmpeg",
        "-y",
        "-i", str(TEMP_VIDEO),
        "-i", str(AUDIO_PATH),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-vf", "scale=1080:1920,setsar=1",
        "-af", "apad,atrim=duration=60",
        "-t", "60",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-movflags", "+faststart",
        str(VIDEO_PATH)
    ]

    print("Uniendo narración y vídeo...")

    subprocess.run(command, check=True)

    if not VIDEO_PATH.exists() or VIDEO_PATH.stat().st_size == 0:
        raise RuntimeError("No se ha creado el vídeo correctamente.")

    TEMP_VIDEO.unlink(missing_ok=True)

    print("Vídeo terminado:", VIDEO_PATH)
    print(
        "Tamaño:",
        f"{VIDEO_PATH.stat().st_size / 1024 / 1024:.2f} MB"
    )

def main():
    print("=" * 50)
    print("AI SHORTS FACTORY")
    print("=" * 50)
    print("Tema:", TOPIC)
    print("Resolución: 1080 x 1920")
    print("Duración: 60 segundos")
    print("FPS:", FPS)
    print("Voz:", VOICE)

    check_dependencies()

    print("Generando narración española...")
    asyncio.run(generate_voice())

    print("Generando vídeo...")
    create_video()

    print("Combinando audio y vídeo...")
    combine_audio_and_video()

    print("=" * 50)
    print("SHORT GENERADO CORRECTAMENTE")
    print("Archivo: output/short.mp4")
    print("=" * 50)

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("ERROR:", str(error))
        sys.exit(1)
