"""Hand Item Scanner: 1080x1350 (4:5) • 90° CW DroidCam • MediaPipe Hands + Gemini Vision."""

from __future__ import annotations
from pathlib import Path
import sys
import time
import cv2
import numpy as np

from src.hand_tracker import HandStabilityTracker
from src.hud import CAM_H, OUT_W, ScannerHUD, fit_cover
from src.notebook import AnnotationNotebook
from src.vision_ai import GeminiVisionScanner

EXPORT_PATH = Path(__file__).parent / "anotacoes.txt"

ROTATIONS = [
    None,
    cv2.ROTATE_90_CLOCKWISE,
    cv2.ROTATE_180,
    cv2.ROTATE_90_COUNTERCLOCKWISE,
]
ROTATION_LABELS = ["0°", "90° horário", "180°", "270°"]


def _looks_like_placeholder(frame: np.ndarray) -> bool:
    """Detect black splash screens like 'Please start Iriun Webcam' (>88% dark pixels)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray < 18)) > 0.88


def open_camera(source: int | str, skip_placeholder: bool = False) -> tuple[cv2.VideoCapture | None, int | str]:
    if isinstance(source, str):
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap, source
        cap.release()
        return None, source

    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(source, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            frame = None
            for _ in range(3):
                ok, f = cap.read()
                if ok and f is not None and f.size > 0:
                    frame = f
            if frame is not None:
                if skip_placeholder and _looks_like_placeholder(frame):
                    cap.release()
                    return None, source
                return cap, source
        cap.release()
    return None, source


def find_working_camera(preferred: int | str | None = None) -> tuple[cv2.VideoCapture | None, int | str]:
    if preferred is not None:
        cap, src = open_camera(preferred, skip_placeholder=False)
        if cap is not None:
            return cap, src

    for idx in range(5):
        cap, src = open_camera(idx, skip_placeholder=True)
        if cap is not None:
            return cap, src

    for idx in range(5):
        cap, src = open_camera(idx, skip_placeholder=False)
        if cap is not None:
            return cap, src
    return None, 0


def main() -> None:
    preferred: int | str | None = None
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        preferred = int(arg) if arg.isdigit() else arg

    cap, current_src = find_working_camera(preferred)
    if cap is None:
        print(
            "Erro: não foi possível abrir a câmera (DroidCam).\n"
            "Verifique se o DroidCam Client está conectado no PC,\n"
            "ou passe o índice/URL: python main.py 1  ou  python main.py http://IP:4747/video"
        )
        sys.exit(1)

    print(f"Câmera conectada na fonte: {current_src} (K = trocar câmera | R = girar 90°)")
    hand_tracker = HandStabilityTracker(hold_seconds=1.1, cooldown_seconds=3.2)
    vision = GeminiVisionScanner()
    notebook = AnnotationNotebook()
    hud = ScannerHUD(hand_tracker.hand_connections)

    if not vision.is_configured:
        print("AVISO: GEMINI_API_KEY não encontrada no .env!")

    win_name = "Hand Item Scanner (4:5)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    # Initial window fits comfortably on 1080p screens while internal render is exact 1080x1350 (4:5)!
    cv2.resizeWindow(win_name, 720, 900)

    rot_idx = 1  # Default: 90° clockwise (DroidCam portrait!)
    mode = "hand"
    show_skeleton = True
    shutter_until = 0.0
    prev_t = time.perf_counter()
    fps_smooth = 30.0

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                continue

            # 1. Rotate upright (90° clockwise by default)
            rot_code = ROTATIONS[rot_idx]
            upright = cv2.rotate(raw_frame, rot_code) if rot_code is not None else raw_frame

            # 2. Fit to 1080x900 top viewport (un-mirrored for Gemini OCR; mirrored for user display)
            upright_fit = fit_cover(upright, OUT_W, CAM_H)
            display_cam = cv2.flip(upright_fit, 1)

            hand_state = hand_tracker.process(display_cam, scanner_busy=vision.busy)

            # 3. Trigger automatic snapshot when holding steady
            if hand_state.should_auto_scan and vision.is_configured:
                if vision.trigger_scan(upright_fit, mode=mode):
                    shutter_until = time.monotonic() + 0.18

            # 4. Consume completed async Gemini result and auto-annotate
            result = vision.consume_result()
            if result is not None:
                if result.error:
                    notebook.flash_text = "Erro temporário na API (tente ESPAÇO)"
                    notebook.flash_until = time.monotonic() + 2.5
                elif result.items:
                    counts = {nome: qty for nome, qty, _ in result.items}
                    notebook.record_counts(counts, auto=True)
                else:
                    notebook.flash_text = "Nenhum objeto identificado na mão"
                    notebook.flash_until = time.monotonic() + 1.8

            now = time.perf_counter()
            dt = max(1e-4, now - prev_t)
            prev_t = now
            fps_smooth = fps_smooth * 0.85 + (1.0 / dt) * 0.15

            shutter_alpha = max(0.0, min(0.55, (shutter_until - time.monotonic()) * 3.0))
            out_1080x1350 = hud.render(
                cam_view_1080x900=display_cam,
                hand_state=hand_state,
                notebook=notebook,
                last_vision=vision.last_result,
                scanner_busy=vision.busy,
                api_configured=vision.is_configured,
                auto_scan=hand_tracker.auto_scan,
                mode=mode,
                fps=fps_smooth,
                shutter_alpha=shutter_alpha,
                show_skeleton=show_skeleton,
            )
            cv2.imshow(win_name, out_1080x1350)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == 32:  # SPACE -> instant snapshot & Gemini scan
                if vision.is_configured:
                    if vision.trigger_scan(upright_fit, mode=mode):
                        hand_tracker.notify_manual_scan()
                        shutter_until = time.monotonic() + 0.18
                else:
                    notebook.flash_text = "Cole GEMINI_API_KEY no arquivo .env"
                    notebook.flash_until = time.monotonic() + 2.5
            elif key in (ord("r"), ord("R")):
                rot_idx = (rot_idx + 1) % len(ROTATIONS)
                notebook.flash_text = f"Rotação da câmera: {ROTATION_LABELS[rot_idx]}"
                notebook.flash_until = time.monotonic() + 1.6
            elif key in (ord("m"), ord("M")):
                mode = "all" if mode == "hand" else "hand"
                notebook.flash_text = "Modo: NA MÃO" if mode == "hand" else "Modo: CENA TODA"
                notebook.flash_until = time.monotonic() + 1.6
            elif key in (ord("t"), ord("T")):
                hand_tracker.auto_scan = not hand_tracker.auto_scan
                notebook.flash_text = "Auto-Print: ON" if hand_tracker.auto_scan else "Auto-Print: OFF"
                notebook.flash_until = time.monotonic() + 1.6
            elif key in (ord("h"), ord("H")):
                show_skeleton = not show_skeleton
            elif key in (ord("z"), ord("Z"), 8):
                notebook.undo_last()
            elif key in (ord("c"), ord("C")):
                notebook.clear()
            elif key in (ord("s"), ord("S")):
                notebook.export_txt(EXPORT_PATH)
            elif key in (ord("k"), ord("K")) and isinstance(current_src, int):
                for offset in range(1, 5):
                    cand = (current_src + offset) % 5
                    new_cap, new_src = open_camera(cand, skip_placeholder=False)
                    if new_cap is not None:
                        cap.release()
                        cap = new_cap
                        current_src = new_src
                        notebook.flash_text = f"Câmera trocada para índice {current_src}"
                        notebook.flash_until = time.monotonic() + 2.0
                        break
    finally:
        hand_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
