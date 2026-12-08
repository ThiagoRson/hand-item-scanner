"""1080x1350 (4:5 Full HD) dark-mode AR HUD + Live Annotated Notepad."""

from __future__ import annotations
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hand_tracker import HandFrameState
from .notebook import AnnotationNotebook
from .vision_ai import VisionResult

OUT_W = 1080
OUT_H = 1350
CAM_H = 810
PANEL_H = OUT_H - CAM_H  # 540


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def fit_cover(frame_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize & center-crop frame to fill (target_w, target_h) cleanly without stretching."""
    h, w = frame_bgr.shape[:2]
    scale = max(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = max(0, (nw - target_w) // 2)
    y0 = max(0, (nh - target_h) // 2)
    return resized[y0 : y0 + target_h, x0 : x0 + target_w].copy()


class ScannerHUD:
    def __init__(self, hand_connections: list[tuple[int, int]]) -> None:
        self.hand_connections = hand_connections
        self.font_xl = _load_font(42, bold=True)
        self.font_item = _load_font(36, bold=True)
        self.font_qty = _load_font(38, bold=True)
        self.font_h1 = _load_font(34, bold=True)
        self.font_h2 = _load_font(26, bold=True)
        self.font_body = _load_font(22, bold=False)
        self.font_bold = _load_font(22, bold=True)
        self.font_sm = _load_font(18, bold=False)
        self.font_xs = _load_font(15, bold=False)

    def render(
        self,
        cam_view_1080x900: np.ndarray,
        hand_state: HandFrameState,
        notebook: AnnotationNotebook,
        last_vision: VisionResult | None,
        scanner_busy: bool,
        api_configured: bool,
        auto_scan: bool,
        mode: str,
        fps: float,
        shutter_alpha: float = 0.0,
        show_skeleton: bool = True,
    ) -> np.ndarray:
        canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
        cam = cam_view_1080x900.copy()

        # 1. Draw hand skeleton + AR lock-on brackets directly on the 1080x900 camera view
        if hand_state.hands:
            for hand in hand_state.hands:
                if show_skeleton:
                    pts = hand.landmarks_px
                    for a, b in self.hand_connections:
                        cv2.line(cam, pts[a], pts[b], (235, 200, 60), 3, cv2.LINE_AA)
                    for px, py in pts:
                        cv2.circle(cam, (px, py), 4, (255, 245, 180), -1, cv2.LINE_AA)

                hx1, hy1, hx2, hy2 = hand.bbox
                pad = 32
                box = (max(6, hx1 - pad), max(6, hy1 - pad), min(OUT_W - 6, hx2 + pad), min(CAM_H - 6, hy2 + pad))
                col = (56, 189, 248) if scanner_busy else ((128, 222, 74) if hand_state.steady_progress > 0.1 else (180, 200, 220))
                self._draw_corner_box(cam, box, col, 3)

        if shutter_alpha > 0.02:
            white = np.full_like(cam, 255)
            cam = cv2.addWeighted(cam, 1.0 - shutter_alpha, white, shutter_alpha, 0)

        # 2. Compose 1080x1350 frame (Top: 1080x900 camera | Bottom: 1080x450 dark notepad)
        canvas[:CAM_H, :] = cam
        canvas[CAM_H:, :] = (30, 22, 16)  # BGR #10161e
        cv2.line(canvas, (0, CAM_H), (OUT_W, CAM_H), (76, 62, 50), 3)

        # 3. Single Pillow pass for crisp UTF-8 Portuguese UI
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        self._draw_top_status_card(draw, hand_state, last_vision, scanner_busy, api_configured, auto_scan, mode, fps)
        self._draw_bottom_panel(draw, notebook, auto_scan, mode)

        # Toast banner over bottom of camera view
        if notebook.flash_text and time.monotonic() < notebook.flash_until:
            tb = draw.textbbox((0, 0), notebook.flash_text, font=self.font_bold)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            cx = OUT_W // 2
            bx1, by1 = cx - tw // 2 - 24, CAM_H - 70
            bx2, by2 = cx + tw // 2 + 24, CAM_H - 70 + th + 20
            draw.rounded_rectangle([bx1, by1, bx2, by2], radius=12, fill=(22, 163, 74, 235), outline=(134, 239, 172, 255), width=2)
            draw.text((bx1 + 24, by1 + 9), notebook.flash_text, font=self.font_bold, fill=(255, 255, 255, 255))

        composed = Image.alpha_composite(pil_img, overlay).convert("RGB")
        return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _draw_corner_box(
        img: np.ndarray,
        bbox: tuple[int, int, int, int],
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        x1, y1, x2, y2 = bbox
        corner = max(18, min(42, (x2 - x1) // 4, (y2 - y1) // 4))
        for (px, py, dx, dy) in [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ]:
            cv2.line(img, (px, py), (px + dx * corner, py), color, thickness, cv2.LINE_AA)
            cv2.line(img, (px, py), (px, py + dy * corner), color, thickness, cv2.LINE_AA)

    def _draw_top_status_card(
        self,
        draw: ImageDraw.ImageDraw,
        hand_state: HandFrameState,
        last_vision: VisionResult | None,
        scanner_busy: bool,
        api_configured: bool,
        auto_scan: bool,
        mode: str,
        fps: float,
    ) -> None:
        margin = 22
        card_w = 490
        card_h = 132
        x1 = OUT_W - card_w - margin
        y1 = 22
        x2 = x1 + card_w
        y2 = y1 + card_h

        outline_col = (251, 191, 36, 200) if scanner_busy else (56, 189, 248, 150)
        draw.rounded_rectangle(
            [x1, y1, x2, y2],
            radius=16,
            fill=(13, 19, 30, 215),
            outline=outline_col,
            width=2,
        )

        header = "DETECTADO NA MÃO" if mode == "hand" else "DETECTADO NA CENA"
        draw.text((x1 + 20, y1 + 12), header, font=self.font_sm, fill=(56, 189, 248, 255))

        fps_txt = f"{fps:.0f} FPS"
        fb = draw.textbbox((0, 0), fps_txt, font=self.font_sm)
        draw.text((x2 - (fb[2] - fb[0]) - 20, y1 + 12), fps_txt, font=self.font_sm, fill=(148, 163, 184, 255))

        if not api_configured:
            draw.text((x1 + 20, y1 + 42), "Configure a API no .env", font=self.font_h2, fill=(248, 113, 113, 255))
            draw.text((x1 + 20, y1 + 80), "Adicione sua chave no arquivo .env", font=self.font_sm, fill=(203, 213, 225, 255))
            return

        bar_x1, bar_y1 = x1 + 20, y1 + 88
        bar_x2, bar_y2 = x2 - 20, y1 + 98

        if scanner_busy:
            draw.text((x1 + 20, y1 + 40), "Identificando item...", font=self.font_h1, fill=(251, 191, 36, 255))
            draw.rounded_rectangle([bar_x1, bar_y1, bar_x2, bar_y2], radius=5, fill=(38, 48, 66, 255))
            pulse = (time.monotonic() * 1.35) % 1.0
            pw = int((bar_x2 - bar_x1) * 0.34)
            px = bar_x1 + int((bar_x2 - bar_x1 - pw) * pulse)
            draw.rounded_rectangle([px, bar_y1, px + pw, bar_y2], radius=5, fill=(251, 191, 36, 255))
            draw.text((x1 + 20, y1 + 105), "Analisando objeto e quantidade...", font=self.font_xs, fill=(148, 163, 184, 255))
            return

        if last_vision and last_vision.error:
            draw.text((x1 + 20, y1 + 42), "Erro temporário na leitura", font=self.font_h2, fill=(248, 113, 113, 255))
            draw.text((x1 + 20, y1 + 80), "Aperte [ESPAÇO] para tentar novamente", font=self.font_sm, fill=(203, 213, 225, 255))
            return

        if last_vision and last_vision.items:
            summary = " • ".join(f"{qty}x {nome}" for nome, qty, _ in last_vision.items)
            if len(summary) > 22:
                summary = summary[:21] + "…"
            draw.text((x1 + 20, y1 + 38), summary, font=self.font_item, fill=(74, 222, 128, 255))
            status_txt = f"Leitura em {last_vision.latency_s:.1f}s  •  [ESPAÇO] atualizar"
        else:
            msg = "Segure o objeto firme..." if mode == "hand" else "Aperte [ESPAÇO] p/ ler"
            draw.text((x1 + 20, y1 + 42), msg, font=self.font_h2, fill=(226, 232, 240, 255))
            status_txt = "Leitura automática ao segurar firme" if auto_scan else "Pressione [ESPAÇO] para ler"

        draw.rounded_rectangle([bar_x1, bar_y1, bar_x2, bar_y2], radius=5, fill=(38, 48, 66, 255))
        if hand_state.steady_progress > 0.03:
            fill_w = int((bar_x2 - bar_x1) * hand_state.steady_progress)
            draw.rounded_rectangle([bar_x1, bar_y1, bar_x1 + max(8, fill_w), bar_y2], radius=5, fill=(74, 222, 128, 255))
        draw.text((x1 + 20, y1 + 105), status_txt, font=self.font_xs, fill=(148, 163, 184, 255))

    def _draw_bottom_panel(
        self,
        draw: ImageDraw.ImageDraw,
        notebook: AnnotationNotebook,
        auto_scan: bool,
        mode: str,
    ) -> None:
        pad = 26
        py = CAM_H + 18

        # Big Bold Header Row
        draw.text((pad, py), "Bloco de Anotações", font=self.font_xl, fill=(248, 250, 252, 255))

        # Status pills on top-right of panel
        tot_str = f"Total: {notebook.total_items_count}"
        draw.rounded_rectangle([OUT_W - 435, py + 8, OUT_W - 300, py + 46], radius=10, fill=(22, 34, 48, 255), outline=(74, 222, 128, 180), width=2)
        draw.text((OUT_W - 418, py + 14), tot_str, font=self.font_bold, fill=(74, 222, 128, 255))

        mode_txt = "NA MÃO" if mode == "hand" else "CENA"
        mode_col = (14, 116, 144, 235) if mode == "hand" else (124, 58, 237, 235)
        draw.rounded_rectangle([OUT_W - 288, py + 8, OUT_W - 160, py + 46], radius=10, fill=mode_col)
        draw.text((OUT_W - 268, py + 15), mode_txt, font=self.font_sm, fill=(255, 255, 255, 255))

        auto_txt = "Auto ON" if auto_scan else "Auto OFF"
        auto_col = (21, 128, 61, 235) if auto_scan else (71, 85, 105, 235)
        draw.rounded_rectangle([OUT_W - 148, py + 8, OUT_W - pad, py + 46], radius=10, fill=auto_col)
        draw.text((OUT_W - 130, py + 15), auto_txt, font=self.font_sm, fill=(255, 255, 255, 255))

        # Full-Width Giant Legible Item Cards (up to 4 big rows!)
        list_y = py + 68
        entries = list(reversed(notebook.get_entries()))
        card_w = OUT_W - pad * 2
        card_h = 92
        gap = 14

        if not entries:
            draw.rounded_rectangle(
                [pad, list_y, OUT_W - pad, list_y + 190],
                radius=16,
                fill=(20, 27, 40, 255),
                outline=(45, 58, 78, 255),
                width=2,
            )
            draw.text((pad + 32, list_y + 42), "Nenhum item anotado ainda.", font=self.font_h1, fill=(148, 163, 184, 255))
            draw.text(
                (pad + 32, list_y + 102),
                "Segure um objeto firme por ~1s ou aperte ESPAÇO.",
                font=self.font_h2,
                fill=(100, 116, 139, 255),
            )
        else:
            for idx, entry in enumerate(entries[:4]):
                cy = list_y + idx * (card_h + gap)
                draw.rounded_rectangle(
                    [pad, cy, pad + card_w, cy + card_h],
                    radius=16,
                    fill=(24, 33, 48, 255),
                    outline=(56, 72, 96, 255),
                    width=2,
                )
                # Giant green quantity pill
                draw.rounded_rectangle([pad + 14, cy + 12, pad + 118, cy + card_h - 12], radius=12, fill=(22, 163, 74, 240))
                qty_txt = f"{entry.qty}x"
                qb = draw.textbbox((0, 0), qty_txt, font=self.font_qty)
                qw = qb[2] - qb[0]
                draw.text((pad + 14 + (104 - qw) // 2, cy + 20), qty_txt, font=self.font_qty, fill=(255, 255, 255, 255))

                # Huge item name
                name = entry.item if len(entry.item) <= 28 else entry.item[:27] + "…"
                draw.text((pad + 140, cy + 12), name, font=self.font_item, fill=(248, 250, 252, 255))

                # Clean timestamp on right
                ts_txt = f"às {entry.timestamp}"
                draw.text((pad + 140, cy + 58), ts_txt, font=self.font_sm, fill=(148, 163, 184, 255))

        # Bottom compact shortcuts bar
        bar_y = OUT_H - 36
        shortcuts = "[ESPAÇO] Escanear  •  [R] Girar  •  [K] Câmera  •  [M] Modo  •  [T] Auto  •  [Z] Desfazer  •  [C] Limpar  •  [S] Salvar  •  [Q] Sair"
        draw.text((pad, bar_y), shortcuts, font=self.font_xs, fill=(130, 145, 168, 255))
