"""Async Gemini Vision analyzer using google-genai Interactions API + Structured JSON Output."""

from __future__ import annotations
import base64
from dataclasses import dataclass
import json
import os
import threading
import time
import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()

FALLBACK_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "nome": {"type": "string"},
                    "quantidade": {"type": "integer"},
                    "detalhe": {"type": "string"},
                },
                "required": ["nome", "quantidade"],
            },
        },
        "resumo": {"type": "string"},
    },
    "required": ["items", "resumo"],
}


@dataclass
class VisionResult:
    items: list[tuple[str, int, str]]  # (nome, quantidade, detalhe)
    resumo: str
    latency_s: float
    timestamp: float
    model_used: str = ""
    error: str = ""


class GeminiVisionScanner:
    """Runs Gemini Vision in a background thread with fast model fallback and short timeout."""

    def __init__(self, model: str | None = None) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        env_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()
        self.model = model or env_model or "gemini-3.1-flash-lite"

        # Fast timeout (14s) so a 503 spike never freezes the scanner for 90s
        self.client = (
            genai.Client(api_key=self.api_key, http_options={"timeout": 14000})
            if self.api_key
            else None
        )

        self._lock = threading.Lock()
        self.busy = False
        self.last_result: VisionResult | None = None
        self._pending_result: VisionResult | None = None

    @property
    def is_configured(self) -> bool:
        return self.client is not None

    def trigger_scan(self, frame_bgr_unmirrored: np.ndarray, mode: str = "hand") -> bool:
        """Start an async scan on the given upright, UN-MIRRORED frame."""
        with self._lock:
            if self.busy or self.client is None:
                return False
            self.busy = True

        # Resize to max 640px for fast upload while preserving crisp label text
        h, w = frame_bgr_unmirrored.shape[:2]
        max_dim = max(h, w)
        if max_dim > 640:
            scale = 640.0 / max_dim
            img = cv2.resize(
                frame_bgr_unmirrored,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            img = frame_bgr_unmirrored.copy()

        t = threading.Thread(target=self._worker, args=(img, mode), daemon=True)
        t.start()
        return True

    def consume_result(self) -> VisionResult | None:
        with self._lock:
            res = self._pending_result
            self._pending_result = None
            return res

    def _worker(self, img_bgr: np.ndarray, mode: str) -> None:
        t0 = time.perf_counter()
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            res = VisionResult([], "", 0.0, time.monotonic(), error="Falha ao codificar JPEG.")
            with self._lock:
                self.last_result = res
                self._pending_result = res
                self.busy = False
            return

        image_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

        if mode == "hand":
            prompt = (
                "Analise esta foto de webcam. Identifique APENAS os objetos que a pessoa está "
                "SEGURANDO NAS MÃOS ou mostrando diretamente para a câmera (ignore a pessoa, "
                "roupas, cadeira, monitor e fundo). Leia rótulos se visíveis para dar o nome "
                "exato e curto em português (ex: 'Álcool 70%', 'Garrafa de Água', 'Caneta Azul'). "
                "Conte a quantidade exata de cada item segurado. Se não estiver segurando nada, retorne items vazio []."
            )
        else:
            prompt = (
                "Analise esta foto de webcam e liste os principais objetos/produtos visíveis "
                "em primeiro plano (ignore a pessoa, parede e móveis grandes). Leia rótulos se "
                "visíveis, dê nomes curtos em português e conte a quantidade exata de cada item."
            )

        # Try preferred model first, then automatic fallbacks on 503/rate-limit
        candidates = [self.model] + [m for m in FALLBACK_MODELS if m != self.model]
        last_err = ""
        assert self.client is not None

        for model_name in candidates:
            try:
                interaction = self.client.interactions.create(
                    model=model_name,
                    input=[
                        {"type": "text", "text": prompt},
                        {"type": "image", "data": image_b64, "mime_type": "image/jpeg"},
                    ],
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": RESPONSE_SCHEMA,
                    },
                    store=False,
                )

                raw_text = (interaction.output_text or "").strip()
                data = json.loads(raw_text) if raw_text else {}
                parsed_items: list[tuple[str, int, str]] = []
                for entry in data.get("items", []):
                    nome = str(entry.get("nome", "")).strip()
                    qty = int(entry.get("quantidade", 1))
                    detalhe = str(entry.get("detalhe", "")).strip()
                    if nome and qty > 0:
                        parsed_items.append((nome, qty, detalhe))

                res = VisionResult(
                    items=parsed_items,
                    resumo=str(data.get("resumo", "")).strip(),
                    latency_s=time.perf_counter() - t0,
                    timestamp=time.monotonic(),
                    model_used=model_name,
                )
                with self._lock:
                    self.last_result = res
                    self._pending_result = res
                    self.busy = False
                return
            except Exception as exc:
                last_err = str(exc)[:120]
                print(f"[Gemini] {model_name} falhou ({last_err}), tentando próximo...")

        res = VisionResult(
            items=[],
            resumo="",
            latency_s=time.perf_counter() - t0,
            timestamp=time.monotonic(),
            error=last_err,
        )
        with self._lock:
            self.last_result = res
            self._pending_result = res
            self.busy = False
