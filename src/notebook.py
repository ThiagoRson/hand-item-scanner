"""Auto-annotation notepad: locks onto steadily held items and records item + quantity."""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import time


@dataclass
class NoteEntry:
    item: str
    qty: int
    timestamp: str
    total_scans: int = 1


class AnnotationNotebook:
    """Tracks stable detections and automatically logs them into an on-screen list."""

    def __init__(self, hold_seconds: float = 1.25, cooldown_seconds: float = 2.0) -> None:
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self.auto_log = True

        self.entries: dict[str, NoteEntry] = {}
        self.order: list[str] = []

        # Stability lock state
        self._candidate_key: tuple[tuple[str, int], ...] = ()
        self._candidate_since: float = 0.0
        self._last_logged_key: tuple[tuple[str, int], ...] = ()
        self._last_logged_at: float = 0.0
        self.lock_progress: float = 0.0  # 0..1 visual lock ring
        self.flash_text: str = ""
        self.flash_until: float = 0.0

    def update(self, active_counts: dict[str, int]) -> bool:
        """Feed smoothed counts for the current frame. Returns True if a new auto-note was logged."""
        now = time.monotonic()
        if not active_counts:
            self._candidate_key = ()
            self.lock_progress = 0.0
            return False

        key = tuple(sorted(active_counts.items()))
        if key != self._candidate_key:
            self._candidate_key = key
            self._candidate_since = now
            self.lock_progress = 0.0
            return False

        if not self.auto_log:
            self.lock_progress = 0.0
            return False

        elapsed = now - self._candidate_since
        self.lock_progress = min(1.0, elapsed / max(0.1, self.hold_seconds))

        if elapsed >= self.hold_seconds:
            # Avoid spamming the exact same unchanged holding pose repeatedly
            if key == self._last_logged_key and (now - self._last_logged_at) < self.cooldown_seconds * 2.5:
                return False
            self.record_counts(active_counts, auto=True)
            self._last_logged_key = key
            self._last_logged_at = now
            return True
        return False

    def record_counts(self, counts: dict[str, int], auto: bool = False) -> bool:
        """Register or update items in the notepad."""
        if not counts:
            return False
        now_str = datetime.now().strftime("%H:%M:%S")
        summary_parts = []
        for item, qty in sorted(counts.items()):
            if item in self.entries:
                entry = self.entries[item]
                # Keep the latest detected quantity (or accumulate if manual press)
                entry.qty = qty if auto else entry.qty + qty
                entry.timestamp = now_str
                entry.total_scans += 1
            else:
                self.entries[item] = NoteEntry(item=item, qty=qty, timestamp=now_str)
                self.order.append(item)
            summary_parts.append(f"{qty}x {item}")

        self.flash_text = "Anotado: " + ", ".join(summary_parts)
        self.flash_until = time.monotonic() + 2.2
        return True

    def undo_last(self) -> None:
        if not self.order:
            return
        last_key = self.order.pop()
        self.entries.pop(last_key, None)
        self.flash_text = f"Removido: {last_key}"
        self.flash_until = time.monotonic() + 1.5

    def clear(self) -> None:
        self.entries.clear()
        self.order.clear()
        self._last_logged_key = ()
        self.flash_text = "Bloco de anotações limpo"
        self.flash_until = time.monotonic() + 1.5

    def get_entries(self) -> list[NoteEntry]:
        return [self.entries[k] for k in self.order if k in self.entries]

    @property
    def total_items_count(self) -> int:
        return sum(e.qty for e in self.entries.values())

    def export_txt(self, path: str | Path) -> Path:
        path = Path(path)
        lines = [
            f"=== Anotações da Câmera ({datetime.now().strftime('%d/%m/%Y %H:%M:%S')}) ===",
            "",
        ]
        for e in self.get_entries():
            lines.append(f"- {e.qty}x {e.item}  (registrado às {e.timestamp})")
        lines.append("")
        lines.append(f"Total de itens: {self.total_items_count}")
        path.write_text("\n".join(lines), encoding="utf-8")
        self.flash_text = f"Salvo em {path.name}"
        self.flash_until = time.monotonic() + 2.4
        return path
