import sys
import threading
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class ItemState:
    text: str = ""
    speaker: Optional[str] = None
    done: bool = False


class LiveConsoleRenderer:
    """
    Renders incremental transcripts in console:
    - delta: updates current line in-place
    - completed: prints final line and newline

    Handles multiple item_id by tracking last active item as the “live line”.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._items: Dict[str, ItemState] = {}
        self._active_item_id: Optional[str] = None
        self._last_live_len: int = 0

    def set_speaker(self, item_id: str, speaker: str) -> None:
        with self._lock:
            st = self._items.get(item_id) or ItemState()
            st.speaker = speaker
            self._items[item_id] = st
            if self._active_item_id == item_id:
                self._render_live_locked(item_id)

    def on_delta(self, item_id: str, delta: str) -> None:
        if not delta:
            return
        with self._lock:
            st = self._items.get(item_id) or ItemState()
            st.text += delta
            self._items[item_id] = st
            self._active_item_id = item_id

            self._render_live_locked(item_id)

    def on_completed(self, item_id: str, transcript: str) -> None:
        with self._lock:
            st = self._items.get(item_id) or ItemState()
            st.text = transcript or st.text
            st.done = True
            self._items[item_id] = st

            # Clear live line and print final
            self._clear_live_locked()
            prefix = f"[{st.speaker}] " if st.speaker else ""
            sys.stdout.write(prefix + st.text.strip() + "\n")
            sys.stdout.flush()

            if self._active_item_id == item_id:
                self._active_item_id = None

    def _render_live_locked(self, item_id: str) -> None:
        st = self._items[item_id]
        prefix = f"[{st.speaker}] " if st.speaker else ""
        live = (prefix + st.text).replace("\n", " ").strip()

        # in-place update current line
        pad = max(0, self._last_live_len - len(live))
        sys.stdout.write("\r" + live + (" " * pad))
        sys.stdout.flush()
        self._last_live_len = len(live)

    def _clear_live_locked(self) -> None:
        if self._last_live_len > 0:
            sys.stdout.write("\r" + (" " * self._last_live_len) + "\r")
            sys.stdout.flush()
            self._last_live_len = 0
