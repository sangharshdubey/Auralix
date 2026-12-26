"""WebSocket hub for real-time progress, object updates, and head-tracking relay.

Each song gets a logical room (``/ws/{song_id}``) so:
  - Background worker threads (Demucs separation / offline render) can push
    progress updates safely onto the main asyncio event loop.
  - Dragging a 3D sphere in the UI updates the persisted scene and broadcasts
    the new position to any other connected clients.
  - Webcam MediaPipe and phone gyroscope clients can stream yaw/pitch/roll angles.
"""

from __future__ import annotations

import asyncio
import threading
from collections import defaultdict
from typing import Any

from fastapi import WebSocket


class ConnectionHub:
    """Thread-safe manager for per-song WebSocket connections."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rooms: dict[str, set[WebSocket]] = defaultdict(set)
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, song_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        with self._lock:
            self._rooms[song_id].add(websocket)
        self._loop = asyncio.get_running_loop()

    def disconnect(self, song_id: str, websocket: WebSocket) -> None:
        with self._lock:
            clients = self._rooms.get(song_id)
            if clients is not None:
                clients.discard(websocket)
                if not clients:
                    self._rooms.pop(song_id, None)

    async def broadcast(
        self,
        song_id: str,
        payload: dict[str, Any],
        *,
        exclude: WebSocket | None = None,
    ) -> None:
        with self._lock:
            targets = list(self._rooms.get(song_id, ()))
        if not targets:
            return

        stale: list[WebSocket] = []
        for ws in targets:
            if ws is exclude:
                continue
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)

        if stale:
            with self._lock:
                clients = self._rooms.get(song_id)
                if clients is not None:
                    for ws in stale:
                        clients.discard(ws)

    def broadcast_threadsafe(self, song_id: str, payload: dict[str, Any]) -> None:
        """Schedule a JSON broadcast from a synchronous background worker thread."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(song_id, payload), loop)
        except RuntimeError:
            # Event loop may be shutting down in tests or server exit
            pass
