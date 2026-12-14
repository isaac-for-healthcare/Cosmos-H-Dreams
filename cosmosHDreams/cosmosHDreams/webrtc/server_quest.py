# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import ssl
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import torch
from aiohttp import WSMsgType, web

from cosmosHDreams.webrtc.browser_security import same_origin_requests
from cosmosHDreams.webrtc.config_loader import (
    build_runtime_config,
    get_server_settings,
    get_video_settings,
    get_vr_browser_settings,
    load_yaml_config,
    parse_scenes,
)
from cosmosHDreams.webrtc.media import CosmoshVideoTrack
from cosmosHDreams.webrtc.nvenc import (
    ENCODER_NVENC,
    CosmoshNvencVideoTrack,
)
from cosmosHDreams.webrtc.session import (
    CosmoshInferenceRuntime,
    CosmoshRuntimeConfig,
    Scene,
    _LatencyLogger,
    _latency_profile_enabled,
)

WEB_DIR = Path(__file__).resolve().parent / "web"
LOGGER = logging.getLogger(__name__)

_PACING_LAG_LOG_MS = 5.0
"""Below this lag the per-frame push pacing re-anchors silently. Above
it the lag is worth a one-line warning so frame drops (the MJPEG sink
is latest-frame-wins, so a back-to-back push burst silently discards
all but the last frame in the chunk) are correlatable in the log."""


def _encode_frame_to_jpeg(
    frame_chw_neg1_pos1: torch.Tensor, jpeg_quality: int
) -> tuple[bytes | None, float]:
    """Convert one ``[3, H, W]`` CPU tensor in ``[-1, 1]`` to JPEG bytes.

    Runs off the asyncio loop via :func:`asyncio.to_thread` so the cast +
    cv2 encode don't starve the per-frame pacing in
    :meth:`QuestSessionManager._push_chunk_to_sink`. Returns ``(None, elapsed_ms)`` if
    OpenCV fails to encode (rare; corrupt frame data).
    """
    t0 = time.perf_counter()
    rgb = ((frame_chw_neg1_pos1 * 127.5) + 127.5).clamp(0.0, 255.0).to(torch.uint8)
    rgb_hwc = rgb.permute(1, 2, 0).contiguous().numpy()
    # cv2.imencode wants BGR. Model output is RGB (PIL/torchvision
    # convention from ``_pixel_frame_to_neg1_pos1``).
    bgr = cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2BGR)
    ok, jpeg = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return (jpeg.tobytes() if ok else None), elapsed_ms


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cosmosh Quest server: serves /quest, accepts 'vr_input' "
            "on /ws, streams generated frames on /video. All experiment "
            "parameters live in a YAML config (--config). CLI overrides "
            "are limited to runtime / deployment knobs."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help=(
            "Path to a YAML config (see cosmosHDreams/webrtc/config_loader.py for "
            "the schema; examples in cosmosHDreams/configs/)."
        ),
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Override server.host from the config. Default in config: 0.0.0.0.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override server.port from the config. Default in config: 8443.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="DEBUG-level logging — per-event traces.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# MJPEG sink (unchanged from Phase 3a).
# ---------------------------------------------------------------------------


class MJPEGSink:
    """Latest-frame-wins JPEG queue feeding ``multipart/x-mixed-replace`` clients."""

    def __init__(self) -> None:
        self._latest: bytes | None = None
        self._frame_id: int = 0
        self._last_consumed_id: int = 0  # highest frame_id returned to a consumer
        self._cond = asyncio.Condition()
        self._closed = False
        self._frames_pushed: int = 0
        self._frames_dropped: int = 0  # pushed while consumer hadn't seen previous
        # Number of HTTP clients currently consuming /video. Used by the
        # Quest render loop to decide whether the upstream ``.cpu()``
        # copy can be skipped: when the count is zero AND the headset is
        # on the WebRTC transport, nothing on the host actually needs
        # the CPU tensor, so the runtime synchronises without copying.
        self._subscriber_count: int = 0

    @property
    def latest_id(self) -> int:
        return self._frame_id

    @property
    def subscriber_count(self) -> int:
        return self._subscriber_count

    def has_subscribers(self) -> bool:
        return self._subscriber_count > 0

    def attach_subscriber(self) -> None:
        self._subscriber_count += 1

    def detach_subscriber(self) -> None:
        if self._subscriber_count > 0:
            self._subscriber_count -= 1

    async def push_jpeg(self, jpeg_bytes: bytes) -> None:
        async with self._cond:
            if self._closed:
                return
            # A frame is truly dropped when the consumer hasn't yet consumed
            # the frame currently in the buffer (last_consumed_id < frame_id).
            if self._frame_id > self._last_consumed_id:
                self._frames_dropped += 1
            self._latest = jpeg_bytes
            self._frame_id += 1
            self._frames_pushed += 1
            self._cond.notify_all()

    def drain_drop_stats(self) -> float:
        """Return drop rate (dropped/pushed) and reset counters."""
        rate = self._frames_dropped / self._frames_pushed if self._frames_pushed > 0 else 0.0
        self._frames_pushed = 0
        self._frames_dropped = 0
        return rate

    async def wait_for_frame_after(
        self, last_id: int
    ) -> tuple[int, bytes] | None:
        async with self._cond:
            while not self._closed and self._frame_id <= last_id:
                await self._cond.wait()
            if self._latest is None or self._frame_id <= last_id:
                return None
            self._last_consumed_id = self._frame_id
            return self._frame_id, self._latest

    async def close(self) -> None:
        async with self._cond:
            self._closed = True
            self._cond.notify_all()


# ---------------------------------------------------------------------------
# Spectator event broadcaster.
#
# Server-side fan-out of short, human-readable events ("Headset connected",
# "User reset", …) to passive viewer pages over SSE. The MJPEG sink already
# broadcasts the model output; this is just the matching log channel so
# spectators can see *what's happening* alongside what's being rendered.
#
# Latest-events-wins per subscriber: a slow viewer drops the oldest queued
# event and the producer never blocks. New subscribers replay the recent
# ring buffer so opening the page mid-demo doesn't start from a blank log.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _ViewerEvent:
    type: str
    message: str
    t_ms: float


class _ViewerEventBroadcaster:
    def __init__(self, *, ring_size: int = 200, queue_size: int = 64) -> None:
        self._ring: deque[_ViewerEvent] = deque(maxlen=ring_size)
        self._subscribers: set[asyncio.Queue[_ViewerEvent]] = set()
        self._queue_size = queue_size

    def publish(self, event_type: str, message: str) -> None:
        evt = _ViewerEvent(
            type=event_type, message=message, t_ms=time.monotonic() * 1000.0
        )
        self._ring.append(evt)
        for q in list(self._subscribers):
            # Drop the oldest queued event on overflow so a stalled viewer's
            # queue can't grow without bound and the producer never awaits.
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(evt)

    @contextlib.asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[_ViewerEvent]]:
        q: asyncio.Queue[_ViewerEvent] = asyncio.Queue(maxsize=self._queue_size)
        # Replay the tail of the ring (clipped to queue capacity so the
        # initial enqueue can't itself overflow).
        for evt in list(self._ring)[-self._queue_size :]:
            q.put_nowait(evt)
        self._subscribers.add(q)
        try:
            yield q
        finally:
            self._subscribers.discard(q)


# ---------------------------------------------------------------------------
# Quest session manager — runtime + ws + sink + render loop.
# ---------------------------------------------------------------------------


class QuestSessionManager:
    """Owns the Cosmosh runtime, the active WebSocket, the MJPEG sink, and the render task.

    Single-session contract: at most one ws connected at a time; a new
    connection tears the old one down and resets the runtime. The render
    task starts after the runtime is preloaded and runs until shutdown —
    on idle (no ``vr_input`` since startup or last reset) it blocks on
    ``_first_action_event`` so we don't burn GPU on chunks the user hasn't
    asked for. The current iteration is **continuous** (the loop doesn't
    re-arm the event between chunks); ``--light`` parity can be added later.
    """

    def __init__(
        self,
        *,
        runtime_config: CosmoshRuntimeConfig,
        fps: int,
        jpeg_quality: int,
        scenes: list[Scene] | None = None,
        runtime: CosmoshInferenceRuntime | None = None,
        video_transport: str = "mjpeg",
    ) -> None:
        self.runtime_config = runtime_config
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        if video_transport not in ("mjpeg", "webrtc"):
            raise ValueError(
                f"video_transport must be 'mjpeg' or 'webrtc'; got {video_transport!r}"
            )
        self.video_transport = video_transport
        self.scenes: list[Scene] = list(scenes) if scenes else []
        self._scenes_by_name: dict[str, Scene] = {s.name: s for s in self.scenes}
        # ``runtime`` lets the unified server share one runtime across the
        # keyboard and Quest managers; otherwise we own a private instance.
        self._runtime = runtime or CosmoshInferenceRuntime(config=runtime_config)
        if self.scenes and self._runtime.active_scene_name is None:
            self._runtime.set_active_scene_name(self.scenes[0].name)
        self._runtime_ready = False
        self._sink = MJPEGSink()
        self._ws: web.WebSocketResponse | None = None
        self._render_task: asyncio.Task[Any] | None = None
        # Optional async hook called immediately before a new ws is attached.
        # The unified server uses this to close any active keyboard session
        # so only one driver is touching the shared runtime at a time.
        self.on_take_over: Callable[[], Awaitable[None]] | None = None
        # One lock serialises: render, reset, ws attach/detach. Keeps the
        # control flow trivially deadlock-free at the cost of waiting up to
        # one chunk's worth of (render + push) latency on reset / attach.
        self._render_lock = asyncio.Lock()
        # Set when a ``vr_input`` arrives; cleared on shutdown / reset /
        # ws detach. Blocks the render loop while idle.
        self._first_action_event = asyncio.Event()
        # ``time.monotonic()`` cutoff after which ``vr_input`` is accepted
        # again. Set on reset so the anchor frame stays in the sink long
        # enough to be visibly distinct from the chunk that the user's
        # in-flight controller motion would otherwise trigger immediately.
        self._reset_cooldown_until: float = 0.0
        self._reset_cooldown_s: float = 1.0
        self._closed = False
        self._viewer_events = _ViewerEventBroadcaster()
        # WebRTC video transport (opt-in via ``vr.video_transport``).
        # When ``video_transport == 'webrtc'`` the manager exposes a
        # marker-only video track that the Quest browser pulls H.264
        # RTP from via :meth:`create_video_answer`. When the runtime
        # is configured with NVENC, the track drains the existing NAL
        # queue (no extra encoder); otherwise it consumes the CPU
        # tensor like the keyboard's CPU path. ``mjpeg`` mode leaves
        # both fields ``None`` and the legacy MJPEG sink remains the
        # only video pathway.
        self._video_track: Any = None
        self._video_pc: Any = None
        if self.video_transport == "webrtc":
            if self.runtime_config.video_encoder == ENCODER_NVENC:
                self._video_track = CosmoshNvencVideoTrack(fps=self.fps)
            else:
                self._video_track = CosmoshVideoTrack(fps=self.fps)

    @property
    def sink(self) -> MJPEGSink:
        return self._sink

    @property
    def viewer_events(self) -> _ViewerEventBroadcaster:
        return self._viewer_events

    @property
    def runtime_ready(self) -> bool:
        return self._runtime_ready

    @property
    def has_active_ws(self) -> bool:
        return self._ws is not None and not self._ws.closed

    async def preload_runtime(self) -> None:
        """Load weights, push the conditional anchor frame, start the render task."""
        if self._runtime_ready:
            return
        LOGGER.info("Preloading Cosmosh runtime…")
        await self._runtime.initialize()
        self._runtime_ready = True
        LOGGER.info("Cosmosh runtime ready.")
        self._viewer_events.publish("info", "Runtime ready.")
        # The anchor frame goes to whichever pathways are active. On
        # WebRTC the initial_frame_chunk also pushes the IDR to the NAL
        # queue (the double-submit fix from the keyboard work guarantees
        # the browser sees the anchor immediately on first connect /
        # reset / scene-switch). The runtime always produces the CPU
        # tensor on this code path (initial_frame_chunk is unconditional)
        # so the MJPEG sink seeds correctly even before any spectator
        # attaches.
        async with self._render_lock:
            initial = self._runtime.initial_frame_chunk()
            await self._publish_chunk_result(initial)
        self._render_task = asyncio.create_task(self._render_loop())

    async def attach_ws(self, ws: web.WebSocketResponse) -> None:
        """Take over from any previous ws. Does NOT reset runtime state.

        The browser auto-reconnects every 2 s after any drop (heartbeat
        hiccup, Wi-Fi blip, etc.), so an auto-reset here would blow away
        mid-session work each time the network sneezes. Reset is now a
        deliberate user action — Reset button on the page or hold-right-B
        in VR. The render loop's input gate is cleared so we don't keep
        generating from stale state across the reconnect window.
        """
        # Takeover: in the unified server, a new ws means any active
        # keyboard session should be dropped so only one driver is touching
        # the shared runtime at a time. No-op when running quest-only.
        if self.on_take_over is not None:
            with contextlib.suppress(Exception):
                await self.on_take_over()
        async with self._render_lock:
            previous_ws = self._ws
            self._ws = ws
            self._first_action_event.clear()
            self._reset_cooldown_until = 0.0
        self._viewer_events.publish("driver", "quest")
        if previous_ws is not None and not previous_ws.closed:
            LOGGER.info(
                "Kicking previous ws (single-session contract) — a new "
                "client connected. Old ws will be closed.",
            )
            with contextlib.suppress(Exception):
                await previous_ws.close()

    async def reset(self, *, source: str = "user") -> None:
        """Reset the shared rollout and push the anchor frame to the MJPEG sink.

        Safe to call whether or not a ws is connected — the spectator
        always sees the anchor frame even when nobody is driving. ``source``
        is just used for log + viewer-event messaging ("user" for in-VR
        reset, "admin" for the spectator-page Reset button).
        """
        async with self._render_lock:
            self._first_action_event.clear()
            if self._runtime_ready:
                await self._runtime.reset()
                # Don't drain the marker queue here — its paired NALs
                # are still in the runtime's NAL queue, and the sender
                # consumes both in lockstep. They flush naturally to
                # the browser as a brief tail of pre-reset motion,
                # then the anchor IDR re-anchors the decoder.
                initial = self._runtime.initial_frame_chunk()
                await self._publish_chunk_result(initial)
        self._reset_cooldown_until = (
            time.monotonic() + self._reset_cooldown_s
        )
        LOGGER.info(
            "Runtime reset (%s). vr_input ignored for %.1fs.",
            source,
            self._reset_cooldown_s,
        )
        label = "Admin reset" if source == "admin" else "User reset"
        self._viewer_events.publish(
            "reset", f"{label} (anchor frame restored)."
        )

    async def kick_active_ws(self) -> None:
        """Close the currently-active ws (if any) without attaching a replacement.

        Used by the unified server's cross-kick: when a keyboard session
        takes over, the Quest ws should be dropped (and its render loop go
        idle) so the shared runtime isn't being driven from two sides.

        Close code 4001 (application-defined) tells the Quest browser this
        was a deliberate cross-driver kick — quest.js suppresses its 2 s
        auto-reconnect for that code so the keyboard session isn't
        immediately kicked back. The user comes back via the "Take over"
        button.
        """
        async with self._render_lock:
            previous_ws = self._ws
            self._ws = None
            self._first_action_event.clear()
        # On the WebRTC video transport, also close the video peer
        # connection so it doesn't keep the NAL queue subscribed once the
        # ws (the headset session's control channel) is gone.
        await self._close_video_pc()
        if previous_ws is not None and not previous_ws.closed:
            LOGGER.info("Quest ws kicked by cross-driver takeover.")
            # The keyboard side will publish "driver: keyboard" once its
            # peer connection finishes negotiating; flicker through "idle"
            # is acceptable and matches the brief takeover gap.
            self._viewer_events.publish("driver", "idle")
            with contextlib.suppress(Exception):
                await previous_ws.close(
                    code=4001, message=b"taken over by other driver"
                )

    async def detach_ws(self, ws: web.WebSocketResponse) -> None:
        """Drop the ws reference if it's still the one we own.

        Doesn't acquire the render lock — we just clear the input event so
        the render loop idles after its current chunk finishes streaming.
        """
        if self._ws is ws:
            self._ws = None
            self._first_action_event.clear()
            self._viewer_events.publish("driver", "idle")
            # On the WebRTC transport: drop the video peer connection
            # too so a reconnecting headset always starts a fresh one
            # instead of inheriting a stale, half-torn connection.
            await self._close_video_pc()

    async def handle_message(self, payload: dict[str, Any]) -> None:
        msg_type = payload.get("type")
        if msg_type == "vr_input":
            # Drop input silently during the post-reset cooldown so the
            # anchor frame stays visible. Otherwise the next 11 ms vr_input
            # would wake the render loop and overwrite the anchor before
            # the user could see it.
            if time.monotonic() < self._reset_cooldown_until:
                return
            LOGGER.debug("vr_input %s", payload)
            self._runtime.apply_vr_input(payload)
            self._first_action_event.set()
            return
        if msg_type == "reset":
            await self.reset(source="user")
            return
        if msg_type == "set_scene":
            raw_name = payload.get("name")
            if not isinstance(raw_name, str) or not raw_name:
                LOGGER.warning("set_scene without 'name' from ws")
                return
            scene = self._scenes_by_name.get(raw_name)
            if scene is None:
                LOGGER.warning("Unknown scene requested: %r", raw_name)
                self._viewer_events.publish(
                    "error", f"Unknown scene requested: {raw_name!r}"
                )
                return
            try:
                async with self._render_lock:
                    self._first_action_event.clear()
                    if self._runtime_ready:
                        await self._runtime.set_scene(scene)
                        # Don't drain the marker queue (lockstep with
                        # the NAL queue) — see ``reset`` for the
                        # rationale.
                        initial = self._runtime.initial_frame_chunk()
                        await self._publish_chunk_result(initial)
            except Exception:
                LOGGER.exception("Scene switch to %r failed.", raw_name)
                self._viewer_events.publish(
                    "error", "Scene switch failed. Check server logs for details."
                )
                return
            self._reset_cooldown_until = (
                time.monotonic() + self._reset_cooldown_s
            )
            LOGGER.info(
                "Scene switched to %r. vr_input ignored for %.1fs.",
                scene.name,
                self._reset_cooldown_s,
            )
            self._viewer_events.publish("scene", f"Scene set to {scene.name!r}.")
            return
        if msg_type == "session":
            action = payload.get("action")
            LOGGER.info("session: %s", action)
            if action == "start":
                self._viewer_events.publish("session", "VR session started.")
            elif action == "end":
                self._viewer_events.publish("session", "VR session ended.")
            else:
                self._viewer_events.publish("session", f"session: {action}")
            return
        if msg_type == "latency_echo":
            if _latency_profile_enabled():
                LOGGER.info(
                    "[PERF] browser chunk_id=%s recv_to_load_ms=%.1f load_to_raf_ms=%.1f",
                    payload.get("chunk_id"),
                    float(payload.get("recv_to_load_ms", 0)),
                    float(payload.get("load_to_raf_ms", 0)),
                )
            return
        LOGGER.warning("ws msg type=%r ignored", msg_type)

    async def create_video_answer(
        self, *, offer_sdp: str, offer_type: str
    ) -> dict[str, str]:
        """Complete the WebRTC handshake for the Quest headset's video stream.

        Only valid when this manager was constructed with
        ``video_transport='webrtc'``; raises :class:`RuntimeError`
        otherwise (callers should gate the route accordingly).

        Idempotent across page reloads: closes any prior peer connection
        before negotiating a new one so a refresh on the Quest browser
        doesn't leave a stranded RTC track draining the NAL queue.
        """
        if self._video_track is None:
            raise RuntimeError(
                "Quest video_transport is not 'webrtc'; cannot create "
                "WebRTC video answer. Set vr.video_transport: webrtc in "
                "the YAML config."
            )
        try:
            from aiortc import RTCPeerConnection, RTCSessionDescription
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "aiortc is required for WebRTC signaling. Install aiortc "
                "as part of the cosmosHDreams extras."
            ) from exc

        # Cross-driver takeover: opening a video peer connection means
        # Quest is becoming the active driver. Kick any active keyboard
        # session so only one side is talking to the shared runtime.
        if self.on_take_over is not None:
            with contextlib.suppress(Exception):
                await self.on_take_over()

        # Close any prior peer connection before negotiating a new one.
        await self._close_video_pc()

        pc = RTCPeerConnection()
        pc.addTrack(self._video_track)
        self._video_pc = pc

        @pc.on("connectionstatechange")
        async def _on_state_change() -> None:
            state = pc.connectionState
            if state in {"failed", "disconnected", "closed"}:
                if self._video_pc is pc:
                    await self._close_video_pc()

        try:
            offer = RTCSessionDescription(sdp=offer_sdp, type=offer_type)
            await pc.setRemoteDescription(offer)
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)
            local = pc.localDescription
            if local is None:
                raise RuntimeError(
                    "Peer connection did not produce a local description."
                )
            self._viewer_events.publish("driver", "quest")
            LOGGER.info(
                "Quest WebRTC video peer connection negotiated "
                "(transport=webrtc, track=%s).",
                type(self._video_track).__name__,
            )
            return {"sdp": local.sdp, "type": local.type}
        except Exception:
            LOGGER.exception("Quest WebRTC video negotiation failed.")
            await self._close_video_pc()
            raise

    async def _close_video_pc(self) -> None:
        """Close any active video peer connection. Idempotent."""
        pc = self._video_pc
        if pc is None:
            return
        self._video_pc = None
        with contextlib.suppress(Exception):
            await pc.close()
        if isinstance(self._video_track, CosmoshNvencVideoTrack):
            # Drain markers so a fresh peer connection doesn't immediately
            # pull stale ones.
            self._video_track.drain_pending()

    async def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Wake the render loop so it can see ``_closed`` and exit cleanly.
        self._first_action_event.set()
        if self._render_task is not None and not self._render_task.done():
            self._render_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._render_task
            self._render_task = None
        await self._close_video_pc()
        if self._video_track is not None:
            with contextlib.suppress(Exception):
                await self._video_track.close()
        await self._runtime.close()
        await self._sink.close()

    # ---- render loop ------------------------------------------------------

    async def _render_loop(self) -> None:
        LOGGER.info("Render loop started.")
        latency_logger = _LatencyLogger("quest") if _latency_profile_enabled() else None
        _t_prev_block_end: float | None = None
        # Backpressure cap on the WebRTC marker queue: stop rendering when
        # we're more than ~2 chunks ahead of the RTP sender. Without this,
        # the GPU produces ~120 fps worth of work while aiortc paces output
        # at 30 fps, so the queue grows unbounded over a long rollout and a
        # later reset / scene-switch becomes invisible to the user until
        # the backlog drains.
        max_buffered = 2 * self._runtime.actions_per_chunk
        backpressure_poll_s = 0.05
        try:
            while not self._closed:
                try:
                    await self._first_action_event.wait()
                    if self._closed:
                        break

                    if latency_logger is not None:
                        _t_iter_start = time.perf_counter() * 1000.0

                    if isinstance(self._video_track, CosmoshNvencVideoTrack):
                        while (
                            not self._closed
                            and self._video_track.qsize() >= max_buffered
                        ):
                            await asyncio.sleep(backpressure_poll_s)
                        if self._closed:
                            break
                    async with self._render_lock:
                        if self._closed:
                            break
                        # On the WebRTC transport the runtime can skip
                        # the GPU→CPU sync when no spectator is watching
                        # /video — the headset will receive NAL bytes
                        # directly from the NVENC NAL queue (or the
                        # CosmoshVideoTrack equivalent when running
                        # cpu_libav). On MJPEG transport the sink ALWAYS
                        # needs the tensor, so the gate stays True.
                        need_cpu_chunk = (
                            self.video_transport == "mjpeg"
                            or self._sink.has_subscribers()
                        )
                        # NVENC output is only useful when the Quest WebRTC
                        # video peer connection is open — otherwise NAL
                        # frames go into a queue nothing drains. On MJPEG
                        # transport this is always False; on WebRTC it
                        # flips to True when the browser POSTs
                        # /quest/offer and back to False on disconnect. If
                        # a keyboard client is driving instead, keyboard's
                        # own render loop supplies the default (True) so
                        # its NVENC output still flows.
                        need_nvenc_output = (
                            self.video_transport == "webrtc"
                            and self._video_pc is not None
                        )
                        result = await self._runtime.generate_one_chunk_vr(
                            caller_needs_cpu_chunk=need_cpu_chunk,
                            caller_needs_nvenc_output=need_nvenc_output,
                        )
                        delivery = await self._publish_chunk_result(result)

                    if latency_logger is not None:
                        _t_iter_end = time.perf_counter() * 1000.0
                        gap_ms = (_t_iter_start - _t_prev_block_end) if _t_prev_block_end is not None else None
                        record: dict = {"block": result.chunk_index, "gap_ms": gap_ms}
                        if result.timing:
                            record.update({k: v for k, v in result.timing.items()
                                           if k in ("encode_ms", "diffuse_ms", "decode_ms",
                                                    "finalize_ms", "d2h_ms", "input_age_ms")})
                        if delivery is not None:
                            record.update(delivery)
                        record["mjpeg_drop_rate"] = self._sink.drain_drop_stats()
                        latency_logger.log_block(record)
                        _t_prev_block_end = _t_iter_end
                        ws = self._ws
                        if ws is not None and not ws.closed:
                            try:
                                await ws.send_json({
                                    "type": "frame_ts",
                                    "chunk_id": result.chunk_index,
                                    "server_ms": time.perf_counter() * 1000.0,
                                })
                            except Exception:
                                pass
                except asyncio.CancelledError:
                    raise
                except Exception:
                    LOGGER.exception(
                        "VR chunk render failed; sleeping 1s before retrying."
                    )
                    self._viewer_events.publish(
                        "error", "Render error; retrying in 1s. Check server logs for details."
                    )
                    await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            pass
        finally:
            LOGGER.info("Render loop ended.")
            if latency_logger is not None:
                latency_logger.log_rollout_summary()
                latency_logger.close()

    async def _publish_chunk_result(self, result: Any) -> dict[str, float] | None:
        """Push a chunk to the active video pathways.

        Sends markers to the WebRTC video track (if configured) and
        pushes the CPU tensor to the MJPEG sink (whenever the tensor
        is present — i.e., whenever at least one consumer asked for it
        via ``caller_needs_cpu_chunk``).

        Returns the MJPEG sink's delivery stats
        (``{"jpeg_encode_ms": float, "quest_pacing_ms": float}``) when
        the CPU tensor was pushed, or ``None`` when only the WebRTC
        track was fed. Forwarded to the latency logger by the caller.
        """
        if self._video_track is not None:
            if isinstance(self._video_track, CosmoshNvencVideoTrack):
                # NVENC: NAL bytes are already on the queue; just enqueue
                # the same number of pacing markers.
                #
                # ``is_nvenc_published`` is False whenever the runtime
                # skipped the NVENC encode for this chunk — which is the
                # expected state while no video peer connection is
                # attached (``need_nvenc_output`` gates on
                # ``self._video_pc is not None``; see the render loop).
                # In that state there are no NAL frames on the queue, so
                # there is nothing to pace — skip rather than assert.
                if result.is_nvenc_published:
                    await self._video_track.enqueue_markers(
                        num_frames=result.num_frames
                    )
            else:
                # CPU libav fallback for the WebRTC transport — aiortc's
                # stock encoder will consume each RGB frame from the queue.
                assert result.video_chunk is not None, (
                    "WebRTC CPU track expects a non-None video_chunk."
                )
                await self._video_track.enqueue_chunk(result.video_chunk)
        if result.video_chunk is not None:
            # MJPEG legacy path. Stays cold automatically when nobody is
            # connected to /video, because need_cpu_chunk is False then
            # and video_chunk is None.
            return await self._push_chunk_to_sink(result.video_chunk)
        return None

    async def _push_chunk_to_sink(self, chunk: torch.Tensor) -> dict[str, float]:
        """Encode each frame of a ``[1, 3, T, H, W]`` ``[-1, 1]`` tensor and push at ``fps``.

        Pacing matters because the MJPEG sink is latest-frame-wins: pushing
        all 12 frames back-to-back would only show the last one. We sleep
        until each frame's wall-clock target so encode latency doesn't
        accumulate. For ``T == 1`` (the conditional anchor) this just pushes
        one frame and returns.

        Returns a dict with average per-frame timing:
        ``{"jpeg_encode_ms": float, "quest_pacing_ms": float}``.
        """
        if chunk.ndim != 5 or chunk.shape[0] != 1 or chunk.shape[1] != 3:
            LOGGER.warning("Unexpected chunk shape %s; skipping push.", tuple(chunk.shape))
            return {"jpeg_encode_ms": 0.0, "quest_pacing_ms": 0.0}
        period = 1.0 / float(self.fps)
        t_frames = chunk.shape[2]
        start = time.monotonic()
        encode_times: list[float] = []
        pacing_times: list[float] = []
        for f in range(t_frames):
            # Offload float->uint8 + cv2 JPEG encode to a worker thread.
            # On the asyncio loop this can dominate the 1/fps per-frame
            # budget and force the re-anchor branch below to keep firing.
            jpeg_bytes, enc_ms = await asyncio.to_thread(
                _encode_frame_to_jpeg, chunk[0, :, f], self.jpeg_quality
            )
            encode_times.append(enc_ms)
            if jpeg_bytes is not None:
                await self._sink.push_jpeg(jpeg_bytes)
            target = start + (f + 1) * period
            now = time.monotonic()
            wait_s = target - now
            if wait_s > 0:
                t_sleep_start = time.monotonic()
                await asyncio.sleep(wait_s)
                pacing_times.append((time.monotonic() - t_sleep_start) * 1000.0)
            else:
                pacing_times.append(0.0)
                # Deadline is already in the past — encode + push took
                # longer than ``period``. Without re-anchoring, every
                # remaining frame's ``target`` is also in the past and
                # they all push back-to-back; the sink (latest-frame-wins)
                # then drops all but the last, so the spectator sees a
                # missing chunk worth of motion. Shift ``start`` forward
                # so the next frame's deadline is exactly ``now + period``.
                lag_ms = -wait_s * 1000.0
                if lag_ms > _PACING_LAG_LOG_MS:
                    LOGGER.warning(
                        "Quest push lag: f=%d deadline %.1fms behind walltime; "
                        "re-anchoring (MJPEG sink would otherwise drop frames).",
                        f,
                        lag_ms,
                    )
                start = now - (f + 1) * period
        avg_encode = sum(encode_times) / len(encode_times) if encode_times else 0.0
        avg_pacing = sum(pacing_times) / len(pacing_times) if pacing_times else 0.0
        return {"jpeg_encode_ms": avg_encode, "quest_pacing_ms": avg_pacing}


# ---------------------------------------------------------------------------
# Route handlers.
# ---------------------------------------------------------------------------


async def _ws_handler(request: web.Request) -> web.WebSocketResponse:
    manager: QuestSessionManager = request.app["manager"]
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    peer = request.remote
    LOGGER.info("ws client connected: %s", peer)
    await manager.attach_ws(ws)
    manager.viewer_events.publish("headset", f"Headset connected ({peer}).")
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except json.JSONDecodeError:
                    LOGGER.warning("invalid JSON from %s: %s", peer, msg.data[:120])
                    continue
                if not isinstance(payload, dict):
                    LOGGER.warning("payload not object from %s: %r", peer, payload)
                    continue
                await manager.handle_message(payload)
            elif msg.type == WSMsgType.ERROR:
                LOGGER.error("ws error from %s: %s", peer, ws.exception())
    finally:
        LOGGER.info("ws client disconnected: %s", peer)
        await manager.detach_ws(ws)
        manager.viewer_events.publish("headset", f"Headset disconnected ({peer}).")
    return ws


async def _viewer_events_handler(request: web.Request) -> web.StreamResponse:
    """Server-Sent Events stream of human-readable activity for spectator pages.

    EventSource on the browser side handles reconnect/backoff for free, so
    this handler just needs to keep the stream open and push events as the
    broadcaster produces them. A 15 s comment ping keeps reverse proxies
    and idle-aware browsers from closing the connection during quiet
    periods.
    """
    manager: QuestSessionManager = request.app["manager"]
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            # Disable proxy buffering (nginx, etc.) so events arrive promptly.
            "X-Accel-Buffering": "no",
        },
    )
    await response.prepare(request)
    peer = request.remote
    LOGGER.info("viewer SSE connected: %s", peer)
    try:
        async with manager.viewer_events.subscribe() as q:
            while True:
                try:
                    evt = await asyncio.wait_for(q.get(), timeout=15.0)
                    payload = json.dumps(
                        {
                            "type": evt.type,
                            "message": evt.message,
                            "t_ms": evt.t_ms,
                        }
                    )
                    await response.write(f"data: {payload}\n\n".encode("utf-8"))
                except asyncio.TimeoutError:
                    await response.write(b": ping\n\n")
    except (asyncio.CancelledError, ConnectionResetError, ConnectionAbortedError):
        pass
    finally:
        LOGGER.info("viewer SSE disconnected: %s", peer)
    return response


async def _video_stream_handler(request: web.Request) -> web.StreamResponse:
    manager: QuestSessionManager = request.app["manager"]
    sink = manager.sink
    boundary = "frame"
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": f"multipart/x-mixed-replace; boundary={boundary}",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Connection": "close",
        },
    )
    await response.prepare(request)
    sink.attach_subscriber()
    LOGGER.info(
        "MJPEG client connected: %s (subscribers=%d)",
        request.remote, sink.subscriber_count,
    )
    last_id = 0
    try:
        while True:
            result = await sink.wait_for_frame_after(last_id)
            if result is None:
                break
            last_id, jpeg = result
            header = (
                f"--{boundary}\r\n"
                f"Content-Type: image/jpeg\r\n"
                f"Content-Length: {len(jpeg)}\r\n\r\n"
            ).encode("ascii")
            await response.write(header)
            await response.write(jpeg)
            await response.write(b"\r\n")
    except (asyncio.CancelledError, ConnectionResetError, ConnectionAbortedError):
        pass
    finally:
        sink.detach_subscriber()
        LOGGER.info(
            "MJPEG client disconnected: %s (subscribers=%d)",
            request.remote, sink.subscriber_count,
        )
    return response


# ---------------------------------------------------------------------------
# App wiring.
# ---------------------------------------------------------------------------


def create_app(
    *,
    manager: QuestSessionManager,
    vr_browser_settings: dict[str, Any] | None = None,
) -> web.Application:
    app = web.Application(middlewares=[same_origin_requests])
    app["manager"] = manager
    app["vr_browser_settings"] = vr_browser_settings or {}

    async def quest_page(_: web.Request) -> web.StreamResponse:
        return web.FileResponse(WEB_DIR / "quest.html")

    async def viewer_page(_: web.Request) -> web.StreamResponse:
        return web.FileResponse(WEB_DIR / "viewer.html")

    async def healthz(_: web.Request) -> web.StreamResponse:
        return web.json_response(
            {
                "status": "ok",
                "runtime_ready": manager.runtime_ready,
                "ws_active": manager.has_active_ws,
                "latest_frame_id": manager.sink.latest_id,
            }
        )

    async def vr_config(request: web.Request) -> web.StreamResponse:
        # Browser fetches this on page load to learn which input
        # semantics to apply. Server-side scale knobs aren't included —
        # they're applied after the wire payload lands on the server.
        return web.json_response(request.app["vr_browser_settings"])

    async def admin_reset(request: web.Request) -> web.StreamResponse:
        mgr: QuestSessionManager = request.app["manager"]
        await mgr.reset(source="admin")
        return web.json_response({"ok": True, "driver": "quest"})

    async def quest_offer(request: web.Request) -> web.StreamResponse:
        """WebRTC handshake endpoint for the Quest headset's video stream.

        Available only when ``video_transport='webrtc'``; returns 404
        otherwise so the client can fall back to MJPEG cleanly.
        """
        mgr: QuestSessionManager = request.app["manager"]
        if mgr.video_transport != "webrtc":
            raise web.HTTPNotFound(reason="Quest video transport is not 'webrtc'.")
        try:
            payload = await request.json()
        except Exception as exc:
            raise web.HTTPBadRequest(reason="Expected JSON offer payload.") from exc
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(reason="Offer payload must be a JSON object.")
        sdp = payload.get("sdp")
        offer_type = payload.get("type")
        if not isinstance(sdp, str) or not sdp:
            raise web.HTTPBadRequest(
                reason="Offer payload must include non-empty 'sdp'."
            )
        if not isinstance(offer_type, str) or not offer_type:
            raise web.HTTPBadRequest(
                reason="Offer payload must include non-empty 'type'."
            )
        try:
            answer = await mgr.create_video_answer(
                offer_sdp=sdp, offer_type=offer_type
            )
        except Exception as exc:
            LOGGER.exception("Quest WebRTC offer handling failed.")
            raise web.HTTPInternalServerError(reason="Internal server error") from exc
        return web.json_response(answer)

    async def scenes_list(request: web.Request) -> web.StreamResponse:
        mgr: QuestSessionManager = request.app["manager"]
        return web.json_response(
            {
                "scenes": [
                    {"name": s.name, "start_frame_idx": s.start_frame_idx}
                    for s in mgr.scenes
                ],
                "active": mgr.scenes[0].name if mgr.scenes else None,
            }
        )

    async def on_startup(app: web.Application) -> None:
        await app["manager"].preload_runtime()

    async def on_shutdown(app: web.Application) -> None:
        await app["manager"].shutdown()

    app.router.add_get("/quest", quest_page)
    app.router.add_get("/viewer", viewer_page)
    app.router.add_get("/ws", _ws_handler)
    app.router.add_get("/video", _video_stream_handler)
    app.router.add_get("/viewer_events", _viewer_events_handler)
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/vr_config", vr_config)
    app.router.add_get("/scenes", scenes_list)
    app.router.add_post("/admin/reset", admin_reset)
    app.router.add_post("/quest/offer", quest_offer)
    app.router.add_static("/static/", WEB_DIR, show_index=False)
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    return app


def _make_ssl_context(cert_path: str, key_path: str) -> ssl.SSLContext | None:
    cert = Path(cert_path)
    key = Path(key_path)
    if cert.exists() and key.exists():
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        return ctx
    LOGGER.warning(
        "Cert or key not found (%s, %s) — serving plain HTTP. WebXR will "
        "refuse to start on non-localhost origins. Generate a cert with: "
        "openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out "
        "cert.pem -days 365 -subj '/CN=<your-ip>'",
        cert_path,
        key_path,
    )
    return None


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    cfg = load_yaml_config(args.config)
    scenes = parse_scenes(cfg)
    runtime_config = build_runtime_config(cfg, role="quest", scenes=scenes)
    server_settings = get_server_settings(cfg)
    video_settings = get_video_settings(cfg)
    vr_browser_settings = get_vr_browser_settings(cfg)

    host = args.host or server_settings.get("host", "0.0.0.0")
    port = args.port or int(server_settings.get("port", 8443))
    cert_path = str(server_settings.get("cert", "cert.pem"))
    key_path = str(server_settings.get("key", "key.pem"))
    jpeg_quality = int(video_settings.get("jpeg_quality", 85))

    manager = QuestSessionManager(
        runtime_config=runtime_config,
        fps=runtime_config.fps,
        jpeg_quality=jpeg_quality,
        scenes=scenes,
        video_transport=vr_browser_settings["video_transport"],
    )
    LOGGER.info(
        "Scenes: %s (initial=%r)",
        [s.name for s in scenes],
        scenes[0].name,
    )
    ssl_ctx = _make_ssl_context(cert_path, key_path)
    scheme = "https" if ssl_ctx else "http"
    app = create_app(manager=manager, vr_browser_settings=vr_browser_settings)
    LOGGER.info(
        "VR input semantics: body_relative_translate=%s body_relative_rotation=%s",
        vr_browser_settings["body_relative_translate"],
        vr_browser_settings["body_relative_rotation"],
    )
    LOGGER.info(
        "Quest server listening on %s://%s:%d "
        "(headset: /quest, spectator: /viewer, "
        "ws: /ws, video: /video, events: /viewer_events) — config: %s",
        scheme,
        host,
        port,
        args.config,
    )
    web.run_app(app, host=host, port=port, ssl_context=ssl_ctx)


if __name__ == "__main__":
    main()
