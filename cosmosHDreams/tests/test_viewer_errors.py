# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU-only failure-path tests for viewer event confidentiality."""

import ast
import asyncio
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

pytestmark = pytest.mark.ci_cpu


def _quest_method(name):
    # Compile the actual method with fake runtime collaborators rather than importing
    # the server's CUDA, OpenCV, model, and codec dependency graph into CPU CI.
    path = Path(__file__).parents[1] / "cosmosHDreams/webrtc/server_quest.py"
    source = ast.parse(path.read_text())
    manager = next(
        node
        for node in source.body
        if isinstance(node, ast.ClassDef) and node.name == "QuestSessionManager"
    )
    method = next(
        node
        for node in manager.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == name
    )
    module = ast.parse("from __future__ import annotations")
    module.body.append(method)
    namespace = {
        "asyncio": asyncio,
        "time": time,
        "LOGGER": logging.getLogger("viewer-error-regression"),
        "_latency_profile_enabled": lambda: False,
        "CosmoshNvencVideoTrack": type("UnusedVideoTrack", (), {}),
    }
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.asyncio
async def test_scene_failure_details_stay_in_server_logs(caplog):
    """Keep scene exception details in logs while emitting a useful generic event."""
    secret = "/private/checkpoints/patient-demo/model.safetensors"
    runtime = SimpleNamespace(set_scene=AsyncMock(side_effect=ValueError(secret)))
    events = Mock()
    manager = SimpleNamespace(
        _runtime=runtime,
        _viewer_events=events,
        _scenes_by_name={"demo": SimpleNamespace(name="demo")},
        _render_lock=asyncio.Lock(),
        _first_action_event=asyncio.Event(),
        _runtime_ready=True,
    )
    await _quest_method("handle_message")(
        manager, {"type": "set_scene", "name": "demo"}
    )
    events.publish.assert_called_once_with(
        "error", "Scene switch failed. Check server logs for details."
    )
    assert secret in caplog.text
    assert secret not in str(events.publish.call_args_list)


@pytest.mark.asyncio
async def test_render_failure_details_stay_in_server_logs(caplog):
    """Preserve render diagnostics server-side without broadcasting them to viewers."""
    secret = "/private/checkpoints/patient-demo/render-config.yaml"
    runtime = SimpleNamespace(
        actions_per_chunk=1,
        generate_one_chunk_vr=AsyncMock(side_effect=ValueError(secret)),
    )
    events = Mock()
    manager = SimpleNamespace(
        _runtime=runtime,
        _viewer_events=events,
        _render_lock=asyncio.Lock(),
        _first_action_event=asyncio.Event(),
        _video_track=None,
        _sink=None,
        video_transport="mjpeg",
        _closed=False,
    )

    def stop_after_error(*_):
        manager._closed = True

    events.publish.side_effect = stop_after_error
    manager._first_action_event.set()
    await _quest_method("_render_loop")(manager)
    events.publish.assert_called_once_with(
        "error", "Render error; retrying in 1s. Check server logs for details."
    )
    assert secret in caplog.text
    assert secret not in str(events.publish.call_args_list)
