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

"""CPU-only browser-origin request and WebSocket regression tests."""

import pytest
from aiohttp import WSServerHandshakeError, web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from cosmosHDreams.webrtc.browser_security import same_origin_requests
from multidict import CIMultiDict

pytestmark = pytest.mark.ci_cpu


async def _client(calls):
    async def reset(request):
        calls.append(await request.text())
        return web.json_response({"ok": True})

    async def socket(request):
        calls.append("websocket")
        response = web.WebSocketResponse()
        await response.prepare(request)
        await response.send_str("ready")
        await response.close()
        return response

    app = web.Application(middlewares=[same_origin_requests])
    app.router.add_post("/admin/reset", reset)
    app.router.add_get("/ws", socket)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["", '{"sdp":"offer","type":"offer"}'])
async def test_foreign_simple_post_never_reaches_handler(body):
    """Block simple POSTs even when the browser does not perform a preflight."""
    calls = []
    async with await _client(calls) as client:
        response = await client.post(
            "/admin/reset",
            data=body,
            headers={
                "Origin": "https://attacker.example",
                "Content-Type": "text/plain",
            },
        )
        assert response.status == 403
        assert calls == []


@pytest.mark.asyncio
async def test_same_origin_and_native_posts_remain_available():
    """Keep browser UI requests and native demo tools usable without credentials."""
    calls = []
    async with await _client(calls) as client:
        origin = str(client.make_url("/").origin())
        for headers in ({"Origin": origin}, {}):
            response = await client.post(
                "/admin/reset", json={"reset": True}, headers=headers
            )
            assert response.status == 200
        assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("site", ["cross-site", "same-site"])
async def test_foreign_fetch_metadata_without_origin_is_rejected(site):
    """Reject browser requests that explicitly identify a different origin."""
    calls = []
    async with await _client(calls) as client:
        response = await client.post("/admin/reset", headers={"Sec-Fetch-Site": site})
        assert response.status == 403
        assert calls == []


@pytest.mark.asyncio
async def test_foreign_websocket_is_rejected_before_upgrade():
    """Prevent foreign pages from claiming the demo's controller connection."""
    calls = []
    async with await _client(calls) as client:
        with pytest.raises(WSServerHandshakeError) as error:
            await client.ws_connect("/ws", origin="https://attacker.example")
        assert error.value.status == 403
        assert calls == []
        async with await client.ws_connect(
            "/ws", origin=str(client.make_url("/").origin())
        ) as ws:
            assert (await ws.receive()).data == "ready"
        assert calls == ["websocket"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin",
    [
        "null",
        "",
        "not-an-origin",
        "https://demo.example:8443",
        "http://demo.example:8444",
        "http://other.example:8443",
        "http://user@demo.example:8443",
        "http://demo.example:8443/path",
        "http://demo.example:8443?query=yes",
        "http://demo.example:8443#fragment",
        "http://[invalid",
    ],
)
async def test_opaque_malformed_and_different_origins_are_rejected(origin):
    """Check the scheme, host, port, and full origin syntax before dispatch."""
    request = make_mocked_request(
        "POST", "/admin/reset", headers={"Host": "demo.example:8443", "Origin": origin}
    )

    async def handler(_):
        pytest.fail("A rejected origin reached the handler")

    with pytest.raises(web.HTTPForbidden):
        await same_origin_requests(request, handler)


@pytest.mark.asyncio
async def test_duplicate_origins_are_rejected():
    """Reject ambiguous Origin headers rather than choosing one of them."""
    headers = CIMultiDict(
        [
            ("Host", "demo.example"),
            ("Origin", "http://demo.example"),
            ("Origin", "https://attacker.example"),
        ]
    )
    request = make_mocked_request("POST", "/admin/reset", headers=headers)

    async def handler(_):
        pytest.fail("Duplicate origins reached the handler")

    with pytest.raises(web.HTTPForbidden):
        await same_origin_requests(request, handler)


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["http://demo.example", "http://DEMO.EXAMPLE:80"])
async def test_equivalent_default_port_origins_are_allowed(origin):
    """Normalize browser origins without rejecting equivalent host and port forms."""
    request = make_mocked_request(
        "POST", "/admin/reset", headers={"Host": "demo.example", "Origin": origin}
    )

    async def handler(_):
        return web.Response(text="ok")

    response = await same_origin_requests(request, handler)
    assert response.status == 200
