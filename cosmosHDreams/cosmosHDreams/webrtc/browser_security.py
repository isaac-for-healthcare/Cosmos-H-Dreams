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

"""Same-origin browser request protection for the demo servers."""

from collections.abc import Awaitable, Callable

from aiohttp import web
from yarl import URL


@web.middleware
async def same_origin_requests(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Reject foreign browser origins while preserving native demo clients.

    Requests without browser origin metadata remain available to local tools.
    This check does not authenticate clients or replace network isolation.
    """
    origins = request.headers.getall("Origin", [])
    if origins:
        try:
            origin = URL(origins[0])
            valid = (
                len(origins) == 1
                and origin.scheme in {"http", "https"}
                and origin.user is None
                and origin.raw_path == "/"
                and not origin.query_string
                and not origin.fragment
                and origin.host is not None
                and (origin.scheme, origin.host, origin.port)
                == (request.scheme, request.url.host, request.url.port)
            )
        except ValueError:
            valid = False
        if not valid:
            raise web.HTTPForbidden(
                reason="Cross-origin browser requests are not allowed."
            )
    elif request.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}:
        raise web.HTTPForbidden(reason="Cross-origin browser requests are not allowed.")
    return await handler(request)
