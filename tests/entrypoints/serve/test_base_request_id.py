# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The base-serving request id prefers a non-empty X-Oneapi-Request-Id:
gateways such as Higress/Envoy rewrite X-Request-Id, while user requests
are traced by the Oneapi id."""

import pytest
from starlette.requests import Request

from vllm.entrypoints.serve.engine.serving import BaseServing


def _request(*headers: tuple[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
        }
    )


def test_oneapi_header_wins_over_x_request_id():
    raw = _request(("X-Oneapi-Request-Id", "oneapi-1"), ("X-Request-Id", "gw-1"))
    assert BaseServing._base_request_id(raw, default="d") == "oneapi-1"


@pytest.mark.parametrize("blank", ["", "   ", "\t "])
def test_blank_oneapi_header_falls_back_to_x_request_id(blank):
    raw = _request(("X-Oneapi-Request-Id", blank), ("X-Request-Id", "gw-1"))
    assert BaseServing._base_request_id(raw, default="d") == "gw-1"


def test_oneapi_header_value_is_stripped():
    raw = _request(("X-Oneapi-Request-Id", "  oneapi-1  "))
    assert BaseServing._base_request_id(raw, default="d") == "oneapi-1"


def test_x_request_id_used_without_oneapi_header():
    raw = _request(("X-Request-Id", "gw-1"))
    assert BaseServing._base_request_id(raw, default="d") == "gw-1"


def test_no_headers_uses_default_then_random():
    raw = _request()
    assert BaseServing._base_request_id(raw, default="d") == "d"
    generated = BaseServing._base_request_id(raw)
    assert generated and generated != "d"  # random id, not the empty string
    int(generated, 16)
    assert BaseServing._base_request_id(None, default="d") == "d"
