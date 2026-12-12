"""A tool's argument schema is checked once, not on every call.

jsonschema.validate checks the schema itself against the JSON Schema meta-schema
before it checks the arguments. At the MCP boundary that was 2.55 ms of the 2.60 ms
a store call spent on validation, paid again on every call for a schema that does
not change; the batch route and the gateways paid it the same way. These tests pin
both halves: what a schema refuses is still refused, with the message
jsonschema.validate gives, and a schema already in use is not checked again.
"""

import json

import jsonschema
import pytest
from mcp import types

from cpersona import server

SESSION = "tool-schema-validators"


async def _call(name: str, arguments: dict) -> types.CallToolResult:
    handler = server.registry.server.request_handlers[types.CallToolRequest]
    request = types.CallToolRequest(
        method="tools/call",
        params=types.CallToolRequestParams(name=name, arguments=arguments),
    )
    return (await handler(request)).root


@pytest.fixture
def schema_checks(monkeypatch):
    """Every schema checked against the meta-schema while the test runs."""
    # The tool schemas name no $schema, so jsonschema reads them as its latest draft;
    # counting that draft's checks is what makes an empty list mean something.
    assert all(
        jsonschema.validators.validator_for(tool.inputSchema) is jsonschema.Draft202012Validator
        for tool in server.registry._tools
    )
    checks = []
    check = jsonschema.Draft202012Validator.check_schema.__func__

    def counting(cls, schema, *args, **kwargs):
        checks.append(schema)
        return check(cls, schema, *args, **kwargs)

    monkeypatch.setattr(jsonschema.Draft202012Validator, "check_schema", classmethod(counting))
    return checks


@pytest.mark.asyncio
async def test_a_tool_called_again_is_not_checked_again(schema_checks):
    first = await _call("persistence_status", {"session_key": SESSION})
    schema_checks.clear()
    again = [await _call("persistence_status", {"session_key": SESSION}) for _ in range(3)]
    assert [result.isError for result in [first, *again]] == [False] * 4
    assert schema_checks == []


@pytest.mark.asyncio
async def test_a_gateway_operation_called_again_is_not_checked_again(schema_checks):
    call = {"op": "persistence_status", "args": {"session_key": SESSION}}
    first = await _call("read_ops", call)
    schema_checks.clear()
    again = [await _call("read_ops", call) for _ in range(3)]
    bodies = [json.loads(result.content[0].text) for result in [first, *again]]
    assert all("error" not in body for body in bodies), bodies
    assert schema_checks == []


def test_the_batch_route_does_not_check_a_schema_again(schema_checks):
    arguments = {"agent_id": "a", "content": "x"}
    assert server._tool_schema_refusal("store", arguments) is None
    schema_checks.clear()
    assert [server._tool_schema_refusal("store", arguments) for _ in range(3)] == [None] * 3
    assert schema_checks == []


@pytest.mark.asyncio
async def test_a_schema_in_use_still_takes_an_integral_float_and_refuses_a_fraction():
    try:
        accepted = await _call("pause_persistence", {"ttl_seconds": 60.0, "session_key": SESSION})
    finally:
        await _call("resume_persistence", {"session_key": SESSION})
    refused = await _call("pause_persistence", {"ttl_seconds": 2.5, "session_key": SESSION})
    assert accepted.isError is False
    assert json.loads(accepted.content[0].text)["ttl_seconds"] == 60
    assert refused.isError is True
    assert refused.content[0].text.startswith("Input validation error"), refused.content[0].text


@pytest.mark.asyncio
async def test_a_gateway_schema_in_use_still_refuses():
    await _call("read_ops", {"op": "persistence_status", "args": {"session_key": SESSION}})
    refused = json.loads((await _call("read_ops", {"op": "persistence_status", "args": {"session_key": 5}})).content[0].text)
    assert refused["ok"] is False
    assert "does not take these arguments" in refused["error"], refused


def test_a_batch_refusal_names_what_jsonschema_validate_names():
    server._tool_schema_refusal("store", {"agent_id": "a", "content": "x"})
    arguments = {"agent_id": "a", "content": 5}
    with pytest.raises(jsonschema.ValidationError) as expected:
        jsonschema.validate(instance=arguments, schema=server._TOOLS_BY_NAME["store"].inputSchema)
    assert server._tool_schema_refusal("store", arguments) == expected.value.message


def test_each_schema_gets_its_own_answer_and_the_cache_stays_bounded():
    for n in range(2 * server._SCHEMA_VALIDATORS_MAX):
        schema = {"type": "integer", "maximum": n}
        assert server._schema_refusal(schema, n) is None
        assert server._schema_refusal(schema, n + 1) is not None
    assert len(server._SCHEMA_VALIDATORS) <= server._SCHEMA_VALIDATORS_MAX


def test_an_invalid_schema_is_still_an_error():
    with pytest.raises(jsonschema.SchemaError):
        server._schema_refusal({"type": "no such type"}, 1)
