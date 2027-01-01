"""Offline tests for replaying Bedrock tool history with malformed arguments."""

import os
from unittest.mock import patch

import pytest

from crewai.llm import LLM
from crewai.llms.providers.bedrock.completion import BedrockCompletion


def _build_completion() -> BedrockCompletion:
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "test-access-key",
            "AWS_SECRET_ACCESS_KEY": "test-secret-key",
            "AWS_DEFAULT_REGION": "us-east-1",
        },
    ):
        with patch("crewai.llms.providers.bedrock.completion.Session"):
            llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
    assert isinstance(llm, BedrockCompletion)
    return llm


def _tool_call(call_id: str, arguments: object) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "lookup_weather", "arguments": arguments},
    }


def test_malformed_arguments_drop_call_and_matching_result():
    llm = _build_completion()
    messages = [
        {"role": "user", "content": "Compare Paris and Rome"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call("call_bad", '{"city": "Rom'),
                _tool_call("call_good", '{"city": "Paris"}'),
            ],
        },
        {"role": "tool", "tool_call_id": "call_bad", "content": "partial"},
        {"role": "tool", "tool_call_id": "call_good", "content": "cloudy"},
    ]

    formatted, _ = llm._format_messages_for_converse(messages)

    assert formatted == [
        {"role": "user", "content": [{"text": "Compare Paris and Rome"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_good",
                        "name": "lookup_weather",
                        "input": {"city": "Paris"},
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "call_good",
                        "content": [{"text": "cloudy"}],
                    }
                }
            ],
        },
    ]


def test_only_malformed_call_leaves_no_empty_turn_or_orphan_result():
    llm = _build_completion()
    messages = [
        {"role": "user", "content": "Check Rome"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call("call_bad", '{"city": "Rom')],
        },
        {"role": "tool", "tool_call_id": "call_bad", "content": "partial"},
        {"role": "user", "content": "Try Paris instead"},
    ]

    formatted, _ = llm._format_messages_for_converse(messages)

    assert formatted == [
        {
            "role": "user",
            "content": [{"text": "Check Rome"}, {"text": "Try Paris instead"}],
        }
    ]


def test_dropped_call_id_does_not_suppress_later_valid_turn():
    llm = _build_completion()
    messages = [
        {"role": "user", "content": "Check Rome"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call("call_reused", '{"city": "Rom')],
        },
        {"role": "tool", "tool_call_id": "call_reused", "content": "partial"},
        {"role": "assistant", "content": "Retrying."},
        {"role": "user", "content": "Check Paris"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call("call_reused", '{"city": "Paris"}')],
        },
        {"role": "tool", "tool_call_id": "call_reused", "content": "sunny"},
    ]

    formatted, _ = llm._format_messages_for_converse(messages)

    assert formatted == [
        {"role": "user", "content": [{"text": "Check Rome"}]},
        {"role": "assistant", "content": [{"text": "Retrying."}]},
        {"role": "user", "content": [{"text": "Check Paris"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_reused",
                        "name": "lookup_weather",
                        "input": {"city": "Paris"},
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "call_reused",
                        "content": [{"text": "sunny"}],
                    }
                }
            ],
        },
    ]


def test_malformed_call_keeps_accompanying_assistant_text():
    llm = _build_completion()
    messages = [
        {"role": "user", "content": "Check Rome"},
        {
            "role": "assistant",
            "content": "I will check Rome.",
            "tool_calls": [_tool_call("call_bad", '{"city": "Rom')],
        },
        {"role": "tool", "tool_call_id": "call_bad", "content": "partial"},
        {"role": "user", "content": "Try Paris instead"},
    ]

    formatted, _ = llm._format_messages_for_converse(messages)

    assert formatted == [
        {"role": "user", "content": [{"text": "Check Rome"}]},
        {"role": "assistant", "content": [{"text": "I will check Rome."}]},
        {"role": "user", "content": [{"text": "Try Paris instead"}]},
    ]


@pytest.mark.parametrize(
    ("arguments", "expected_input"),
    [
        ('{"city": "Paris"}', {"city": "Paris"}),
        (
            {"city": "Paris", "units": {"temperature": "C"}, "days": [1, 2]},
            {"city": "Paris", "units": {"temperature": "C"}, "days": [1, 2]},
        ),
        ("", {}),
        (None, {}),
        ("{}", {}),
    ],
)
def test_valid_arguments_are_preserved(arguments, expected_input):
    llm = _build_completion()
    messages = [
        {"role": "user", "content": "Check Paris"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call("call_good", arguments)],
        },
        {"role": "tool", "tool_call_id": "call_good", "content": "sunny"},
    ]

    formatted, _ = llm._format_messages_for_converse(messages)

    assert formatted[1]["content"][0]["toolUse"]["input"] == expected_input
    assert formatted[2]["content"][0]["toolResult"]["toolUseId"] == "call_good"


@pytest.mark.parametrize(
    "arguments",
    ['["Paris"]', '"Paris"', "null", "42", ["Paris"]],
)
def test_non_mapping_json_arguments_are_dropped(arguments):
    llm = _build_completion()
    messages = [
        {"role": "user", "content": "Check Paris"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call("call_bad", arguments)],
        },
        {"role": "tool", "tool_call_id": "call_bad", "content": "unexpected"},
    ]

    formatted, _ = llm._format_messages_for_converse(messages)

    assert formatted == [{"role": "user", "content": [{"text": "Check Paris"}]}]


def test_call_replays_malformed_history_offline():
    llm = _build_completion()
    messages = [
        {"role": "user", "content": "Check Rome"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call("call_bad", '{"city": "Rom')],
        },
        {"role": "tool", "tool_call_id": "call_bad", "content": "partial"},
    ]
    response = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Ok."}]}},
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }

    with (
        patch("crewai.llms.base_llm.crewai_event_bus.emit"),
        patch.object(llm._client, "converse", return_value=response) as converse,
    ):
        assert llm.call(messages) == "Ok."

    assert converse.call_args.kwargs["messages"] == [
        {"role": "user", "content": [{"text": "Check Rome"}]}
    ]
