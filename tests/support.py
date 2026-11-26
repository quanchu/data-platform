"""Deterministic shared model doubles; no provider calls or model downloads."""

import json

from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel


def models(overrides=None):
    overrides = overrides or {}
    calls = []

    def respond(kind):
        def inner(messages, info):
            tool = info.output_tools[0]
            schema = tool.parameters_json_schema
            fields = schema["properties"]
            payload = next(
                json.loads(p.content)
                for m in reversed(messages)
                for p in m.parts
                if isinstance(p, UserPromptPart)
            )
            calls.append((kind, tuple(fields), payload))
            if kind == "generation":
                assert set(fields) in ({"text"}, {"claims"}), fields
                value = (
                    {"text": payload["target_sentence"].strip()}
                    if "text" in fields
                    else {"claims": [payload["clarified_text"].strip()]}
                )
            else:
                assert "text" not in fields and "claims" not in fields, fields
                if "verdict" in fields:
                    value = {"verdict": "fully_verifiable"}
                elif "referential" in fields:
                    value = {
                        "referential": "absent",
                        "structural": "absent",
                        "expand_names": False,
                    }
                else:
                    value = {key: True for key in fields}
            for key in list(value):
                if key in overrides:
                    setting = overrides[key]
                    value[key] = setting(payload) if callable(setting) else setting
            return ModelResponse(
                parts=[ToolCallPart(tool.name, value)], model_name=kind
            )

        return inner

    return (
        FunctionModel(respond("decision")),
        FunctionModel(respond("generation")),
        calls,
    )
