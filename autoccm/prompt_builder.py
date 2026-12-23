"""Pure functions that turn validated requests and history into chat messages."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Literal

from .contracts import DeviceCodeRequest, JoinFunctionSpec
from .models import GeneratedDeviceCode
from .prompts import (
    P_CodeSearch_Template,
    P_Device_Fix_Template,
    P_Device_System_Template,
    P_IDF_Rules,
    P_JF_MisleadingBehavior_Template,
    P_JF_RuntimeError_Template,
    P_JF_Template,
    P_ODF_Rules,
    P_Sandbox_Imports,
    P_Sandbox_Rules,
    P_SpecificationSearch_Template,
)
from .storage import DeviceRecord, JoinFunctionRecord

Messages = list[dict[str, str]]


def device_signature(kind: str, function_name: str) -> str:
    return f"def {function_name}():" if kind == "IDF" else f"def {function_name}(data: list):"


def build_device_messages(
    request: DeviceCodeRequest,
    history: Sequence[DeviceRecord] = (),
    error: str = "",
) -> Messages:
    """Build the generation conversation, or a fix conversation when history is given.

    The first user turn is rebuilt from the current request, so history never
    has to keep a copy of the prompt or of the caller's references.
    """
    messages: Messages = [
        {"role": "system", "content": _device_system_prompt(request)},
        {"role": "user", "content": _device_request_prompt(request)},
    ]
    for index, record in enumerate(history):
        if index:
            messages.append({"role": "user", "content": P_Device_Fix_Template.format(error=record.error)})
        messages.append({"role": "assistant", "content": _device_answer(record.code)})
    if history:
        messages.append({"role": "user", "content": P_Device_Fix_Template.format(error=error)})
    return messages


def _device_system_prompt(request: DeviceCodeRequest) -> str:
    sandbox = []
    if request.constraints.allowed_builtins:
        sandbox.append(P_Sandbox_Rules.format(builtins=", ".join(request.constraints.allowed_builtins)))
    if request.constraints.allowed_imports:
        sandbox.append(P_Sandbox_Imports.format(imports=", ".join(request.constraints.allowed_imports)))
    return P_Device_System_Template.format(
        target=request.target,
        signature=device_signature(request.feature.kind, request.feature.function_name),
        direction_rules=P_IDF_Rules if request.feature.kind == "IDF" else P_ODF_Rules,
        sandbox_rules="\n".join(sandbox),
    ).replace("\n\n\n", "\n\n")


def _device_request_prompt(request: DeviceCodeRequest) -> str:
    payload = {
        "model": request.model,
        "feature": request.feature.model_dump(mode="json"),
        "behavior": request.behavior,
        "references": [item.model_dump(mode="json") for item in request.references],
        "source_urls": list(request.source_urls),
    }
    return "Request data as JSON:\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _device_answer(code: GeneratedDeviceCode) -> str:
    return json.dumps(
        {
            "function_source": code.function_source,
            "module_imports": code.module_imports,
            "python_packages": list(code.python_packages),
            "missing_connection_info": [{"name": name, "hint": hint} for name, hint in code.missing_connection_info],
            "invalid_behavior": "",
        },
        ensure_ascii=False,
    )


def build_search_messages(device: str, search_type: Literal["code", "spec"]) -> Messages:
    template = P_CodeSearch_Template if search_type == "code" else P_SpecificationSearch_Template
    return [{"role": "user", "content": template.format(device=device)}]


def build_join_function_messages(
    spec: JoinFunctionSpec,
    history: Sequence[JoinFunctionRecord] = (),
    error: str = "",
    error_type: Literal["runtime_error", "misleading_behavior"] = "runtime_error",
) -> Messages:
    messages: Messages = [
        {
            "role": "user",
            "content": P_JF_Template.format(
                parameter_description=spec.parameter_description,
                behavior_description=spec.behavior_description,
            ),
        }
    ]
    for index, record in enumerate(history):
        if index:
            messages.append(_join_fix_turn(history[index - 1].code, record.error, record.error_type))
        messages.append({"role": "assistant", "content": f"```python\n{record.code}\n```"})
    if history:
        messages.append(_join_fix_turn(history[-1].code, error, error_type))
    return messages


def _join_fix_turn(code: str, error: str, error_type: str) -> dict[str, str]:
    template = P_JF_MisleadingBehavior_Template if error_type == "misleading_behavior" else P_JF_RuntimeError_Template
    return {"role": "user", "content": template.format(function_code=code, error_msg=error)}
