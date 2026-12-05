import json
from typing import Any

import litellm
from pydantic import ValidationError

from eos_core.schemas import PlannedCommand
from eos_core.settings import CoreSettings

litellm.suppress_debug_info = True


class ModelUnavailableError(RuntimeError):
    """The configured model failed without exposing provider request details."""


def _model_name(settings: CoreSettings) -> str:
    if settings.llm_provider == "ollama":
        return f"ollama_chat/{settings.llm_model}"
    return f"{settings.llm_provider}/{settings.llm_model}"


async def _json_completion(
    settings: CoreSettings, messages: list[dict[str, str]]
) -> dict[str, Any]:
    api_key = (
        settings.llm_api_key.get_secret_value()
        if settings.llm_api_key is not None and settings.llm_api_key.get_secret_value()
        else None
    )
    try:
        response = await litellm.acompletion(
            model=_model_name(settings),
            messages=messages,
            api_base=settings.llm_api_base
            if settings.llm_provider == "ollama"
            else None,
            api_key=api_key,
            timeout=settings.llm_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise ModelUnavailableError("The configured model returned no response")
        decoded = json.loads(content)
        if not isinstance(decoded, dict):
            raise ModelUnavailableError("The configured model returned invalid JSON")
        return decoded
    except Exception:
        raise ModelUnavailableError("The configured model request failed") from None


async def plan_command(settings: CoreSettings, intent: str) -> PlannedCommand:
    result = await _json_completion(
        settings,
        [
            {
                "role": "system",
                "content": (
                    "Convert the user's request to exactly one safe workspace command. "
                    "Return JSON with command and args only, in exactly this shape: "
                    '{"command": "create_file", "args": ["notes/todo.txt"]}. '
                    "args is always a JSON list holding exactly one relative "
                    "workspace path, with no leading slash. Allowed commands: "
                    "read_file, create_file, create_directory. Never propose shell "
                    "commands, deletion, privileged actions, file contents, or paths "
                    "outside the workspace."
                ),
            },
            {"role": "user", "content": intent},
        ],
    )
    try:
        return PlannedCommand.model_validate(result)
    except ValidationError:
        raise ModelUnavailableError(
            "The configured model returned an invalid plan"
        ) from None


async def review_execution(
    settings: CoreSettings,
    *,
    command: str,
    risk_class: str,
    exit_code: int,
    output_bytes: int,
    output_sha256: str,
) -> bool:
    result = await _json_completion(
        settings,
        [
            {
                "role": "system",
                "content": (
                    "Review the execution metadata only. Return JSON with one boolean "
                    "field accepted. Do not request or infer file contents."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "command": command,
                        "risk_class": risk_class,
                        "exit_code": exit_code,
                        "output_bytes": output_bytes,
                        "output_sha256": output_sha256,
                    },
                    sort_keys=True,
                ),
            },
        ],
    )
    accepted = result.get("accepted")
    if type(accepted) is not bool:
        raise ModelUnavailableError("The configured model returned an invalid review")
    return accepted
