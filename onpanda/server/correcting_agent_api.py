r"""OpenAI-compatible chat completions backed by CorrectingAgent.

    python -m onpanda.server.correcting_agent_api --base_url http://localhost:9200/v1 \
        --exp_root ./experiment --default_url_config chat.model@tool-calling-cm,max_replacement_tokens@1

POST to /correcting_agent/v1/chat/completions, or override options on the route:
    /correcting_agent/mode@pass_at_k,eval_name@demo,rollout_num@3/v1/chat/completions

Options: model, name_or_path (policy tokenizer/template), rollout_num (5), mode
(till_good, best_of_n, pass_at_k), iid_sampling, eval_name, allow_repeat,
rerun_bypass, max_replacement_tokens (1), max_correction_attempts (5),
correction_scope (last_assistant only; ignored for IID), exp_root, and run_id.

Under exp_root, put per-task hints in extra_context/[subdir/]<prompt_hash>.extra.json.
Set its extra_context_content field to a string or a list of OpenAI content items.
Hash the messages through the last user/system (inclusive); with nonempty tools,
hash [messages, tools] instead. Use mxlm.hash_object_sha256_base64, then URL-quote
with safe="" for the filename. With run_id, only extra_context/by_run_id/<run_id>.extra.json
is looked up, at request time. Use a string ID like run-001: mxlm parses URL values
such as 001 and true as numbers and booleans. run_id is not supported with pass_at_k.

Each correction writes log files under eval_log/<eval_name>/, mirroring the
matched hint's relative path (just <prompt_hash> if no hint matched).
eval_name defaults to default_eval and is required for pass_at_k.
Use a new eval_name when changing grading or sampling settings.

Set name_or_path explicitly to continue policy reasoning or tool calls.
chat.model and chat sampling options configure the CM, which defaults to the policy
model/upstream. Only server configuration may set CM connection details, base_cm_traj
(including tool_configs), or tool executors.

As on the legacy route, iterative_correction in the response holds the run log
(or a cached-candidate notice). All modes use a single correcting_trajectory
(messages, CM tool schemas and optional loop_finish_reason, not live sessions or tool_configs).
"""

import json
import os
import warnings
from itertools import count
from pathlib import Path
from urllib.parse import quote

import mxlm

from onpanda.correcting_model.correction_call.trajectory import policy_prompt_length
from onpanda.server.iterative_correction_api import (
    _create_correction_app,
    _prompt_hash,
    _serve,
)

_URL_OPTIONS = {
    "model",
    "name_or_path",
    "rollout_num",
    "mode",
    "iid_sampling",
    "eval_name",
    "allow_repeat",
    "rerun_bypass",
    "max_replacement_tokens",
    "max_correction_attempts",
    "correction_scope",
    "exp_root",
    "run_id",
    "chat",
}
_CHAT_OPTIONS = {
    "model",
    "name_or_path",
    "is_reasoning",
    "reasoning_key",
    "temperature",
    "max_tokens",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "reasoning_effort",
}


def _exp_root(value):
    if value is None:
        value = (
            "."
            if Path("eval_log").is_dir() or Path("extra_context").is_dir()
            else "/tmp/agent_correcting_api"
        )
    return Path(value).expanduser().resolve()


_EXTRA_CONTEXT_PATHS = {}


def _index_extra_context(directory):
    paths = {}
    duplicates = 0
    for parent, dirs, files in os.walk(directory):
        if Path(parent) == directory and "by_run_id" in dirs:
            dirs.remove("by_run_id")
        dirs.sort()
        for name in files:
            if name.endswith(".extra.json"):
                key = name.removesuffix(".extra.json")
                if key in paths:
                    duplicates += 1
                else:
                    paths[key] = Path(parent, name)
    if duplicates:
        warnings.warn(
            f"Ignored {duplicates} duplicate prompt hash file(s) under {directory}"
        )
    _EXTRA_CONTEXT_PATHS[directory] = paths


def get_extra_context(url_config, prompt):
    """Look up a chat request's hint and return its extensionless relative log prefix."""
    directory = _exp_root(url_config.get("exp_root")) / "extra_context"
    messages = prompt["messages"]
    end = len(messages)
    while end and messages[end - 1]["role"] not in ("user", "system"):
        end -= 1
    prompt_hash = quote(_prompt_hash(messages[:end], prompt.get("tools")), safe="")
    if url_config.get("run_id") is not None:
        path = directory / "by_run_id" / f"{url_config['run_id']}.extra.json"
        if not path.is_file():
            path = None
    else:
        if directory not in _EXTRA_CONTEXT_PATHS:
            _index_extra_context(directory)
        path = _EXTRA_CONTEXT_PATHS[directory].get(prompt_hash)
    if path is None:
        return dict(extra_context_content=None, relative_prefix=prompt_hash)
    with path.open(encoding="utf-8") as f:
        return dict(
            extra_context_content=json.load(f)["extra_context_content"],
            relative_prefix=path.relative_to(directory)
            .as_posix()
            .removesuffix(".extra.json"),
        )


def _validate_request(body, url_config):
    # Untrusted routes cannot redirect credentials, install tools or configure a local client.
    chat = url_config.get("chat", {})
    if (
        url_config.keys() - _URL_OPTIONS
        or not isinstance(chat, dict)
        or chat.keys() - _CHAT_OPTIONS
    ):
        raise ValueError(
            "Unsupported correcting_agent URL option; configure CM connections/tools on the server"
        )
    if {"base_cm_traj", "tool_configs", "tool_name_to_call"}.intersection(body):
        raise ValueError("Only server configuration can supply tool executors")
    tools = body.get("tools") or []
    if not isinstance(tools, list) or any(
        not isinstance(tool, dict) or tool.get("type") != "function" for tool in tools
    ):
        raise ValueError("Policy tools must be function schemas")


def _prompt_message(message):
    """Ignore only the CM's computed scope marker when comparing policy histories."""
    message = dict(message)
    sidecar = dict(message.pop("sidecar", {}))
    correction = dict(sidecar.pop("correction", {}))
    correction.pop("_correction_area", None)
    if correction:
        sidecar["correction"] = correction
    if sidecar:
        message["sidecar"] = sidecar
    return message


def _completion_for(prompt, candidate):
    if (
        candidate[-1].get("role") != "assistant"
        or [_prompt_message(m) for m in candidate[: policy_prompt_length(candidate)]]
        != prompt
    ):
        raise ValueError(
            "Cannot return a historical-turn fork as the completion of this prompt"
        )
    return candidate[-1]


def _run_correction(config, chat_policy, messages, tools, **options):
    from onpanda.correcting_model.correcting_agent import CorrectingAgent

    correction_scope = config.get("correction_scope", "last_assistant")
    if not options.get("iid_sampling") and correction_scope != "last_assistant":
        raise ValueError("Chat completions require correction_scope='last_assistant'")

    chat = dict(config.get("chat", {}))
    chat.setdefault("model", chat_policy.model)
    chat.setdefault("base_url", chat_policy.base_url)
    # A separate CM upstream must have its own configured key, not the caller's bearer.
    same_upstream = chat["base_url"].rstrip("/") == chat_policy.base_url.rstrip("/")
    chat.setdefault("api_key", chat_policy.api_key if same_upstream else "no-key")
    agent = CorrectingAgent(
        cm_chat=mxlm.ChatAPI(**chat),
        max_replacement_tokens=int(config.get("max_replacement_tokens", 1)),
        correction_scope=correction_scope,
        max_correction_attempts=int(config.get("max_correction_attempts", 5)),
        base_cm_traj=config.get("base_cm_traj"),
        tool_name_to_call=config.get("tool_name_to_call"),
    )
    policy_traj = {"messages": messages}
    if tools is not None:
        policy_traj["tools"] = tools
    context = get_extra_context(config, policy_traj)
    with mxlm.AgentSession(chat_policy, policy_traj) as policy:
        corrected = agent.iterative_correction(
            policy, extra_context=context["extra_context_content"], **options
        )

    prompt = [_prompt_message(m) for m in messages[: policy_prompt_length(messages)]]
    if options["mode"] == "pass_at_k":
        histories = (d["messages"] for d in corrected["panda_json"]["dialogs"].values())
    else:
        histories = [corrected["corrected_messages"]]
    candidates = [_completion_for(prompt, candidate) for candidate in histories]

    eval_name = str(config.get("eval_name") or "default_eval")
    prefix = (
        _exp_root(config["exp_root"])
        / "eval_log"
        / eval_name
        / context["relative_prefix"]
    )
    prefix.parent.mkdir(parents=True, exist_ok=True)
    eval_config = dict(config, **options, eval_name=eval_name)
    eval_config.pop("tool_name_to_call", None)
    eval_config["chat"] = {
        k: v for k, v in chat.items() if k not in ("api_key", "parser")
    }
    eval_log = dict(
        corrected=corrected,
        config=eval_config,
        policy_config=chat_policy.default_kwargs,
    )
    for idx in count():
        stem = f"{prefix}.idx{idx}"
        try:
            with open(stem + ".eval.json", "x", encoding="utf-8") as f:
                json.dump(eval_log, f, ensure_ascii=False, indent=2)
        except FileExistsError:
            continue
        break
    for suffix, key in (
        ("correcting", "correcting_trajectory"),
        ("policy", "panda_json"),
    ):
        with open(f"{stem}.{suffix}.panda.json", "x", encoding="utf-8") as f:
            json.dump(corrected[key], f, ensure_ascii=False, indent=2)
    return corrected, candidates


def create_onpanda_app(
    base_url, api_key, cli_config, disable_auth=False, exp_root=None
):
    if "extra_context" in cli_config:
        raise ValueError(
            "Provide per-task hints via extra_context/*.extra.json files, not URL config"
        )
    root = _exp_root(exp_root if exp_root is not None else cli_config.get("exp_root"))
    _index_extra_context(root / "extra_context")
    return _create_correction_app(
        base_url,
        api_key,
        dict(cli_config, exp_root=str(root)),
        disable_auth,
        log_dir=None,
        hijack_path="correcting_agent",
        run_correction=_run_correction,
        validate_request=_validate_request,
    )


if __name__ == "__main__":
    _serve(
        create_onpanda_app,
        "correcting_agent",
        __doc__,
        "rollout_num@3,chat.model@tool-calling-cm,max_replacement_tokens@1",
    )
