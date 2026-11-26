"""Render policy dialogs for the correcting model and apply a correct_once decision."""

import json
from copy import deepcopy
from os.path import commonprefix

import mximport
from mxlm.response_templates import (
    CorrectionCallResponseTemplate,
    build_messages_location,
)

with mximport.inpkg():
    from .schema import correct_once_tool_cn, system_prompt_cn


response_template = CorrectionCallResponseTemplate()
_PREVIEW_EDGE_CHARS = 28


def _excerpt(text):
    if len(text) <= 2 * _PREVIEW_EDGE_CHARS:
        return text
    return text[:_PREVIEW_EDGE_CHARS] + "......" + text[-_PREVIEW_EDGE_CHARS:]


def append_extra_context(content, extra_context):
    """Append per-policy text or OpenAI content items to a rendered CM user message."""
    if extra_context is None:
        return
    content[-1]["text"] += "\n\n<correcting_prompt>\n## 本轮 Correcting 的补充信息\n"
    if isinstance(extra_context, list):
        content.extend(deepcopy(extra_context))
        content.append(dict(type="text", text="\n</correcting_prompt>"))
    else:
        content[-1]["text"] += extra_context + "\n</correcting_prompt>"


def build_initial_cm_traj(
    policy_traj,
    base_cm_traj=None,
    extra_context=None,
    correction_scope="last_assistant",
):
    """Build the initial CM trajectory for dialog 1, marking its correction scope in place.

    If base_cm_traj declares correct_once in tools or tool_configs, keep its tools
    and system messages as supplied. Otherwise add the default tool and prompt.
    extra_context is optional per-policy text or a list of content items.
    """

    cm_traj = deepcopy(base_cm_traj) if base_cm_traj is not None else {}
    messages = cm_traj.setdefault("messages", [])
    if not any(
        tool.get("function", {}).get("name") == "correct_once"
        for field in ("tools", "tool_configs")
        for tool in cm_traj.get(field, [])
    ):
        marker = "<correcting_prompt>"
        for message in messages:
            if message["role"] != "system":
                continue
            if isinstance(message["content"], str):
                if marker not in message["content"]:
                    message["content"] = marker + "\n" + message["content"]
            elif not any(
                item["type"] == "text" and marker in item["text"]
                for item in message["content"]
            ):
                message["content"].insert(0, dict(type="text", text=marker + "\n"))
        messages.insert(0, dict(role="system", content=system_prompt_cn))
        cm_traj.setdefault("tool_configs", []).append(
            dict(deepcopy(correct_once_tool_cn), require_approval="always")
        )
        if "tools" in cm_traj:
            cm_traj["tools"].append(deepcopy(correct_once_tool_cn))

    text = ""
    if policy_traj.get("tools"):
        text += (
            "### Tool Schemas for Policy Model Only\n```json\n"
            + json.dumps(policy_traj["tools"], ensure_ascii=False, indent=2)
            + "\n```\n这些工具只属于 policy model，供评估参考，不是让 correcting model 调用的工具。\n\n"
        )
    cm_content = render_dialog(policy_traj, 1, [], correction_scope)
    cm_content[0]["text"] = text + "### Policy Model Messages\n" + cm_content[0]["text"]
    append_extra_context(cm_content, extra_context)
    messages.append(dict(role="user", content=cm_content))
    return cm_traj


def _render_body(message, index, template=response_template):
    """Render a message body and retain its anchor mapping."""
    assert "reasoning_content" not in message, (
        "Convert reasoning_content to reasoning before rendering"
    )
    # Every candidate is displayed as complete, including a length-limited response.
    template_message = dict(message, finish_reason="stop")
    if message["role"] != "assistant" and isinstance(message.get("content"), list):
        template_message["content"] = ""
    applied = template.apply(template_message)
    # mxlm anchors a body without mapped channels at the start of empty content.
    template_message.setdefault("content", "")
    return dict(applied, message=template_message, message_index=index)


def policy_prompt_length(messages, correction_scope="last_assistant"):
    """Return the shared prefix length for a reply or a whole user turn."""
    for i in reversed(range(len(messages))):
        role = messages[i]["role"]
        if correction_scope == "after_last_user":
            if role in ("user", "system"):
                return i + 1
        elif role != "assistant":
            return i + 1
    return 0


def shared_dialog_prefix(dialogs, correction_scope):
    """Return the shared message prefix for a batch of candidate dialogs."""
    messages = (dialog["messages"] for dialog in dialogs.values())
    first = next(messages)
    prefix = first[: policy_prompt_length(first, correction_scope)]
    assert all(
        ms[: policy_prompt_length(ms, correction_scope)] == prefix for ms in messages
    ), "Candidates must share the same message prefix"
    return prefix


def render_dialog(
    policy_traj,
    dialog_key=None,
    ancestor_keys=None,
    correction_scope=None,
    *,
    template=response_template,
    start_index=0,
    previous_message=None,
    last_turn_only=False,
    rejected_message=None,
    continuation_prefix=None,
):
    """Mark the full snapshot and render its suffix, keeping original message indices.

    The preview is sliced from the child at the approximate continuation boundary.
    When omitting history, show the last assistant for a child or the full new turn for a root.
    previous_message is the executed action or last shared prompt message to excerpt
    at start_index. Media in the excerpt becomes text placeholders; the stored
    message and its correction scope are unchanged.
    last_assistant covers the last consecutive group of assistant messages.
    A scope of None clears old correction marks without marking new ones.
    Omit dialog_key or ancestor_keys to leave that attribute out of the header.
    The template supplies the namespace and all message-body tags; it defaults to CM.
    """
    messages = policy_traj["messages"]
    assert correction_scope in (
        "last_assistant",
        "after_last_user",
        "all",
        None,
    ), correction_scope
    area_start = len(messages) if correction_scope is None else 0
    if correction_scope == "after_last_user":
        area_start = policy_prompt_length(messages, correction_scope)
    elif correction_scope == "last_assistant":
        area_start = next(
            i
            for i in reversed(range(len(messages)))
            if messages[i]["role"] == "assistant"
        )
        while area_start and messages[area_start - 1]["role"] == "assistant":
            area_start -= 1
    namespace = template.namespace
    dialog = f"<{namespace}dialog"
    if dialog_key is not None:
        dialog += f' key="{dialog_key}"'
    if ancestor_keys is not None:
        dialog += f' ancestor_keys="{json.dumps(ancestor_keys)}"'
    start = start_index
    if last_turn_only or rejected_message is not None:
        if not messages or messages[-1]["role"] != "assistant":
            raise ValueError(
                "Expected a final assistant message for last-turn rendering"
            )
        start = (
            policy_prompt_length(messages)
            if last_turn_only and not ancestor_keys
            else len(messages) - 1
        )
    if start:
        dialog += ' prefix_omitted="true"'
    parts = [dialog + ">\n"]
    tool_names = {}
    for index, message in enumerate(messages):
        correction = message.get("sidecar", {}).get("correction", {})
        correction.pop("_correction_area", None)
        if (
            message["role"] == "assistant"
            and index >= area_start
            and not correction.get("ignore")
        ):
            correction = message.setdefault("sidecar", {}).setdefault("correction", {})
            correction["_correction_area"] = True
        for call in message.get("tool_calls") or []:
            if call.get("id") and call.get("function", {}).get("name"):
                tool_names[call["id"]] = call["function"]["name"]
        if index < start:
            continue
        if index != start:
            parts.append("\n__________\n")
        attrs = f'role="{message["role"]}" index="{index + 1}"'
        if message["role"] == "tool":
            call_id = message.get("tool_call_id")
            name = message.get("name") or tool_names.get(call_id)
            if name is not None:
                attrs += f' name="{name}"'
            if call_id is not None:
                attrs += f' tool_call_id="{call_id}"'
        preview = previous_message is not None and index == start
        if correction.get("_correction_area"):
            attrs += ' correction="1"'
        elif preview and message["role"] == "assistant":
            attrs += ' correction="0"'
        if preview:
            attrs += ' context_only="true"'
            message = previous_message
        body = _render_body(message, index, template)
        text = body["templated_prompt"]
        if preview:
            # Only field bodies follow '>'; names and IDs are mapped inside tag attributes.
            # Work backwards so that shortening one field preserves all earlier offsets.
            for mapping in reversed(body["key_path_prompt_mapping"]):
                left, right = mapping["text_start"], mapping["text_end"]
                if right - left > 2 * _PREVIEW_EDGE_CHARS and text[left - 1] == ">":
                    text = text[:left] + _excerpt(text[left:right]) + text[right:]
        if rejected_message is not None:
            bodies = [
                text,
                _render_body(rejected_message, index, template)["templated_prompt"],
            ]
            if continuation_prefix is not None:
                continuation_prefix = text[: len(continuation_prefix)]
                bodies.append(continuation_prefix)
            shared = commonprefix(bodies)
            tail = shared.encode("utf-8")[-50:].decode("utf-8", errors="ignore")
            if len(tail) < len(shared):
                attrs += ' prefix_omitted="true"'
                tail = "......" + tail
                text = tail + text[len(shared) :]
            if continuation_prefix is not None:
                excerpt = tail + continuation_prefix[len(shared) :]
                parts.insert(
                    0,
                    f"<continuation_prefix_tail>{excerpt}</continuation_prefix_tail>\n\n",
                )
        parts.append(f"<{namespace}message {attrs}>\n")
        if message["role"] != "assistant" and isinstance(message.get("content"), list):
            # _render_body leaves the content slot empty; an earlier field may now be shorter.
            offset = text.rindex(template.content_end_marker)
            parts.append(text[:offset])
            for item in message["content"]:
                if item["type"] == "text":
                    parts.append(_excerpt(item["text"]) if preview else item["text"])
                else:
                    parts.append(f"[{item['type']} placeholder]" if preview else item)
            text = text[offset:]
        parts.append(text)
    parts.append(f"\n</{namespace}dialog>")

    cm_content = []
    text = ""
    for part in parts:
        if isinstance(part, str):
            text += part
        else:
            if text:
                cm_content.append(dict(type="text", text=text))
                text = ""
            cm_content.append(deepcopy(part))
    if text:
        cm_content.append(dict(type="text", text=text))
    return cm_content


def apply_correct_once(policy_traj, arguments):
    """Fork a marked dialog at the end of the selected left anchor in CM text space."""
    if arguments.get("is_good") is not False:
        raise ValueError("apply_correct_once expects is_good=false")

    def not_found(feedback, match_num=0):
        return dict(
            messages_location=dict(
                not_found=True, match_num=match_num, find_feedback=feedback
            )
        )

    left = arguments.get("location_left", "")
    right = arguments.get("location_right")
    location_index = arguments.get("location_index", 0)
    replacement = arguments.get("replacement_text")
    if not isinstance(left, str) or not isinstance(right, str) or not right:
        return not_found(
            "location_left 和 location_right 必须是字符串，且 location_right 不能为空"
        )
    if type(location_index) is not int:
        return not_found("location_index 必须是整数")
    if not isinstance(replacement, str):
        return not_found("replacement_text 必须是字符串")

    messages = policy_traj["messages"]
    anchor = left + right
    matches = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or not message.get("sidecar", {}).get(
            "correction", {}
        ).get("_correction_area"):
            continue
        body = _render_body(message, index)
        text = body["templated_prompt"]
        pos = text.find(anchor)
        while pos != -1:
            matches.append((body, pos + len(left)))
            pos = text.find(anchor, pos + 1)
    if not matches:
        return not_found(
            "在可修改的 assistant 消息中找不到与 location_left + location_right 匹配的连续原文"
        )
    if not -len(matches) <= location_index < len(matches):
        return not_found(
            f"共匹配到 {len(matches)} 处，location_index={location_index} 超出范围",
            len(matches),
        )

    body, fork = matches[location_index]
    index = body["message_index"]
    messages_location = dict(
        build_messages_location(body, fork),
        match_num=len(matches),
        find_feedback="matched",
    )
    history = deepcopy(messages[:index])
    partial_message = response_template.parse(
        body["templated_prompt"][:fork] + replacement,
        messages=history,
        tools=policy_traj.get("tools"),
    )
    return dict(
        messages_location=messages_location,
        partial_messages=history + [dict(role="assistant") | partial_message],
    )


if __name__ == "__main__":
    from mxlm import AgentSession, ChatAPI
    from boxx import tree

    policy_traj = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "caption",
                    "description": "Submit a caption for the image.",
                    "parameters": {
                        "type": "object",
                        "properties": {"caption": {"type": "string"}},
                        "required": ["caption"],
                    },
                },
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Call caption twice to describe this image.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {  #  Image.new("RGB", (8, 8), "red")
                            "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP8z4AdMOEQH6QSAM1BAQ/oQeJvAAAAAElFTkSuQmCC"
                        },
                    },
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "caption-1",
                        "type": "function",
                        "function": {
                            "name": "caption",
                            "arguments": '{"caption": "A red image."}',
                        },
                    },
                    {
                        "id": "caption-2",
                        "type": "function",
                        "function": {
                            "name": "caption",
                            "arguments": '{"caption": "It is a black image."}',
                        },
                    },
                ],
                "finish_reason": "tool_calls",
            },
        ],
    }
    cm_traj = build_initial_cm_traj(policy_traj)
    with AgentSession(ChatAPI.free_api(stream=False), cm_traj) as agent:
        loop_res = agent.run_agentic_loop()
    tree(loop_res)
    cm_response = loop_res["trajectory"]["messages"][-1]
    print(cm_response)
