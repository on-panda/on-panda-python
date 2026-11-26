"""Iterative tool-based correction, with policy candidates recorded as Panda dialogs."""

import json
import time
from contextlib import ExitStack, closing
from copy import deepcopy
from uuid import uuid4

import mximport
import mxlm

with mximport.inpkg():
    from .correction_call.best_of_n_judge import best_of_n_judge
    from .correction_call.trajectory import (
        apply_correct_once,
        build_initial_cm_traj,
        policy_prompt_length,
        render_dialog,
        response_template,
        shared_dialog_prefix,
    )
    from .far_correction_utils import FindAndReplaceCorrectionAdapter


def _panda_dialog(messages, tools, operation, policy_chat, policy_responses=None):
    if operation:
        operation.update(
            time=time.time_ns() // 1_000_000,
            on_policy=True,
            chat_config={
                k: v
                for k, v in policy_chat.default_kwargs.items()
                if k in ("model", "temperature", "top_p", "max_tokens")
            },
        )
    dialog = dict(
        messages=deepcopy(messages),
        tools=deepcopy(tools),
        operations=[operation] if operation else [],
        annotate=dict(is_good=False),
    )
    if policy_responses:
        dialog["policy_responses"] = policy_responses
    return dialog


def _generate_new_dialog(messages, tools, policy_chat):
    rollout = policy_chat(dict(messages=messages, tools=tools), return_traj=True)
    return _panda_dialog(
        rollout["trajectory"]["messages"],
        tools,
        dict(operator="generate_new", is_new_generated=True, message_index=-1),
        policy_chat,
        policy_responses=[rollout["response"]],
    )


def _dialog_feedback(dialogs, key, scope, note, **render_options):
    ancestors = []
    operations = dialogs[key]["operations"]
    while operations and "parent" in operations[0]:
        parent = int(operations[0]["parent"])
        ancestors.append(parent)
        operations = dialogs[parent]["operations"]
    content = render_dialog(dialogs[key], key, ancestors[::-1], scope, **render_options)
    content[0]["text"] = (
        f"<correcting_prompt>\n{note}\n</correcting_prompt>\n\n" + content[0]["text"]
    )
    return content[0]["text"] if len(content) == 1 else content


def _drive_policy_turns(turns):
    """Run each yielded policy tool batch locally and return the generator's final result."""
    with closing(turns):
        responses = None
        while True:
            try:
                policy = turns.send(responses)
            except StopIteration as done:
                return done.value
            responses = policy.run_agentic_loop(auto_approve_run_num=1, max_turns=1)[
                "responses"
            ]


class CorrectingAgent:
    """One correction conversation per run and one judge session per comparison.

    Each correct_once review adds a correction summary to the reviewed dialog's
    annotate.customs. Only an applied edit has an applied field. A new dialog's
    policy_responses contains just the raw replies that generated it, if any.
    best_of_n_trajectories lists judge trajectories in order, or is empty if no
    comparison ran. Each participating dialog has its score in annotate.customs.
    """

    def __init__(
        self,
        cm_chat,
        max_replacement_tokens,
        correction_scope="last_assistant",
        base_cm_traj=None,
        tool_name_to_call=None,
        max_correction_attempts=5,
    ):
        assert max_replacement_tokens >= 1, "max_replacement_tokens must be at least 1"
        self.cm_chat = cm_chat
        self.max_replacement_tokens = max_replacement_tokens
        self.correction_scope = correction_scope
        self.base_cm_traj = base_cm_traj
        self.tool_name_to_call = tool_name_to_call
        self.max_correction_attempts = max_correction_attempts

    def correct(
        self, correcting_session, dialogs, tool_content=None, *, selectable_keys=None
    ):
        """Request one correct_once decision and log it on the dialog it evaluates."""
        result = correcting_session.run_agentic_loop(
            new_messages=(
                None
                if tool_content is None
                else [dict(role="tool", content=tool_content)]
            )
        )
        calls = correcting_session.pending_tool_calls
        assert len(calls) == 1 and calls[0]["function"]["name"] == "correct_once", (
            "Expected one correct_once call",
            calls,
        )
        key = max(dialogs)
        arguments_text = calls[0]["function"]["arguments"]
        feedback = None
        try:
            arguments = json.loads(arguments_text)
        except json.JSONDecodeError as error:
            arguments = arguments_text
            feedback = f"correct_once 的参数不是有效的 JSON：{error}"
        else:
            if not isinstance(arguments, dict):
                feedback = "correct_once 的参数必须是 JSON 对象"
        if feedback is None:
            key = arguments.get("dialog_key", key)
            if type(key) is not int or key not in dialogs:
                feedback = f"dialog_key={key!r} 不存在"
            elif selectable_keys is not None and key not in selectable_keys:
                # TODO: Allow relabeling an archived dialog's is_good, but never editing its messages.
                feedback = f"dialog_key={key} 在本轮不可选择、编辑或评价"
            if feedback:
                feedback += f"，可选值：{list(dialogs if selectable_keys is None else selectable_keys)}"
                key = None
            elif missing := {"is_good", "justification"} - arguments.keys():
                feedback = "correct_once 缺少必填参数：" + "、".join(sorted(missing))
            elif not isinstance(arguments["is_good"], bool):
                feedback = "correct_once 的 is_good 必须是布尔值 true 或 false"

        if feedback:
            applied = dict(
                messages_location=dict(
                    invalid_arguments=True,
                    not_found=True,
                    match_num=0,
                    find_feedback=feedback,
                )
            )
        else:
            applied = (
                dict(messages_location=dict(is_good=True))
                if arguments["is_good"] is True
                else apply_correct_once(dialogs[key], arguments)
            )
            dialogs[key]["annotate"]["is_good"] = arguments["is_good"]
        record = dict(
            arguments=arguments,
            messages_location=applied["messages_location"],
            responses=result["responses"],
        )
        if key is not None:
            dialogs[key].setdefault("agent_corrections", []).append(record)
        return dict(
            dialog_key=key,
            correction=record,
            partial_messages=applied.get("partial_messages"),
        )

    def correct_and_rollout(
        self,
        correcting_session,
        dialogs,
        policy_chat,
        adapter_policy,
        tool_content=None,
        *,
        allow_rollout=True,
        selectable_keys=None,
    ):
        """Retry invalid arguments or a missed location and create at most one candidate."""
        reviews = []
        for _ in range(self.max_correction_attempts):
            decision = self.correct(
                correcting_session,
                dialogs,
                tool_content,
                selectable_keys=selectable_keys,
            )
            key, record = decision["dialog_key"], decision["correction"]
            review = {"arguments": record["arguments"]}
            if key is not None:
                reviews.append((key, review))
            location = record["messages_location"]
            # A final review still needs a valid verdict, but not a usable edit location.
            if not location.get("not_found") or (
                not allow_rollout and not location.get("invalid_arguments")
            ):
                break
            tool_content = (
                f"<correcting_prompt>\n{location['find_feedback']}。请重新提交 correct_once。\n"
                "</correcting_prompt>"
            )

        if key is None:
            key = max(dialogs)
        parent = dialogs[key]
        if location.get("is_good") or not allow_rollout:
            return dict(
                dialog_key=key,
                reviews=reviews,
                corrected_messages=parent["messages"],
                is_good=bool(location.get("is_good")),
                find_feedback=location.get("find_feedback")
                if location.get("not_found")
                else None,
                tool_content=None,
            )
        tools = parent["tools"]
        child = max(dialogs) + 1
        continuation_prefix = None
        if location.get("not_found"):
            rejected_message = None
            child_dialog = _generate_new_dialog(
                parent["messages"][:-1], tools, policy_chat
            )
            note = (
                f"- {location['find_feedback']}。未应用 replacement_text。\n"
                f"- policy model 已基于 dialog_key={key} 重新生成本轮 assistant 答复。"
            )
        else:
            fork = location["path_keys"][0]
            rejected_message = parent["messages"][fork]
            truncated = adapter_policy.truncate_partial_messages(
                parent["messages"],
                decision["partial_messages"],
                tools=tools,
            )
            messages = truncated["partial_messages"]
            record["truncated_continue_prefix"] = response_template.apply(messages[-1])[
                "templated_prompt"
            ]
            note = (
                f"- 已在 dialog_key={key} 的 assistant 消息（index={fork + 1}）中定位到修改位置。\n"
                f"- 系统按 max_replacement_tokens={self.max_replacement_tokens} 截取 replacement_text。"
            )
            if fork < policy_prompt_length(parent["messages"]):
                note += "\n- 修改点之后的历史消息已截断。以下只展示分叉处的新答复，尚未执行它的工具调用。"
            policy_responses = None
            if messages[-1].get("finish_reason") not in ("stop", "tool_calls"):
                continuation_prefix = record["truncated_continue_prefix"]
                note += "下方先示意续写起点，再展示 policy model 续写后的答复。"
                rollout = policy_chat(
                    dict(messages=messages, tools=tools),
                    return_traj=True,
                    continue_final_message=True,
                    skip_special_tokens=False,
                )
                messages = rollout["trajectory"]["messages"]
                policy_responses = [rollout["response"]]
            else:
                note += "replacement_text 已结束本条消息，未请求 policy model 续写。"
            operation = dict(
                operator="continue_with_input",
                is_prompt_modified=fork < policy_prompt_length(parent["messages"]),
                continue_with_input=dict(input_patch=truncated["replacement"]),
            )
            child_dialog = _panda_dialog(
                messages, tools, operation, policy_chat, policy_responses
            )
            prefix = truncated["truncated_prefix"]
            review["applied"] = {
                "continue_prefix": prefix if len(prefix) <= 40 else "..." + prefix[-40:],
                "policy_model_name": policy_chat.model,
                "policy_tokenizer": adapter_policy.tokenizer.name_or_path,
                "max_replacement_tokens": adapter_policy.max_replacement_tokens,
                "corrected_dialog_key": child,
            }
        child_dialog["operations"][0]["parent"] = str(key)
        dialogs[child] = child_dialog
        record["corrected_dialog_key"] = child
        return dict(
            dialog_key=child,
            reviews=reviews,
            corrected_messages=child_dialog["messages"],
            tool_content=_dialog_feedback(
                dialogs,
                child,
                self.correction_scope,
                note,
                last_turn_only=True,
                rejected_message=rejected_message,
                continuation_prefix=continuation_prefix,
            ),
        )

    def iterative_correction_till_good(
        self, policy_session, extra_context=None, max_rollouts=5, iid_sampling=False
    ):
        """Standalone till_good entry point with the same per-call CM history."""
        result = self.iterative_correction(
            policy_session,
            extra_context,
            rollout_num=max_rollouts,
            iid_sampling=iid_sampling,
        )
        return {
            ("max_rollouts" if k == "rollout_num" else k): v for k, v in result.items()
        }

    def iterative_correction(
        self,
        policy_session,
        extra_context=None,
        rollout_num=5,
        mode="till_good",
        iid_sampling=False,
    ):
        """Review candidates for one policy turn without changing the policy session.

        With scope 'all', a historical edit forks at that assistant. Later tool
        calls are neither executed nor replayed.
        """
        return _drive_policy_turns(
            self._policy_turns(
                policy_session,
                extra_context,
                rollout_num,
                mode,
                iid_sampling,
                single_turn=True,
            )
        )

    def run_policy_loop(
        self,
        policy_session,
        extra_context=None,
        rollout_num=5,
        mode="till_good",
        iid_sampling=False,
    ):
        """Review a policy's actions and execute selected tool calls in the open session.

        rollout_num counts the first draft, corrections and independent samples.
        A new tool round gets a dialog snapshot but does not spend a trajectory slot.
        candidate_dialog_keys lists branch tips, not those intermediate snapshots.
        With last_assistant, best_of_n instead ranks N replies per round; pass_at_k is unsupported.
        With after_last_user, independent roots need equivalent isolated environments;
        adopting a different executed tool history requires the host's restore hook.
        A winner is adopted as judged, even if it has pending calls. Without a winner
        (pass_at_k), all sampling runs on clones and the caller's session is unchanged.
        """
        return _drive_policy_turns(
            self._policy_turns(
                policy_session, extra_context, rollout_num, mode, iid_sampling
            )
        )

    def _policy_turns(
        self,
        policy_session,
        extra_context=None,
        rollout_num=5,
        mode="till_good",
        iid_sampling=False,
        *,
        single_turn=False,
    ):
        """Yield the selected session before executing its pending policy tools.

        Send back the policy loop's responses after it adds the tool results and one
        new reply to that session. Return the correction result when sampling is finished.
        """
        if mode not in ("till_good", "best_of_n", "pass_at_k"):
            raise ValueError(f"Unknown iterative_correction mode: {mode}")
        scope = self.correction_scope
        if single_turn:
            if not iid_sampling and mode != "till_good":
                assert scope == "last_assistant", (
                    f"{mode} requires correction_scope='last_assistant'"
                )
        else:
            assert scope in ("last_assistant", "after_last_user"), scope
            if mode == "pass_at_k" and scope == "last_assistant":
                raise ValueError(
                    "run_policy_loop pass_at_k requires correction_scope='after_last_user'"
                )
        assert rollout_num > 0 and self.max_correction_attempts > 0
        whole_trajectory = not single_turn and scope == "after_last_user"
        per_turn_batch = not whole_trajectory and mode != "till_good"
        initial = (
            policy_session.clone() if whole_trajectory and mode != "till_good" else None
        )
        result = dict(
            iterative_correction_mode=mode,
            correction_scope=scope,
            policy_model_name=policy_session.chat_api.model,
            policy_name_or_path=policy_session.chat_api.name_or_path,
            correcting_model_name=self.cm_chat.model,
            rollout_num=rollout_num,
            best_of_n_trajectories=[],
        )
        with ExitStack() as sessions:
            policy = (
                sessions.enter_context(initial.clone())
                if whole_trajectory and mode == "pass_at_k"
                else policy_session
            )
            messages = policy.trajectory["messages"]
            tools = policy.trajectory.get("tools", [])
            first = (
                _panda_dialog(messages, tools, {}, policy.chat_api)
                if messages[-1]["role"] == "assistant"
                else _generate_new_dialog(messages, tools, policy.chat_api)
            )
            dialogs = {1: first}
            branch_tips = [1]
            turn_first = key = 1
            cm_traj = build_initial_cm_traj(
                first, self.base_cm_traj, extra_context, None if iid_sampling else scope
            )
            cm = sessions.enter_context(
                mxlm.AgentSession(self.cm_chat, cm_traj, self.tool_name_to_call)
            )
            if not iid_sampling:
                adapter_policy = FindAndReplaceCorrectionAdapter(
                    tokenizer=policy.chat_api.name_or_path,
                    response_template=policy.chat_api.response_template,
                    max_replacement_tokens=self.max_replacement_tokens,
                )
            tool_content = None

            # Identify executions, not payloads: two isolated calls may both return "ok".
            initial_tool_runs = (0,) * sum(m["role"] == "tool" for m in messages)
            tool_runs = {1: initial_tool_runs}
            session_tool_runs = {}

            def adopt(session, key):
                dialog = dialogs[key]
                if session_tool_runs.get(id(session), initial_tool_runs) != tool_runs[key]:
                    session.restore(dialog)
                session_tool_runs[id(session)] = tool_runs[key]
                session.trajectory["messages"] = deepcopy(dialog["messages"])
                session.trajectory["loop_finish_reason"] = (
                    "tool_calls"
                    if session.pending_tool_calls
                    else dialog["messages"][-1].get("finish_reason", "stop")
                )

            def select(keys):
                candidates = {str(k): dialogs[k] for k in keys}
                if mode == "pass_at_k":
                    shared_dialog_prefix(
                        candidates,
                        "after_last_user" if whole_trajectory else "last_assistant",
                    )
                    return None
                choice = best_of_n_judge(
                    self.cm_chat,
                    dict(dialogs=candidates),
                    extra_context=extra_context,
                    trajectory_scope=whole_trajectory,
                )
                result["best_of_n_trajectories"].append(choice["trajectory"])
                return int(choice["best_dialog_key"])

            while True:
                turn_keys = range(turn_first, max(dialogs) + 1)
                allow_rollout = (
                    len(turn_keys if per_turn_batch else branch_tips) < rollout_num
                )
                if not iid_sampling:
                    selectable = None
                    if not single_turn:
                        if not per_turn_batch and not allow_rollout:
                            # Finish the branch that occupied the last trajectory slot.
                            selectable = [key]
                        elif scope == "last_assistant":
                            selectable = turn_keys
                    step = self.correct_and_rollout(
                        cm,
                        dialogs,
                        policy.chat_api,
                        adapter_policy,
                        tool_content,
                        allow_rollout=allow_rollout,
                        selectable_keys=selectable,
                    )
                    for reviewed_key, review in step["reviews"]:
                        summary = {
                            "arguments": review["arguments"],
                            "correcting_model_name": self.cm_chat.model,
                            "correcting_mode": f"{mode}@{rollout_num}, scope: {scope}",
                        }
                        if "applied" in review:
                            summary["applied"] = review["applied"]
                        text = json.dumps(summary, ensure_ascii=False, indent=2)
                        dialogs[reviewed_key]["annotate"].setdefault("customs", []).append(
                            {"name": "correction", "type": "text", "text": text}
                        )
                    key, tool_content = step["dialog_key"], step["tool_content"]
                    if tool_content is not None:
                        operation = dialogs[key]["operations"][0]
                        tool_runs[key] = tool_runs[int(operation["parent"])]
                        if operation.get("is_prompt_modified"):
                            kept = sum(
                                m["role"] == "tool" for m in dialogs[key]["messages"]
                            )
                            tool_runs[key] = tool_runs[key][:kept]
                        branch_tips.append(key)
                        continue
                    if step["is_good"]:
                        verdict = f"dialog_key={key} 已判 is_good=true，上一轮评审已归档。"
                    else:
                        verdict = f"dialog_key={key} 未判好，本轮候选名额已用尽，未再生成分支。"
                    if step.get("find_feedback"):
                        verdict += f" 原因：{step['find_feedback']}"

                if per_turn_batch and allow_rollout:
                    # Independent replies in this round start before its first assistant.
                    messages = dialogs[turn_first]["messages"]
                else:
                    if per_turn_batch:
                        key = select(turn_keys)
                        if not single_turn:
                            branch_tips = [key]  # Only this round's winner is executed.
                    if single_turn:
                        break
                    adopt(policy, key)
                    pending_calls = policy.pending_tool_calls
                    if pending_calls:
                        responses = yield policy
                        messages = policy.trajectory["messages"]
                        assert messages[-1]["role"] == "assistant", (
                            "Expected one policy reply after tool execution"
                        )
                        child = max(dialogs) + 1
                        tool_runs[child] = tool_runs[key] + (child,) * len(
                            pending_calls
                        )
                        session_tool_runs[id(policy)] = tool_runs[child]
                        dialogs[child] = _panda_dialog(
                            messages,
                            policy.trajectory.get("tools", []),
                            dict(
                                operator="start_new_round",
                                parent=str(key),
                                is_prompt_modified=True,
                            ),
                            policy.chat_api,
                            policy_responses=responses,
                        )
                        if key in branch_tips:
                            branch_tips[branch_tips.index(key)] = child
                        else:
                            # Resampling a continuation of an old snapshot is a fork, not a forward step.
                            branch_tips.append(child)
                        if not iid_sampling:
                            reply_start = policy_prompt_length(messages)
                            action_index = next(
                                i for i in reversed(range(reply_start))
                                if messages[i]["role"] == "assistant"
                            )
                            selection = (
                                f"从 {list(turn_keys)} 中选择了 dialog_key={key} 的轨迹"
                                if per_turn_batch
                                else f"沿 dialog_key={key} 的轨迹"
                            )
                            note = (
                                f"- {verdict}\n- 随后，系统{selection}继续生成，并执行了其 tool_calls。"
                                "以下依次是对应的 assistant 动作、工具结果和新的 policy 答复。"
                            )
                            if scope == "last_assistant":
                                indices = ", ".join(
                                    str(i + 1)
                                    for i in range(reply_start, len(messages))
                                )
                                note += (
                                    "\n- 此前各轮的 correction 范围已失效，旧 dialog_key 不可选择。"
                                    f'现在只可修改或评价本轮的新 assistant（dialog_key="{child}", index="{indices}"）。'
                                )
                            tool_content = _dialog_feedback(
                                dialogs, child, scope, note,
                                start_index=action_index,
                                previous_message=dialogs[key]["messages"][-1],
                            )
                        turn_first = key = child
                        continue
                    if policy.trajectory["loop_finish_reason"] != "stop":
                        raise ValueError(
                            f"Expected policy stop or tool_calls, got {policy.trajectory['loop_finish_reason']!r}"
                        )
                    if not (whole_trajectory and mode != "till_good" and allow_rollout):
                        break
                    policy = sessions.enter_context(initial.clone())
                    messages = first["messages"]

                new_key = max(dialogs) + 1
                prompt_length = policy_prompt_length(messages)
                dialogs[new_key] = _generate_new_dialog(
                    messages[:prompt_length],
                    policy.trajectory.get("tools", []),
                    policy.chat_api,
                )
                tool_runs[new_key] = (
                    tool_runs[turn_first] if per_turn_batch else initial_tool_runs
                )
                if per_turn_batch and turn_first != 1:
                    dialogs[new_key]["operations"][0]["parent"] = dialogs[turn_first][
                        "operations"
                    ][0]["parent"]
                branch_tips.append(new_key)
                if not iid_sampling:
                    note = (
                        f"- {verdict}\n"
                        f"- 以下是从原 policy prompt 独立生成的新答复（dialog_key={new_key}）。"
                        "从这条新答复开始，用 correct_once 纠正不妥之处，满意后提交 is_good=true。"
                    )
                    tool_content = _dialog_feedback(
                        dialogs,
                        new_key,
                        scope,
                        note,
                        start_index=max(0, prompt_length - 1),
                        previous_message=messages[prompt_length - 1]
                        if prompt_length
                        else None,
                    )
                key = new_key

            if not iid_sampling:
                cm.trajectory["messages"].append(
                    dict(
                        role="tool",
                        name="correct_once",
                        tool_call_id=cm.pending_tool_calls[0]["id"],
                        content=verdict,
                    )
                )
                cm.trajectory.pop("loop_finish_reason", None)
            result["correcting_trajectory"] = {
                k: deepcopy(cm.trajectory[k])
                for k in ("messages", "tools", "loop_finish_reason")
                if k in cm.trajectory
            }
            if whole_trajectory and mode != "till_good":
                key = select(branch_tips)
                if key is not None:
                    adopt(policy_session, key)

        if mode != "pass_at_k":
            result.update(dialog_key=key, corrected_messages=dialogs[key]["messages"])
        if not single_turn:
            result["candidate_dialog_keys"] = branch_tips
        result["panda_json"] = dict(
            version="2.0",
            uuid=str(uuid4()),
            update_time=time.time_ns() // 1_000_000,
            dialogs={str(k): v for k, v in dialogs.items()},
        )
        return result


if __name__ == "__main__":
    import boxx
    from boxx import tree
    from onpanda.correcting_model.correcting_model import (
        build_correcting_model_with_policy,
    )
    from onpanda.test_utils import get_test_trajectories, tool_name_to_call

    config = build_correcting_model_with_policy()
    trajectory = get_test_trajectories("bad_argument_arg2")
    agent = CorrectingAgent(
        cm_chat=config["cm_chat"],
        max_replacement_tokens=config["adapter_policy"].max_replacement_tokens,
    )
    with mxlm.AgentSession(
        config["chat_policy"], trajectory, tool_name_to_call=tool_name_to_call
    ) as policy_session:
        corrected = agent.run_policy_loop(
            policy_session,
            extra_context="Pay attention to the second argument.",
            rollout_num=3,
            mode="best_of_n",
        )
    panda_json = corrected["panda_json"]
    correcting_trajectory = corrected["correcting_trajectory"]
    tree(corrected)

    tmp_prefix = f"/tmp/{boxx.localTimeStr()}"
    print("Save to:", tmp_prefix + ".corrected.json")
    boxx.savejson(corrected, tmp_prefix + ".corrected.json")
    boxx.savejson(correcting_trajectory, tmp_prefix + ".correcting.panda.json")
    boxx.savejson(panda_json, tmp_prefix + ".policy.panda.json")
    boxx.savejson(corrected["best_of_n_trajectories"][-1], tmp_prefix + ".best_of_n.panda.json")
