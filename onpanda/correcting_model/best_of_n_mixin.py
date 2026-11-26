#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 23 16:56:53 2025

@author: DIYer22
"""

import mximport

with mximport.inpkg():
    from .correction_call.best_of_n_judge import _run_judge_session
    from .correction_call.trajectory import shared_dialog_prefix


class BestOfNMixin:
    def compute_is_good_score(
        self,
        messages,
    ):
        messages_clean = [
            {k: msg[k] for k in msg if k not in ["token_level", "correction"]}
            for msg in messages
        ]
        is_good_msgs = self.adapter.build_correction_data_from_token_level(
            messages_clean, is_good=True
        )
        # prefill prmpt_logprobs to get is_good probability
        dic = self.chat_correcting(
            is_good_msgs,
            return_dict=True,
            max_tokens=1,
            temperature=1.0,
            top_p=1.0,
            logprobs=True,
            # top_logprobs=1,
            extra_body=dict(
                prompt_logprobs=True,
                add_generation_prompt=False,
                continue_final_message=True,
                skip_special_tokens=False,
            ),
        )
        first_split_token = list(dic["prompt_logprobs"][-3].values())[0]
        assert (
            first_split_token["decoded_token"] == self.adapter.special_tokens["split"]
        ), (
            "first_split_tokens: "
            f"{dic['prompt_logprobs'][-3]}, "
            "self.adapter.special_tokens['split']: "
            f"{self.adapter.special_tokens['split']}"
        )
        e = 2.718281828459045  # base of the natural logarithm
        prob_first_split = e ** first_split_token["logprob"]
        assert prob_first_split > 0.99, (
            "CorrectingModel should learn to output "
            f"`{self.adapter.special_tokens['split']}` first. "
            f"first_split_tokens: {dic['prompt_logprobs'][-3]}, "
            f"prob_first_split: {prob_first_split}"
        )

        is_good_token = list(dic["prompt_logprobs"][-2].values())[0]
        assert (
            is_good_token["decoded_token"] == self.adapter.special_tokens["is_good"]
        ), (
            "is_good_token: "
            f"{dic['prompt_logprobs'][-2]}, "
            "self.adapter.special_tokens['is_good']: "
            f"{self.adapter.special_tokens['is_good']}"
        )
        is_good_logprob = is_good_token["logprob"]

        second_split_token = list(dic["prompt_logprobs"][-1].values())[0]
        assert (
            second_split_token["decoded_token"] == self.adapter.special_tokens["split"]
        ), (
            "second_split_tokens: "
            f"{dic['prompt_logprobs'][-1]}, "
            "self.adapter.special_tokens['split']: "
            f"{self.adapter.special_tokens['split']}"
        )

        is_good_prob = e**is_good_logprob
        is_good_score = dict(is_good_prob=is_good_prob, is_good_logprob=is_good_logprob)

        if "using chat_correcting.prefill_logprobs for double check" and 0:
            prefill_logprobs = self.chat_correcting.prefill_logprobs(is_good_msgs)[-1][
                "prefill_logprobs"
            ]
            tree - prefill_logprobs
            print(is_good_prob)
            is_good_prob = e ** sum([d["logprob"] for d in prefill_logprobs])
            print(is_good_prob)
            import boxx.g
        return is_good_score

    def choose_best_of_n(self, correction_till_goods):
        correction_steps = []
        step_keys = []
        for till_goods_idx, correction_till_good in enumerate(correction_till_goods):
            for step_idx, correction_step in enumerate(
                correction_till_good["correction_steps"]
            ):
                correction_steps.append(correction_step)
                step_keys.append(f"{till_goods_idx}/correction_steps/{step_idx}")

        candidate_messages_list = [
            correction_step["corrected_messages"]
            for correction_step in correction_steps
        ]
        if self.chat_correcting.is_reasoning:
            choice_result = self.choose_best_of_n_by_judge(
                candidate_messages_list, candidate_tools=correction_steps[0]["tools"]
            )
        else:
            choice_result = self.choose_best_of_n_by_is_good_score(
                candidate_messages_list
            )
        return {
            **correction_steps[choice_result["best_idx"]],
            "best_of_n_scores": dict(zip(step_keys, choice_result["best_of_n_scores"])),
            "best_of_n_info": choice_result["best_of_n_info"],
        }

    def choose_best_of_n_by_is_good_score(self, candidate_messages_list):
        scores = [
            self.compute_is_good_score(candidate_messages)
            for candidate_messages in candidate_messages_list
        ]
        best_idx = max(
            range(len(scores)),
            key=lambda idx: scores[idx]["is_good_prob"],
        )
        return dict(
            best_of_n_scores=scores,
            best_of_n_info={},
            best_idx=best_idx,
        )

    def choose_best_of_n_by_judge(self, candidate_messages_list, candidate_tools=None):
        return self.judge_candidates(
            self.chat_correcting,
            candidate_messages_list,
            candidate_tools,
            candidate_messages_list[0][:-1] if candidate_messages_list else [],
        )

    @staticmethod
    def judge_candidates(
        chat_correcting,
        candidate_messages_list,
        candidate_tools,
        judge_context,
        *,
        reply_start=-1,
        trajectory_scope=False,
    ):
        """Rank positional candidates against the supplied dialog context.

        reply_start is a slice start; in trajectory scope its -1 default selects
        the entire suffix after the last shared user turn.
        """
        if not candidate_messages_list:
            raise ValueError("No corrected messages found for best_of_n candidates.")
        dialogs = {
            str(index): dict(messages=messages, tools=candidate_tools or [])
            for index, messages in enumerate(candidate_messages_list, 1)
        }
        if trajectory_scope and reply_start == -1:
            reply_start = len(shared_dialog_prefix(dialogs, "after_last_user"))
        result = _run_judge_session(
            chat_correcting,
            dialogs,
            judge_context,
            reply_start=reply_start,
            trajectory_scope=trajectory_scope,
        )
        judge_message = result["trajectory"]["messages"][-2].copy()
        judge_message.pop("tool_calls", None)
        return dict(
            best_of_n_scores=[result["scores"][key] for key in dialogs],
            best_of_n_info=dict(
                judge_attempts=result["attempts"],
                judge_message=judge_message,
            ),
            best_idx=int(result["best_dialog_key"]) - 1,
        )


if __name__ == "__main__":
    from boxx import *
    import transformers
    import mximport

    with mximport.inpkg():
        from .correcting_model import build_test_correcting_model

    correct_model = build_test_correcting_model()

    msgs = [
        {"role": "user", "content": "5+7="},
        {"role": "assistant", "content": "32"},
        # {"role": "assistant", "content": "12"},
    ]
    msgs = [
        {"role": "user", "content": "Name three kinds of fruit:"},
        {
            "role": "assistant",
            "content": "Apple, potato, banana.",
            # "content": "Apple, orange, banana.",
        },
    ]

    is_good_score = correct_model.compute_is_good_score(msgs)
    print(f'{is_good_score["is_good_prob"]*100:04.1f}%')
