# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from verl import DataProto
from verl.utils.reward_score import _default_compute_score
import torch


class NaiveRewardManager:
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, compute_score=None, give_partial_reward=False) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or _default_compute_score
        self.give_partial_reward = give_partial_reward

    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}
        batch_scores = []  # 배치 점수들을 저장할 리스트
        batch_gold_flags = []  # 골드 시퀀스 여부를 저장할 리스트
        


        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            
            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)
            # print(f"DEBUG - sequences_str: {sequences_str}")

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            data_source = data_item.non_tensor_batch['data_source']

            # extra_info에 필요한 데이터만 포함
            extra_info = data_item.non_tensor_batch.get('extra_info', {})
            if not isinstance(extra_info, dict):
                extra_info = {}
            
            # 필요한 데이터만 extra_info에 추가 (메모리 절약)
            extra_info.update({
                'supporting_facts': data_item.non_tensor_batch.get('supporting_facts', {}),
                'prompt_length': prompt_length,
                'response_length': valid_response_length,
                'data_source': data_source,
                'trainer_config': {
                    'give_partial_reward': getattr(self, 'give_partial_reward', False),
                }
            })

            # 골드 시퀀스 감지: 배치 플래그 확인
            is_gold_sequence = False
            if hasattr(data, 'non_tensor_batch') and 'is_gold_sequence_flags' in data.non_tensor_batch:
                batch_flags = data.non_tensor_batch['is_gold_sequence_flags']
                try:
                    if i < len(batch_flags) and batch_flags[i]:
                        is_gold_sequence = True
                except (IndexError, TypeError):
                    pass
            
            # 골드 시퀀스면 무조건 1점, 아니면 기존 로직
            # if is_gold_sequence:
            #     score = 1.0
            # else:
            #     score = self.compute_score(
            #         data_source=data_source,
            #         solution_str=sequences_str,
            #         ground_truth=ground_truth,
            #         extra_info=extra_info,
            #     )
            if is_gold_sequence:
                extra_info['is_gold_sequence'] = True
                score = 1.0
            else:
                score = self.compute_score(
                    data_source=data_source,
                    solution_str=sequences_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                )
            
            
            # 점수와 골드 플래그 저장
            batch_scores.append(score)
            batch_gold_flags.append(is_gold_sequence)
            
            reward_tensor[i, valid_response_length - 1] = score

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        # 간단한 배치 요약만 출력
        if batch_scores:
            gold_count = sum(batch_gold_flags)
            avg_score = sum(batch_scores) / len(batch_scores)
            print(f"Batch Summary: {len(batch_scores)} sequences, {gold_count} gold, avg score: {avg_score:.3f}")

        return reward_tensor
