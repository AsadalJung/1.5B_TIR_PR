# Optimal Truncation Resampling (OTR)

OTR은 GRPO 롤아웃 중 **저품질 샘플만 선택적으로 다시 생성**해 주는 옵션입니다. 그룹(동일 프롬프트의 n개 샘플) 단위 분포를 유지하면서도 학습 신호를 강화해, 검색-추론-답변 파이프라인이 무너지는 것을 막는 데 초점을 둡니다.

---

## 왜 필요한가?

GRPO에서 한 프롬프트당 5개 이상 샘플을 생성할 때,
- 일부 시퀀스는 `<search_result>`를 제대로 사용하지 못하거나 지원 사실을 회수하지 못해 **0점**을 기록합니다.
- 평균 보상은 낮아지고, 관찰 마스크가 걸린 토큰이 많을수록 **variance**가 커져 학습이 불안정해집니다.

OTR은 1점(엄격 기준)을 달성하지 못한 프롬프트만 재샘플링 대상으로 삼아,  
최소한 지원 사실이 모두 등장하는 시퀀스를 확보하도록 돕습니다.  
수정된 시퀀스만 모델 업데이트에 반영되므로 학습 신호가 더 안정적입니다.

---

## 어떻게 켜나요?

실행 스크립트에서 다음 Hydra override를 추가합니다.

```bash
python3 -m verl.trainer.main_ppo \
    ... \
    +actor_rollout_ref.rollout.use_otr_sampling=True
```

- Stage3 SFT-free 실험은 기본적으로 OTR을 사용합니다. Stage1/2는 `False`로 유지해 baseline을 만듭니다.
- Validation에서는 자동으로 OTR이 꺼집니다. (모델 원본 성능을 그대로 보존)
- OTR 메타데이터는 `non_tensor_batch`에 저장되고, 콘솔 로그에 `[OTR]` 접두사로 출력됩니다.

---

## 전체 흐름

아래 함수는 `verl/workers/rollout/vllm_rollout/vllm_rollout_coa.py` 내부에 있습니다.

1. **점수 계산**  
   `score_sequences_simple` → `hotpotqa.compute_score`를 호출해 각 시퀀스의 reward를 계산합니다.  
   *strict 모드*, `give_partial_reward=True`인 reward 함수가 사용됩니다.

2. **그룹화**  
   `new_otr_resampling_logic`이 `supporting_facts[i]['original_prompt_id']`로 그룹을 묶고,  
   그룹 내 최고 점수가 `score_threshold(=1.0)` 미만인 경우만 후보로 남깁니다.

3. **트렁케이션(정상 응답만 유지)**  
   `find_optimal_truncation_point`가 모든 지원 사실을 회수한 지점까지만 prefix로 취하고,  
   `get_remaining_searches`가 각 시퀀스의 남은 검색 횟수를 계산합니다.

4. **배치 재샘플링**  
   `_perform_batch_limited_search_resampling`이 truncation된 prompt들을 모아 vLLM에 다시 전달합니다.
   - 개별 시퀀스는 각자의 검색 budget을 사용합니다.
   - 검색 실패 시 `<search_result> Retrieval failed …>` 메시지를 넣어 fallback 합니다.

5. **교체 기준**  
   재생성 결과가 기존보다 점수가 높을 때만 교체합니다.  
   개선되지 않은 시퀀스는 원본을 유지하며 `no_improvement`로 표시됩니다.

6. **메타데이터 갱신**  
   `otr_replaced_flags`, `otr_group_resampled_flags`, `otr_replacement_summary` 등을 `non_tensor_batch`에 저장해,  
   이후 PPO 단계에서 `masked_mean_otr_balanced`를 통해 균형 잡힌 평균을 계산합니다.

---

## 디버깅 포인트

| 키/로그 | 의미 |
|---------|------|
| `non_tensor_batch['otr_replaced_flags']` | 각 시퀀스가 교체되었는지 여부 |
| `non_tensor_batch['otr_group_ids']` | 프롬프트별 그룹 ID |
| `[OTR] Assembly alignment failed` | prefix/response 분리 시 길이 불일치 → 즉시 예외 |
| `[OTR][Group …]` 로그 | 교체된 시퀀스의 점수 전후 비교, 지원 사실 목록 출력 |

예시 로그:
```
Batch Summary: 240 sequences, 0 gold, avg score: 0.412
   Group 1023: status=[resampled,replaced], max=0.96 -> 1.00
   plan: replace_one (target seq=21, score 0.00 -> 0.85)
```

---

## 튜닝 팁

- `score_threshold`: 1.0 → 모든 지원 사실 + 정답이 완벽히 맞을 때만 pass. 실험에서 낮추고 싶다면 `+actor_rollout_ref.rollout.score_threshold=0.8` 식으로 조정할 수 있습니다.
- `max_search_nums`: Stage3 스크립트에서 10으로 고정. Warmup에서 검색을 많이 쓰면 재샘플링 budget이 부족할 수 있으니 적당히 맞춰 주세요.
- `rollout.n`: 5 이상 권장. n이 작을수록 OTR 후보가 줄어드는 대신, variance는 낮아집니다.

---

## 코드 레퍼런스

- `verl/workers/rollout/vllm_rollout/vllm_rollout_coa.py`
  - `new_otr_resampling_logic`, `_perform_batch_limited_search_resampling`, `find_optimal_truncation_point`
- `verl/utils/reward_score/hotpotqa.py`
  - OTR/부분 보상과 동일한 규칙으로 점수 계산
- `verl/trainer/ppo/ray_trainer.py`
  - `_replace_with_gold_sequence`와 함께 작동하여 gold warmup 시퀀스를 그룹에 삽입

필요하면 `scripts/eval/` 아래 분석 스크립트로 재샘플링 전후 성능을 비교해 보세요.  
추가 질문은 미팅에서 자유롭게! 😊
