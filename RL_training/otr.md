# OTR(Optimal Truncation Resampling) 개요

OTR은 저품질 롤아웃을 동일한 배치 형태를 유지한 상태로 교체해 주는 선택형 재샘플링 모드입니다. 지원 사실과 일치하지 않는 응답만 다시 생성하기 때문에 PPO 학습 안정성을 높이면서도 학습 신호를 강화할 수 있습니다.

## 활성화 방법
- `RL_training/scripts/run_grpo_sequence_parallel_stage3.sh`처럼 실행 스크립트에 `+actor_rollout_ref.rollout.use_otr_sampling=True`를 추가하면 OTR 모드가 켜집니다.
- 검증 단계에서는 자동으로 OTR이 비활성화되어 원본 모델과 비교 가능한 지표를 유지합니다.
- 실행 중 `non_tensor_batch`에 OTR 디버깅 정보가 기록되며, 콘솔 로그에도 `[OTR]` 프리픽스를 붙여 빠르게 확인할 수 있습니다.

## 알고리즘 흐름
1. **점수 집계**: `new_otr_resampling_logic`이 `score_sequences_simple`을 호출해 시퀀스별 점수를 계산하고, `supporting_facts[i]['original_prompt_id']`를 기준으로 그룹화합니다.
2. **그룹 필터링**: 그룹 내 최고 점수가 `score_threshold`(기본 1.0) 미만인 경우에만 재샘플링 후보로 남깁니다.
3. **시퀀스별 절단/준비**  
   - 후보 그룹 내 모든 시퀀스가 각각 `find_optimal_truncation_point`로 절단됩니다.  
   - 절단된 prefix, 남은 검색 횟수(`get_remaining_searches`), 원본 점수, 지원 사실, 정답 등을 시퀀스 단위로 저장해 이후 재생성에 사용합니다.
4. **배치 재샘플링**: `_perform_batch_limited_search_resampling`이 절단된 시퀀스들을 한 배치로 묶어 재검색/재생성을 수행합니다. 각 시퀀스는 자신의 검색 잔여량을 따로 추적하며, 재생성 결과를 개별적으로 채점합니다.
5. **교체 결정**: 재샘플 결과가 해당 시퀀스의 기존 점수보다 높을 때만 교체합니다. 향상되지 않은 시퀀스는 그대로 유지되며 `no_improvement` 사유로 로그에 남습니다.
6. **메타데이터 재구성**: 교체된 시퀀스를 다시 `(prefix, response)`로 분해하고, 지원 사실·정답 정렬 정보를 업데이트한 뒤 `non_tensor_batch`에 `otr_replaced_flags`, `otr_group_ids`, `otr_group_resampled_flags`, `otr_replacement_summary` 등을 기록합니다.

## 디버깅/출력 신호
- `non_tensor_batch['otr_replaced_flags']`: 각 시퀀스가 재샘플링으로 교체됐는지 여부.
- `non_tensor_batch['otr_group_ids']`: `original_prompt_id`와 동일한 그룹 식별자.
- `non_tensor_batch['otr_group_resampled_flags']`: 해당 프롬프트가 재샘플링되었는지 나타내는 플래그.
- `[OTR] Assembly alignment failed`, `ERROR ... metadata synchronization` 등 경고가 발생하면 예외를 던져 침묵 오류를 방지합니다.
- `dp_actor._extract_prompt_indices`가 OTR 메타데이터를 읽어 `prompt_indices`를 PPO 손실로 전달하며, `masked_mean_otr_balanced`를 사용해 프롬프트 단위 평균을 유지합니다.

### 콘솔 로그
- `ray_trainer.py`는 각 미니배치 처리 후 다음 형태로 항상 디버깅 로그를 출력합니다.
  ```
  Batch Summary: 240 sequences, 0 gold, avg score: 0.412
  Groups (48 total), rollout.n=5
     Group 1023: 5 sequences, max score: 0.960 [resampled, replaced]
       SF: ['Reflecting Pool', 'Lincoln Memorial']
       GT: The Reflecting Pool is ...
       Scores: ['0.96', '0.83', '0.58', '0.12', '0.00']
  ```
- `status` 항목은 `otr_group_resampled_flags`와 `otr_replaced_flags`를 기반으로 `resampled`, `replaced`, `original` 중 하나 이상을 표기합니다.
- Supporting facts와 ground truth도 `non_tensor_batch`에 남아 있으면 함께 출력되어 재샘플링 품질을 빠르게 확인할 수 있습니다.
- 롤아웃 단계에서 정렬 오류가 발생하면 `[OTR] Assembly alignment failed: ...` 메시지가 출력되며 즉시 예외를 발생시킵니다.
- 재샘플링 직후에는 `[OTR][Group ...] original=[...] candidates=[...]` 로그가 출력되어 선택/스킵된 점수와 총합 변화를 한눈에 확인할 수 있습니다.

## 예시 (score_threshold=1.0, rollout_n=3)

```
Before OTR (prompt 7)
  seq[21] score=0.0  matches=[]              # 지원 사실 미회수
  seq[22] score=0.3  matches=['Lincoln Memorial']
  seq[23] score=0.2  matches=['Lincoln Memorial']

Truncation: find_optimal_truncation_point(seq[22])가 두 번째 </search_result> 블록까지 prefix를 유지하고 검색 가능 횟수 2회를 남깁니다.
Batch resampling: replace_one 액션을 선택해 seq[21]만 새로 생성합니다.

After OTR (all sequences resampled individually)
  seq[21]' score=0.85 matches=['Lincoln Memorial', 'Reflecting Pool']
  seq[22]' score=0.42 matches=['Lincoln Memorial']     # 기존 0.3에서 향상 → 교체
  seq[23]   그대로 유지                               # 향상 실패, no_improvement

Debug snapshot
  otr_replaced_flags[21:24]    -> [True, False, False]
  otr_group_ids[21:24]         -> [7, 7, 7]
  otr_group_resampled_flags[7] -> True
```
