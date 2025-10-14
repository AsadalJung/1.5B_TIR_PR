# OTR(Optimal Truncation Resampling) 개요

OTR은 저품질 롤아웃을 동일한 배치 형태를 유지한 상태로 교체해 주는 선택형 재샘플링 모드입니다. 지원 사실과 일치하지 않는 응답만 다시 생성하기 때문에 PPO 학습 안정성을 높이면서도 학습 신호를 강화할 수 있습니다.

## 활성화 방법
- `RL_training/scripts/run_grpo_sequence_parallel_stage3.sh`처럼 실행 스크립트에 `+actor_rollout_ref.rollout.use_otr_sampling=True`를 추가하면 OTR 모드가 켜집니다.
- 검증 단계에서는 자동으로 OTR이 비활성화되어 원본 모델과 비교 가능한 지표를 유지합니다.
- 실행 중 `non_tensor_batch`에 OTR 디버깅 정보가 기록되며, 콘솔 로그에도 `[OTR]` 프리픽스를 붙여 빠르게 확인할 수 있습니다.

## 알고리즘 흐름
1. **점수 집계**: `new_otr_resampling_logic`이 `score_sequences_simple`을 호출해 시퀀스별 점수를 계산하고, `supporting_facts[i]['original_prompt_id']`를 기준으로 그룹화합니다.
2. **그룹 필터링**: 그룹 내 최고 점수가 `score_threshold`(기본 1.0) 미만인 경우에만 재샘플링 후보로 남깁니다.
3. **후보 선택**  
   - 0점보다 큰 기존 시퀀스들만 골라 각각 `find_optimal_truncation_point`로 절단한 뒤 재샘플링 프롬프트로 사용합니다.  
   - 긍정 프롬프트 수가 `rollout_n`보다 적으면 최고 점수 절단본을 복제해 채우고, 많으면 상위 점수부터 잘라냅니다.  
   - 오리지널 그룹 점수는 작은 순으로 정렬하고, 재샘플링된 점수는 큰 순으로 정렬합니다.  
   - 새 점수가 이미 그룹에 존재하는 값이면 스킵하고, 그렇지 않다면 가장 작은 원본 점수부터 교체합니다.  
   - 항상 교체 전보다 총합이 커지며 분포가 더 다양해지도록 하며, 모든 후보 점수가 0이면 해당 그룹은 건너뜁니다.
4. **최적 절단**: `find_optimal_truncation_point`가 `</search_result>` 블록을 따라가며 필요한 지원 사실을 모두 수집한 지점을 찾고, 그 지점까지의 prefix만 남겨 저품질 suffix를 잘라냅니다.
5. **검색 횟수 관리**: `get_remaining_searches`가 `max_search_nums`를 초과하지 않도록 남은 검색 횟수를 계산해 무한 루프를 방지합니다.
6. **배치 재샘플링**: `_perform_batch_limited_search_resampling`이 제한된 재생성을 실행하고 각 그룹별로 `replace_all`, `replace_one`, `no_change` 중 하나의 액션을 반환합니다. 새 시퀀스를 추가하지 않고 기존 항목만 교체합니다.
7. **메타데이터 재구성**: 교체된 시퀀스를 원래의 `(prefix, response)` 쌍으로 다시 나누고, 지원 사실·정답 정렬 등 후속 학습이 필요로 하는 부가 정보를 재정렬합니다.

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

After OTR
  seq[21]' score=0.85 matches=['Lincoln Memorial', 'Reflecting Pool']
  seq[22]   그대로 유지
  seq[23]   그대로 유지

Debug snapshot
  otr_replaced_flags[21:24]    -> [True, False, False]
  otr_group_ids[21:24]         -> [7, 7, 7]
  otr_group_resampled_flags[7] -> True
```
