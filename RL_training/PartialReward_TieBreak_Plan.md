# give_partial_reward 동작 분석 및 길이 기반 타이브레이크 설계안

## 1. 현재 GRPO 보상 파이프라인 요약
- `scripts/run_grpo_sequence_parallel_stage2.sh`에서 `+trainer.give_partial_reward=True`를 넘겨 `RayPPOTrainer` 초기화 시 `NaiveRewardManager`가 `give_partial_reward=True`로 생성된다.
- `verl/workers/reward_manager/naive.py`의 `NaiveRewardManager.__call__`은 각 샘플에 대해  
  1) 프롬프트·응답 토큰을 분리해 문자열을 디코드하고,  
  2) `extra_info`에 `supporting_facts`, 길이 정보, `trainer_config.give_partial_reward`를 담아  
  3) `compute_score`를 호출한다.
- `compute_score` (`verl/utils/reward_score/hotpotqa.py`)는 `default_compute_score`를 통해 점수를 계산하고, 마지막 응답 토큰 위치에 스칼라 점수를 기록하여 `token_level_scores`가 생성된다.
- GRPO에서는 `batch.non_tensor_batch['uid']`로 동일 프롬프트 그룹을 구분하고, `compute_grpo_outcome_advantage`에서 그룹별 z-score 정규화를 적용해 최종 어드밴티지를 만든다.

## 2. give_partial_reward=True일 때의 세부 계산
`default_compute_score` (`verl/utils/reward_score/hotpotqa.py:300` 부근)에서 아래 절차가 추가된다.
- 기본 포맷 검증: `</think>` 포함 여부, `</think>` 이후 검색 태그 금지, `<begin_search>` 존재 여부를 검사한다.
- 검색 태그 유효성 검증: `validate_search_tags` (`hotpotqa.py:4`)로 `<begin_search>/<end_search>`, `<search_result>` 페어 수가 맞는지, 중복 검색어가 없는지 확인한다. 실패하면 0점.
- 검색 기반 부분 보상(`0~0.5`): `compute_partial_reward` (`hotpotqa.py:87`)가 `supporting_facts['title']`와 검색 결과의 타이틀을 정규화/중복 제거 후 매칭 비율에 `partial_reward_score(=0.5)`를 곱한다.
- 최종 답안 점수(`0~0.5`): 정답과의 일치(EM=0.5), 부분 매칭(0.25), 키워드 70% 이상 일치(0.5), 그 외 0으로 계산한다.
- 두 성분을 합산해 최종 점수(`0~1`)를 반환한다. 검증 단계(`val_reward_fn`)는 항상 `give_partial_reward=False`로 엄격 채점을 유지한다.

## 3. 현행 그룹 점수 분포 처리의 한계
- 동일 그룹 내 동일 점수가 여러 개일 때 길이에 따른 차등이 없다.
- 예: 점수 `[0, 0.25, 0.5, 1, 1]`이면 두 개의 1점 응답이 동일 학습 신호를 받는다.
- 응답 길이는 `NaiveRewardManager`에서 이미 `valid_response_length`로 계산하고 있으므로 추가 메타 없이 활용 가능하다.

## 4. 제안하는 길이 기반 타이브레이크 로직
1. `NaiveRewardManager`에서 배치 처리 후, (예: `trainer.length_tiebreak=True`) 별도 토글이 켜져 있다면 후처리를 적용한다. `give_partial_reward` 값과 무관하게 동일하게 동작해야 한다.
2. `data.non_tensor_batch['uid']`(동일 프롬프트 식별자)와 `valid_response_length`, `score` 배열을 수집한다.
3. 각 `uid` 그룹별로  
   - 점수별로 시퀀스를 묶고(값이 동일한 샘플 집합),  
   - 길이를 기준으로 오름차순 정렬한다.
4. 각 동일 점수 집합에서
   - 가장 짧은 시퀀스는 기존 점수를 유지한다.
   - 나머지 시퀀스는 `tie_score`와 “해당 그룹에서 `tie_score`보다 낮은 최고 점수”(`lower_score`)의 평균으로 재조정한다.  
     `new_score = (tie_score + lower_score) / 2`
   - `lower_score`가 존재하지 않으면(전체가 동일 점수) 별도 규칙을 적용한다(아래 5항).
5. 모든 응답이 동일 점수인 경우(`lower_score` 부재) 제안:
   - 길이 순으로 정렬 후,  
     `new_score_i = tie_score - epsilon * rank`, `epsilon = tie_score / (dup_count + 1)`  
     (랭크는 0부터 시작)  
   - 최솟값을 0 이상으로 클램프하여 보상 역전 방지.
6. 재조정된 점수를 `reward_tensor`와 `batch_scores`에 반영하여 기존 파이프라인과 호환되도록 한다.

> 참고: `give_partial_reward=False`인 환경에서도 점수 집합(예: `{0, 0.5, 1}`)에 동일한 후처리를 적용해 길이 차등을 유지한다.

### 예시
| 그룹 점수/길이 | 조정 결과 |
|---|---|
| `[0, 0.25, 0.5, 1(48토큰), 1(60토큰)]` | 60토큰 응답 → `(1 + 0.5)/2 = 0.75` |
| `[0, 0.25(32), 0.25(80), 0.5, 1(40), 1(64)]` | 0.25-80토큰 → `(0.25 + 0)/2 = 0.125`, 1-64토큰 → `(1 + 0.5)/2 = 0.75` |
| `[1(30), 1(45), 1(62)]` | `epsilon = 1/(3+1)=0.25`, 점수 `[1.0, 0.75, 0.5]` |

## 5. 구현 체크리스트
- [ ] `NaiveRewardManager.__call__` 내에서 `uids = data.non_tensor_batch.get('uid')` 수집.
- [ ] 배치 반복 중 `scores`, `lengths`, `uids` 리스트를 누적하고, 반복 종료 후 타이브레이크 함수 호출.
- [ ] 후처리 함수는 신규 토글(`trainer.length_tiebreak`)과 `uids` 존재 여부만 확인한다. `give_partial_reward` 여부와는 분리한다.
- [ ] 새 점수를 다시 `reward_tensor[i, valid_response_length - 1]` 위치에 기록.
- [ ] 로그 요약(평균 점수 등)은 조정된 스코어로 갱신.
- [ ] 구성 토글(예: `trainer.length_tiebreak=True`)을 추가해 실험적으로 온/오프 가능하게 설계.
- [ ] 검증(`val_reward_fn`) 경로에는 새 로직이 적용되지 않도록 분기 처리한다.

---
이 문서는 구현 방향 합의 후 실제 코드 수정을 위한 참고용으로 작성되었다. 추가 요구 사항이 생기면 순차적으로 반영한다.
