# AutoCoA RL Training Stack

이 리포 폴더에는 **Tool-Integrated Reasoning(TIR)**을 수행하는 1.5B급 r1 계열 모델을 RL로 튜닝하기 위한 코드와 스크립트가 정리되어 있습니다. 베이스라인은 `SFT → GRPO`이며, 여기에 **Process Reward(PR)**, **Optimal Truncation Resampling(OTR)**, **Gold warmup을 활용한 SFT-free 설정**을 순차적으로 실험했습니다.

주요 실험 단계
- SFT + GRPO (기본 Trajectory 학습)
- SFT + GRPO + Process Reward (검색 품질·해답 품질 이중 보상)
- SFT + GRPO + Process Reward + OTR (재샘플링 기반 탐색 안정화)
- SFT-free GRPO 시리즈  
  → SFT 데이터를 4건만 사용하여 KL 제약 없이 고 learning rate(20 step warmup)로 format reward를 빠르게 학습한 뒤  
  → `GRPO`, `GRPO + PR`, `GRPO + PR + OTR`를 비교

아래 섹션들은 데이터셋 구조, 실행 스크립트, 프레임워크 구조를 순서대로 설명합니다.

---

## 참고 자료
- 데이터 필드 상세 예시는 `../dataset_structure.md`를 확인하세요.
- `scripts/eval/` 폴더에는 모델 간 비교 리포트를 생성하는 스크립트가 포함되어 있습니다.
- OTR 로직 상세 정보/예시는 `otr.md`를 확인하세요.

## 데이터셋
훈련과 평가에 사용하는 모든 파케이(Parquet) 파일은 `data/processed`에 저장되어 있습니다. 컬럼 구조는 `../dataset_structure.md`에 예시와 함께 정리되어 있으며, 여기서는 핵심만 요약합니다.

| Split | 경로 | 샘플 수 | 용도 | 비고 |
|-------|------|---------|------|------|
| Train | `data/processed/hotpot_qa/CoA_data_5k_converted_gold.parquet` | 5,276 | RL 학습 | `supporting_facts`, `gold_response` 포함 |
| Dev   | `data/processed/hotpot_qa/dev.parquet` | 400 | Validation | 부분보상 없이 strict 평가 |
| Test  | `data/processed/all_test_data/test.parquet` | 2,936 | Offline eval | HotpotQA, 2WikiMultiHopQA 등 다중 벤치마크 혼합 |

### Train: CoA_data_5k_converted_gold.parquet
- `prompt`: NumPy array 형태의 chat 메시지 리스트 (`role`, `content` 필드).
- `reward_model`: `ground_truth`(정답 텍스트)와 `style`(reward 라우팅용 태그).
- `supporting_facts`: 검색 타이틀/문장 ID 배열. 부분 보상과 OTR에서 실제 검색 결과를 검증하는 데 사용합니다.
- `gold_response`: 골드 체인-of-액션 응답. Gold warmup 또는 SFT-free 실험에서 `add_gold_sequence`를 통해 roll-out에 주입합니다.

### Dev: dev.parquet
- Train과 동일한 기본 컬럼을 가지지만 `supporting_facts`, `gold_response`는 없습니다.
- `main_ppo` 내부에서 validation 시 항상 strict reward(부분 보상 OFF)로 평가합니다.

### Test: all_test_data/test.parquet
- `id`, `source_file`로 각 예제를 추적할 수 있습니다.
- `reward_model.ground_truth`가 ndarray로 들어오는 경우가 있으므로, 파이프라인에서 `.tolist()` 처리 후 사용해야 합니다.
- `scripts/generate_response.sh`를 통해 응답을 생성하고, `scripts/eval/` 이하의 분석 스크립트로 점수를 계산합니다.

---

## 실행 스크립트

> 주의: 실험을 기록하려면 셸에서 `export WANDB_API_KEY=...`로 키를 직접 설정하세요. 스크립트에 키를 하드코딩하지 않습니다.

### GRPO Stage 3 (`GRPO-PR-OTR` 설정)
파일: `scripts/run_grpo_sequence_parallel_stage3.sh`

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=data/processed/hotpot_qa/CoA_data_5k_converted_gold.parquet \
    data.val_files=data/processed/hotpot_qa/dev.parquet \
    data.train_batch_size=24 \
    data.val_batch_size=24 \
    data.max_prompt_length=1024 \
    data.max_response_length=8192 \
    +data.add_gold_sequence=False \
    actor_rollout_ref.model.path=MODEL_PATH_HERE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.model=search \
    +actor_rollout_ref.rollout.use_otr_sampling=True \
    trainer.project_name='verl_grpo_hotpotqa' \
    trainer.experiment_name='GRPO+PR+OTR_v2' \
    trainer.n_gpus_per_node=8 \
    trainer.total_training_steps=430 \
    trainer.total_epochs=2 $@
```

핵심 설정
- SFT-free 본 학습 단계에서는 gold 시퀀스를 끄고(`+data.add_gold_sequence=False`) 워밍업에서 만든 체크포인트만 참조합니다.
- **Gold warmup 체크포인트**에서 시작 (`actor_rollout_ref.model.path`). SFT-free 설정이지만 4개의 gold 응답을 high-LR로 짧게 적응시킨 상태를 출발점으로 사용합니다.
- `actor_rollout_ref.rollout.n=5`: GRPO 샘플 5개 생성.
- `use_observation_mask=True`: `<search_result>` 블록을 손실에서 제외해 검색 로그가 Advantage 계산에 끼치는 영향을 제어합니다.
- `give_partial_reward=True`: 부분 보상 활성화.
- `rollout.use_otr_sampling=True`: vLLM OTR 재샘플링을 활성화하여 1점 미만 그룹에 대해 재생성/교체를 수행합니다.

#### SFT-free Gold Warmup 절차
1. 골드 응답 4개만 포함한 warmup을 20 step 정도 수행합니다. 아래 예시처럼 Hydra override를 추가해 실행합니다.
   ```bash
   python3 -m verl.trainer.main_ppo \
       ... \
       +data.add_gold_sequence=True \
       data.train_batch_size=4 \
       actor_rollout_ref.actor.optim.lr=3e-5 \
       trainer.total_training_steps=20 \
       trainer.total_epochs=1 \
       +trainer.val_before_train=False
   ```
2. Validation을 수동으로 돌리거나 `trainer.test_freq`를 줄여 reward가 0에서 벗어나는 순간을 확인한 뒤 바로 종료합니다.
3. 생성된 체크포인트(예: `checkpoints/verl_grpo_hotpotqa/.../global_step_20/actor`)를 Stage1/2/3 실험의 초기 모델로 사용합니다.
   - Warmup 동안 KL 페널티는 끄고 (`actor_rollout_ref.actor.use_kl_loss=True` 유지하되 KL 계수는 작음) gold 응답이 `_replace_with_gold_sequence` 로직을 통해 각 GRPO 그룹에 주입됩니다.

### 평가 스크립트
- `scripts/generate_response.sh`: HuggingFace 형식 체크포인트를 로드해 `test.parquet`에 대한 응답을 생성합니다.
- `scripts/eval/`: 생성 결과를 분석(EM/PR 등)하는 파이썬 스크립트 모음.
- `scripts/model_merger.py`: 분산 체크포인트(예: `model_world_size_*_rank_*.pt`)를 HuggingFace 호환 포맷으로 합칩니다.
  ```bash
  python3 scripts/model_merger.py \
      --local_dir checkpoints/verl_grpo_hotpotqa/GRPO+PR+OTR_v2/global_step_20/actor \
      --hf_upload_path your-hf-id/AutoCoA-GRPO
  ```
  `--hf_upload_path`는 선택 옵션입니다. 지정하면 동일한 파이썬 프로세스에서 Hugging Face Hub로 바로 업로드합니다.

---

## 프레임워크 구조

`verl/` 폴더는 VERL 프레임워크를 AutoCoA 실험에 맞춰 커스터마이징한 모듈입니다.

```
verl/
├── trainer/
│   ├── main_ppo.py
│   ├── main_generation.py
│   └── ppo/ray_trainer.py
├── workers/
│   ├── rollout/vllm_rollout/vllm_rollout_coa.py
│   └── reward_manager/…
└── utils/
    └── reward_score/hotpotqa.py
```

### main_ppo.py
- Hydra 엔트리포인트(`python -m verl.trainer.main_ppo`).
- Ray 클러스터 초기화 후 `RayPPOTrainer`를 원격 태스크로 실행합니다.
- 데이터 로더(`RLHFDataset`)를 생성하면서 chat template 적용, 길이 필터링, gold 응답 토큰화를 수행합니다.

### RayPPOTrainer (trainer/ppo/ray_trainer.py)
- **핵심 트레이너**. Actor/FSDP, Critic, Reference policy, (선택적으로 RewardModel)을 레이 워커로 구성합니다.
- `compute_advantage`에서 GRPO 모드에 맞춰 uid 그룹별 어드밴티지를 계산합니다.
- `identify_observation_mask`로 `<search_result>` 부분을 마스킹하여 observation-only 토큰을 손실과 어드밴티지에서 제외합니다.
- `_replace_with_gold_sequence`  
  - `+data.add_gold_sequence`가 켜진 경우, warmup gold 응답 토큰을 각 그룹에 삽입합니다.  
  - GRPO 샘플의 reward를 계산한 뒤 골드 점수와 비교하여, 가장 낮은 시퀀스가 골드보다 열등하면 해당 시퀀스를 골드 응답으로 교체합니다.  
  - OTR이 켜진 경우 UID 기반으로 그룹을 추적하여 재샘플링 메타데이터와 정합성을 유지합니다.
- Validation은 항상 strict reward(부분 보상 제외)로 수행하여 검색/답변이 모두 올바른 경우에만 1점을 부여합니다.

### vLLM Rollout (workers/rollout/vllm_rollout/vllm_rollout_coa.py)
- FSDP로 랩핑된 Actor 파라미터를 vLLM 엔진으로 연결합니다 (`tensor_model_parallel_size`에 따라 분산 추론).
- 검색 통합 로직
  - `<begin_search>…</end_search>` 토큰을 감지하면 외부 검색 API(`BASE_URL`)를 호출해 `<search_result>…</search_result>` 블록으로 응답합니다.
  - 검색 실패 시 graceful fallback 메시지를 넣어 학습이 계속 진행되도록 합니다.
- `BASE_URL` 기본값은 `http://localhost:8001/retrieve`이며, 실제 리트리버(예: FlashRAG)가 동작하는 주소로 바꿔야 합니다.  
  - 가장 간단한 방법은 실행 전에 `export RETRIEVAL_BASE_URL="http://<host>:<port>/retrieve"`로 환경 변수를 지정하는 것입니다.  
  - 또는 `vllm_rollout_coa.py` 상단의 상수를 직접 수정해도 됩니다.
- **OTR(New logic)**  
  - `score_sequences_simple`로 5-way roll-out 점수를 계산하고, 1점에 미달하는 그룹만 재샘플링 대상에 넣습니다.  
  - `find_optimal_truncation_point`, `new_otr_resampling_logic`에서 지원근거 타이틀이 모두 등장한 지점 이후 텍스트를 잘라내거나 재생성하여 분포 붕괴를 방지합니다.  
  - `max_search_nums`와 per-sequence 검색 budget을 추적해 필요 이상 검색하지 않도록 제어합니다.

### Reward Function (utils/reward_score/hotpotqa.py)
- Pipeline 전반에서 사용되는 HotpotQA 전용 보상 함수.
- 평가 단계:
  1. `</think>` 이전에 내부 추론이 있는지 확인하고, `</think>` 이후에는 검색 태그가 더 이상 등장하지 않도록 강제.
  2. `<begin_search>` 태그 사용 여부 체크 (검색을 수행하지 않으면 0점).
  3. `supporting_facts`와 검색 결과 타이틀 비교 → 일치율 기반 최대 0.5점.
  4. 정답 문자열 정규화(`normalize_answer`) → 일치도에 따라 0~0.5점.
- `give_partial_reward=True`일 때만 위의 부분 보상 로직이 적용되며, validation(또는 부분 보상 OFF 실험)에서는 정답 완벽 일치 시에만 1점을 부여합니다.

---
