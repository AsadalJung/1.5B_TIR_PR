# AutoCoA 데이터셋 구조 안내

신규 합류자용으로 AutoCoA 파이프라인에서 사용하는 주요 파케이(Parquet) 데이터셋의 스키마와 활용 맥락을 정리했습니다. 학습(RL), 검증(dev), 평가(test) 세 가지 구분이 있으며 모두 `pandas.read_parquet`로 바로 읽을 수 있습니다.

## 1. Split별 요약

| 용도 | 기본 경로 | 샘플 수 | 주요 컬럼 | 비고 |
|------|-----------|---------|-----------|------|
| RL 학습 | `RL_training/data/processed/hotpot_qa/CoA_data_5k_converted_gold.parquet` | 5,276 | `_id`, `prompt`, `reward_model`, `supporting_facts`, `gold_response`, … | GRPO + partial reward + OTR에 사용. `*_warmup*.parquet` 파일은 동일 스키마의 서브셋. |
| 검증(dev) | `RL_training/data/processed/hotpot_qa/dev.parquet` | 400 | `_id`, `prompt`, `reward_model`, `extra_info` | 학습 중 strict reward 검증에 사용. |
| 평가(test) | `RL_training/data/processed/all_test_data/test.parquet` | 2,936 | `id`, `source_file`, `prompt`, `reward_model`, `extra_info` | `generate_response.sh` 기반 벤치마크에서 활용. |

## 2. 공통 필드 규칙

- `prompt`: 각 행이 하나의 QA 세션을 나타내며, **메시지 딕셔너리 배열** 형태(NumPy array로 저장). 실사용 시 `row['prompt'].tolist()`로 Python 리스트 변환 후 HuggingFace chat template에 전달합니다.
- `reward_model`: dict 형태. `ground_truth`(정답 문자열 또는 문자열 배열)과 `style` 태그(`bridge`, `rule`, …)를 포함합니다. RL 보상 함수와 오프라인 평가에서 동일하게 참조됩니다.
- `extra_info`: dict. `index`, `split` 등 메타데이터가 들어 있으며, 재현 가능성을 위해 dataloader가 해당 인덱스를 UID로 재사용합니다.

## 3. 학습용 데이터 (GRPO/OTR)

경로: `RL_training/data/processed/hotpot_qa/CoA_data_5k_converted_gold.parquet`

추가 컬럼 설명:

- `supporting_facts`: `title` / `sent_id` 배열을 담은 dict. 검색 타이틀 매칭 기반 부분 보상(`hotpotqa.compute_score`)과 OTR 재샘플링에서 사용합니다.
- `gold_response`: 골드 레퍼런스 CoA. 골드 워밍업 단계 및 `trainer._replace_with_gold_sequence` 로직에서 토큰화해 사용합니다.
- 기타: `level`, `data_source`, `ability`는 모니터링용 메타 필드.

예시(일부 필드만 표시):

```json
{
  "prompt": [
    {
      "role": "user",
      "content": "…Astell&Kern … home cinema products?"
    }
  ],
  "reward_model": {
    "ground_truth": "home theater",
    "style": "bridge"
  },
  "supporting_facts": {
    "title": ["Astell&Kern", "Home cinema"],
    "sent_id": [1, 0]
  },
  "gold_response_excerpt": "Okay, so I need to figure out what type of product Astell&Kern manufactures…"
}
```

> Warmup 변형(`*_warmup4.parquet`, `*_warmup100.parquet`, `*_cleaned.parquet`)도 동일 스키마이며, 골드 응답 수만 줄인 서브셋입니다.

## 4. 검증(dev) 세트

경로: `RL_training/data/processed/hotpot_qa/dev.parquet`

- 학습 시 `+trainer.val_before_train=True` 옵션으로 즉시 로딩되어 strict reward(부분 보상 끔) 기준으로 점수를 계산합니다.
- 구조는 학습 세트와 동일하지만 `supporting_facts`와 `gold_response`가 없습니다.

```json
{
  "prompt": [
    {
      "role": "user",
      "content": "…Which author wrote 'Don't Stop the Carnival'?"
    }
  ],
  "reward_model": {
    "ground_truth": "Herman Wouk",
    "style": "rule"
  },
  "extra_info": {
    "index": 0,
    "split": "dev"
  }
}
```

## 5. 평가(test) 세트

경로: `RL_training/data/processed/all_test_data/test.parquet`

- `generate_response.sh` 실행 시 로딩됩니다.
- 컬럼 `id`, `source_file`은 후처리 리포트에서 원본 문제를 추적하는 용도입니다.
- `reward_model.ground_truth`가 **문자열 배열**(e.g. `["no"]`)로 저장될 수 있으므로, 비교 시 `.tolist()` 처리가 필요합니다.

```json
{
  "id": "dev_3872",
  "source_file": "2WIKI_dev.json",
  "prompt": [
    {
      "role": "user",
      "content": "…Are Rovin' Tumbleweeds and Forbidden Love from the same country?"
    }
  ],
  "reward_model": {
    "ground_truth": ["no"],
    "style": "rule"
  },
  "extra_info": {
    "index": 0,
    "split": "test"
  }
}
```

## 6. 로딩 패턴 & 유틸 팁

```python
import pandas as pd

df = pd.read_parquet("RL_training/data/processed/hotpot_qa/CoA_data_5k_converted_gold.parquet")
row = df.iloc[0]

prompt_messages = row["prompt"].tolist()        # list[{"role": ..., "content": ...}]
ground_truth = row["reward_model"]["ground_truth"]
supporting_titles = row["supporting_facts"]["title"].tolist()
gold_response = row["gold_response"]            # str
```

- NumPy array로 로드된 컬럼은 `.tolist()`를 호출해 Python 리스트로 변환해야 downstream에서 문제가 없습니다.
- RL 파이프라인(`RL_training/verl/utils/dataset/rl_dataset.py`)은 위 구조를 그대로 가정하고 있으니, 새로운 데이터 생성 시 동일 키를 유지하세요.

이 문서를 기반으로 각자 코드 환경에 맞춰 데이터리더를 구현하면 됩니다. 추가로 필요한 컬럼이 있으면 미팅에서 공유 부탁드립니다. 👍
