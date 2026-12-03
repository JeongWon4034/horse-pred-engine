# 딥러닝 학습 계획 — LightGBM 과 같은 자로 비교하기

> 이 문서만 읽고 각자 자기 방식으로 딥러닝 모델을 만들어 돌려볼 수 있게 썼다.
> LightGBM 위에 얹는 것이 아니다. **LightGBM 과 나란히 놓고 같은 표에서 비교할 별도 모델**을 새로 만든다.
> 사전학습 모델을 가져오는 것(파인튜닝)도 아니다. torch 로 0 부터 설계·학습한다.

---

## 1. 고정되는 것 (바꾸면 비교가 깨진다)

| 항목 | 규칙 | 근거 |
|---|---|---|
| 데이터 읽기 | `common.load(split)` 만 사용 | `schema_v2.clean()` + `usable()` + 정렬 검사가 들어 있다 |
| 피처 | `common.feature_cols(exclude_pop=True)` = 73개, `exclude_pop=False` = 77개 | 비활성 5개(`F1_prize_life*`, `F4_hr_meet_win_rate`, `F4_month`)는 이미 빠져 있다 |
| 채점 | `common.report({"이름": scores}, valid)` | top-1 / top-3 는 이 함수 값만 인정한다 |
| 비교 분할 | **valid** (1,254경주) | test 는 이미 1회 열었다(README §3). **다시 열지 않는다** |
| game 분할 | 학습·검증·튜닝 어디에도 쓰지 않는다 | 사용자가 플레이할 경주. ROI 백테스트에만 쓴다 |
| 셔플 | **경주끼리만**. 경주 안의 행 순서는 그대로 | `race_id` 연속 블록이 깨지면 조용히 틀린다 |
| 말 ID | `hrNo`, `hrName` 은 **입력·임베딩 금지** | 말 이름을 외우는 모델이 된다. 과거 경주를 찍어 오는 조인 키로만 쓴다 |
| seed | 하나 정해서 장부에 적는다 | 같은 명령 2회 top-1 차이가 0.1%p 미만이어야 한다 |

주 비교축은 **73피처(인기도 제외)** 다. 주말 실시간 예측에는 발주 직전에도 배당이 없기 때문이다.
77피처(배당 포함)는 게임 모드용 부 비교축이다. 여기서 시장(39.3)을 넘는 건 기대하지 않는다 —
확정배당은 이미 경주 후 정보를 안고 있다.

## 2. 넘어야 할 선 (valid, top-1 표준오차 ±0.85%p)

| 모델 | 피처 | top-1 | top-3 |
|---|---|---:|---:|
| 시장 (인기 1위마) | — | 39.3 | 69.3 |
| LightGBM lambdarank 200라운드 | 77 | 38.9 | 68.1 |
| **LightGBM lambdarank 200라운드** | **73** | **34.0** | 63.2 |
| 무작위 | — | 10.2 | 30.8 |

- "이겼다"고 쓰려면 **73피처 valid top-1 ≥ 35.7** (34.0 + 2×SE). 미만이면 "차이 없음"으로 적는다.
- 사전 전망: 표 데이터에서 top-1 로 GBDT 를 크게 이길 확률은 낮다. 우위가 나온다면 **전적 시퀀스**와
  **경주 내 attention**, 그리고 top-3 · logloss · 혼전 경주에서 나온다. 져도 단계별 수치가 결과다.

## 3. 인터페이스 — 이것만 맞추면 바로 비교된다

`model_dl_template.py` 의 `MyModel` 과 같다.

```python
import common as C

tr, va = C.load("train"), C.load("valid")
cols   = C.feature_cols(exclude_pop=True)       # 73
tr, va = C.encode(tr, va, cols)                 # 범주형 → 정수 코드 (임베딩을 쓰면 이 코드를 인덱스로)

model.fit(tr, cols)                             # 경주 단위 배치, 경주 내 softmax 손실
scores = model.predict(va, cols)                # va 행 순서 그대로, 말마다 점수 하나 (클수록 1착 후보)
print(C.report({"내 DL": scores}, va))
```

- 손실은 경주 안에서 정규화되는 것을 쓴다. Plackett-Luce(ListMLE) 가 템플릿에 있다.
  1착만(topk=1) 쓰면 LightGBM 과 같은 정의의 1착 logloss 가 되어 비교가 깔끔하다. topk=3 은 변형으로 1회.
- 경주 단위 배치는 최대 16두 패딩 + mask 가 편하다. 실측 최대 출전 두수는 16 이다.
- 전처리(표준화·원핫·임베딩 사전)는 **train 에서만 fit** 한다. valid 는 transform 만.

## 4. 단계 — 어디서 오르고 어디서 안 오르는지가 곧 발표 자료다

단계마다 73 → 77 두 번 돌리고 장부(§6)에 한 줄씩 적는다. 구조·하이퍼파라미터는 각자 자유다.
아래는 한 가지 구성 예시고, "무엇을 확인하는가"만 맞추면 된다.

| 단계 | 넣는 것 | 구성 예 | 확인할 것 |
|---|---|---|---|
| **S1 선형** | 수치 피처 z-score + 저카디널리티 원핫(`X_sex X_prd_cty X_grade F4_weather F5_style`) | 점수 = x·w, 경주 내 softmax (조건부 로지스틱) | 73 에서 LGB 34.0 근처면 파이프라인 정상. 여기부터 시작 |
| **S2 임베딩** | + `jkNo` `trNo` `F2_sire_id` | 각 16차원. train 등장 5회 미만 → `<rare>`, 미등장 → `<unk>`. MLP 128-64 | README 의 "범주형 native 처리 시 악화(29.2)" 가 임베딩에서도 나오는가. **`hrNo` 금지** |
| **S3 전적 시퀀스** | + 말별 직전 ≤10출전 | `hrNo` 로 `rcDate` 정렬, **`rcDate < 현재`** 만. 항목: 착순 백분위 · `y_speed_fig` · 거리 · 거리차 · 휴양일 · 부담중량 · 등급 · 기수 교체. GRU(64) | **가장 기대되는 단계.** `F1_ord_avg3` 같은 평균 뭉개기보다 순서·추세가 나은가(F1 빼고 GRU 만 넣는 ablation). 시점 누수는 assert 로 차단. 이력 풀은 train(+valid 의 과거) 만 — **game 행 제외**(2015~24 에 15% 구멍이 생긴다, 장부에 명기) |
| **S4 경주 내 attention** | 같은 경주 말들이 서로를 봄 | TransformerEncoderLayer(d=128, 4헤드, ff 256, dropout 0.2) ×2, 위치 인코딩 없음, padding mask | **핵심 숫자.** S3 대비 차이의 95% CI 가 0 을 벗어나는가. `F6_field_entropy` 3분위별로 혼전 경주에서만 앞서는지 |
| S5 6축 헤드 (선택) | 77피처 전용, 게임 모드 | 축별 점수 + 종합, 학습 중 가중치를 Dirichlet 로 랜덤 샘플 | 축 단독 top-1 ≥ 25, 축 간 상관 ≤ 0.9. 유저 슬라이더 극단값에도 무너지지 않는가 |

과적합이 심한 데이터다. LightGBM 도 200라운드가 최고점이다. dropout·weight decay 를 세게 걸고,
epoch 마다 valid 를 재서 최고점을 쓴다(그 epoch 수를 장부에 적는다).

## 5. top-1 말고 같이 재는 것

행 단위 점수 배열 하나로 전부 계산되므로 LightGBM 예측에도 그대로 붙일 수 있다.

- **logloss**: 경주 내 softmax 로 확률화한 뒤 1착마 확률의 −log 평균 (온도 1 고정)
- **ECE / Brier**: "40% 라고 한 것들이 실제로 40% 맞았나". 인기마만 찍는 모델을 걸러 낸다
- **paired bootstrap**: 두 모델의 경주별 적중 0/1 벡터 차이를 2,000회 재표집 → 95% CI.
  "차이가 있는가"의 판정 도구. **같은 경주 수 n 으로 비교해야 한다**
- game ROI (S5 이후): game 경주에서 모델 1위마 단승 1단위 → `game/entries.parquet` `winOdds` + `payouts.csv` 단승

## 6. 장부 — 실험 1회 = 한 줄

```
| 날짜 | 커밋 | 데이터 기준 커밋 | 모델 | 피처 | seed | top-1 | top-3 | logloss | ECE | game ROI | 메모 |
```

- 데이터 기준 커밋은 `docs/dataset` 을 마지막으로 바꾼 커밋 (지금 `f17ca36`, schema v2.2.0).
- 결과가 나빠도 그대로 적는다. 지운 실험은 없는 실험이다.
- 각자 장부는 `docs/model/ledger_<이름>.md`. 나중에 한 표로 합친다.

## 7. 반출

- 익은 모델은 `docs/model/model_dl_<이름>.py` 로. `MyModel.predict(df, cols)` → 행 순서 점수 인터페이스만 지키면 된다.
- 브랜치 `feat/model-dl-<이름>` ← `origin/develop`. 예측 parquet·`.pt` 는 올리지 않는다(.gitignore).
- 나중에 Airflow 로 감쌀 것을 생각해 단계를 CLI 하나 + 입력 parquet → 출력 parquet 으로 잘라 두면 좋다.

## 8. 실행 확인 두 줄

```bash
cd docs/model
python -c "import common as C; print(C.report({}, C.load('valid')))"    # 시장 39.3 / 69.3 이 나와야 한다
python baseline_lgbm.py                                                   # 38.9 / 34.0 ±0.3 (약 40초)
```

`torch` 는 별도 설치. GPU 가 없어도 3.6만 경주 · 수백만 파라미터 이하라 CPU 로 학습된다.
