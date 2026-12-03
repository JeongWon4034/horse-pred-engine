"""
모델 비교 공통 모듈 — LightGBM 과 딥러닝을 같은 자로 재기 위한 것

두 사람이 각자 모델을 만들면 데이터 분할·전처리·평가 방식이 조금씩 달라지고,
그러면 "어느 쪽이 낫다"는 말 자체가 성립하지 않는다. 이 파일이 그 셋을 고정한다.

쓰는 법
    import common as C

    tr, va = C.load("train"), C.load("valid")
    cols   = C.feature_cols()                 # 77개 (인기도 포함)
    cols   = C.feature_cols(exclude_pop=True) # 73개 (실시간 예측용)
    tr, va = C.encode(tr, va, cols)           # 범주형 → 정수 코드

    scores = 내_모델.predict(va[cols])        # 말마다 점수 하나. 클수록 1착 후보
    print(C.report({"내 모델": scores}, va))

지켜야 할 것
    · 정렬을 바꾸지 않는다 — race_id 로 묶여 있고 LightGBM group 이 그 순서를 가정한다
    · test 는 최종 1회만 연다. 튜닝과 비교는 valid 로 한다
    · game 은 어디에도 쓰지 않는다 (사용자가 플레이할 경주)
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

DATASET = Path(__file__).resolve().parents[1] / "dataset"
sys.path.insert(0, str(DATASET))
import schema_v2 as S  # noqa: E402

SPLITS = ("train", "valid", "test")


# ─────────────────────────── 데이터 ───────────────────────────
def load(split: str) -> pd.DataFrame:
    """분할 하나를 읽고 schema_v2 의 clean() → usable() 정제까지 적용한다.

    `clean()` 이 하는 일 (result_dl.md §4-② 에서 제기된 건 — 의도가 아니라 누락이었다)
        · `X_grade` 표기 통합 — `국5`/`국5등급` 이 따로 학습되던 것을 합친다 (41 → 26레벨)
        · `F2_sire_id` 의 `'-'` 11,823행을 결측으로 — NaN 과 두 갈래로 갈려 있었다
        · 배당 특수값 `9999.9` → NaN

    성능 영향은 없다 (valid, seed 3개 평균, 이 파이프라인 그대로 측정):
        73피처  33.94% (±0.23) → 33.79% (±0.47)   −0.15%p
        77피처  39.05% (±0.10) → 39.26% (±0.26)   +0.21%p
    둘 다 시드 편차 안이다. 성능이 아니라 **표기가 갈린 채로 학습되지 않게** 하려고 넣는다.
    비교 공정성도 유지된다 — LGB·DL 이 같은 load() 를 쓰므로 양쪽에 동시에 적용된다.
    """
    if split not in SPLITS:
        raise ValueError(f"split 은 {SPLITS} 중 하나여야 한다. game 은 쓰지 않는다.")
    df = pd.read_parquet(DATASET / "model" / f"{split}.parquet")
    df = S.usable(S.clean(df))
    _assert_sorted(df)
    return df


def _assert_sorted(df: pd.DataFrame) -> None:
    """같은 race_id 가 흩어져 있으면 group 계산이 조용히 틀린다."""
    codes = pd.factorize(df["race_id"], sort=False)[0]
    if (np.diff(codes) < 0).any():
        raise RuntimeError("race_id 정렬이 깨졌다 — 셔플하지 말 것")


def feature_cols(exclude_pop: bool = False) -> list[str]:
    """exclude_pop=True 면 배당률 축(F6, tier=G)을 뺀다.

    주말 실시간 예측은 발주 직전에도 배당이 비어 있어 F6 을 쓸 수 없다.
    게임(과거 리플레이)은 배당이 확정돼 있어 쓸 수 있다 — 그래서 모델이 둘로 갈린다.
    """
    return S.features(exclude_tier=("G",)) if exclude_pop else S.features()


def encode(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str]):
    """범주형을 정수 코드로. 두 분할이 같은 사전을 쓰도록 맞춘다."""
    tr, va = tr.copy(), va.copy()
    for c in cols:
        if c in tr.columns and not pd.api.types.is_numeric_dtype(tr[c]):
            lv = sorted(set(tr[c].dropna().astype(str)) | set(va[c].dropna().astype(str)))
            for d in (tr, va):
                d[c] = pd.Categorical(d[c].astype(str), categories=lv).codes
    return tr, va


def race_groups(df: pd.DataFrame) -> np.ndarray:
    """LightGBM group 배열. 딥러닝이라면 경주 단위 배치를 만들 때 쓴다."""
    return df.groupby("race_id", sort=False).size().to_numpy()


# ─────────────────────────── 평가 ───────────────────────────
def evaluate(df: pd.DataFrame, scores: np.ndarray) -> dict:
    """경주마다 점수 최고인 말 한 마리를 골라 실제 결과와 대조한다.

    top1  그 말이 1착이었나
    top3  그 말이 3착 이내였나
    """
    if len(scores) != len(df):
        raise ValueError(f"길이 불일치: scores {len(scores)} vs df {len(df)}")
    d = df[["race_id"]].assign(_s=np.asarray(scores, float),
                               _w=df["y_win"].to_numpy(),
                               _p=df["y_plc"].to_numpy())
    pick = d.loc[d.groupby("race_id", sort=False)["_s"].idxmax()]
    n = len(pick)
    t1, t3 = pick["_w"].mean(), pick["_p"].mean()
    return {"top1": t1 * 100, "top3": t3 * 100, "n_races": n,
            "se_top1": np.sqrt(t1 * (1 - t1) / n) * 100}


def market_scores(df: pd.DataFrame) -> np.ndarray:
    """비교 기준선 — 인기 1위마. 배당률이 낮을수록 점수가 높다."""
    return -df["F6_mkt_rank"].to_numpy(float)


def random_scores(df: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """바닥 기준선 — 아무거나 찍기."""
    return np.random.default_rng(seed).random(len(df))


def report(models: dict, df: pd.DataFrame, with_baselines: bool = True) -> str:
    """여러 모델을 한 표로. models = {"이름": scores}"""
    rows = dict(models)
    if with_baselines:
        rows["시장 (인기 1위마)"] = market_scores(df)
        rows["무작위"] = random_scores(df)

    out, se = [], None
    w = max(len(k) for k in rows) + 2
    out.append(f"{'모델':<{w}}{'top-1':>9}{'top-3':>9}")
    out.append("-" * (w + 18))
    for name, sc in rows.items():
        m = evaluate(df, sc)
        se = m["se_top1"]
        out.append(f"{name:<{w}}{m['top1']:>8.1f}%{m['top3']:>8.1f}%")
    out.append("-" * (w + 18))
    out.append(f"경주 {evaluate(df, list(rows.values())[0])['n_races']:,}개 · "
               f"top-1 표준오차 ±{se:.2f}%p — 그 두 배({2*se:.1f}%p)를 넘어야 우열로 읽는다")
    return "\n".join(out)
