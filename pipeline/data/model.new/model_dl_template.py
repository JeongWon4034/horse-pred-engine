"""
딥러닝 모델 템플릿 — 이 인터페이스만 지키면 baseline_lgbm 과 바로 비교된다

지켜야 할 것 세 가지
  1. common.load() 로 데이터를 읽는다 (usable 정제·정렬 검증이 들어 있다)
  2. 평가는 common.report() 로만 한다 (같은 자로 재야 비교가 성립한다)
  3. 비교는 valid 로. test 는 최종 1회

경마는 분류가 아니라 랭킹 문제다
  "이 말이 1착인가"를 말마다 독립으로 맞히면 한 경주에 1착이 여러 마리 나온다.
  경주 안에서 정규화하는 손실(ListMLE / 경주 단위 softmax)을 쓰는 편이 문제에 맞는다.
  LightGBM 쪽도 같은 이유로 lambdarank 를 쓰고 있다.

실행
    python model_dl_template.py
"""

import numpy as np
import pandas as pd

import common as C

# torch 는 이 저장소에 없다. 쓰려면 requirements 에 추가할 것
# import torch
# import torch.nn as nn


# ─────────────────── 경주 단위 배치 만들기 ───────────────────
def race_batches(df: pd.DataFrame, cols: list[str], shuffle_races: bool = True,
                 seed: int = 0):
    """경주 하나가 배치 하나. 경주 안의 순서는 절대 건드리지 않는다.

    yield (X, y_ord, n)  —  X: (두수, 피처), y_ord: 착순, n: 두수
    """
    X_all = df[cols].to_numpy(np.float32)
    ordv = df["y_ord"].to_numpy()
    sizes = C.race_groups(df)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    idx = np.arange(len(sizes))
    if shuffle_races:
        np.random.default_rng(seed).shuffle(idx)   # 경주끼리만 섞는다
    for i in idx:
        s, n = starts[i], sizes[i]
        yield X_all[s:s + n], ordv[s:s + n], n


# ─────────────────── 손실 — Plackett-Luce (ListMLE) ───────────────────
def plackett_luce_loss(scores, ordv, depth: int = 5):
    """상위 depth 착까지의 순열 우도. 1착만 쓰면 경주당 정보 1개를 버리게 된다.

        P(1착=a, 2착=b, ...) = softmax(a | 전체) x softmax(b | 전체-a) x ...

    torch 로 쓸 때는 아래 numpy 를 텐서 연산으로 바꾸고 -loss 를 backward 한다.
    """
    scores = np.asarray(scores, float)
    alive = np.ones(len(scores), bool)
    loss = 0.0
    for k in range(1, min(depth, len(scores)) + 1):
        tgt = np.flatnonzero(ordv == k)
        if len(tgt) == 0:
            break
        t = tgt[0]
        s = np.where(alive, scores, -np.inf)
        loss -= s[t] - np.log(np.exp(s - s.max()).sum()) - s.max()
        alive[t] = False
    return loss


# ─────────────────── 모델 자리 ───────────────────
class MyModel:
    """여기를 채우면 된다. predict 가 말마다 점수 하나를 돌려주면 끝."""

    def __init__(self, n_features: int):
        self.n_features = n_features
        # 예: self.net = nn.Sequential(nn.Linear(n_features, 128), nn.ReLU(), ...)

    def fit(self, tr: pd.DataFrame, cols: list[str], epochs: int = 10):
        for ep in range(epochs):
            total = 0.0
            for X, ordv, n in race_batches(tr, cols, seed=ep):
                scores = self.predict_raw(X)
                total += plackett_luce_loss(scores, ordv)
                # 여기서 역전파
            print(f"  epoch {ep+1}  loss {total/len(C.race_groups(tr)):.4f}")
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        # 임시 — 지금은 첫 피처를 그대로 점수로 쓴다. 실제 모델로 교체할 것
        return np.nan_to_num(X[:, 0], nan=0.0)

    def predict(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        """평가용. df 행 순서 그대로 점수 배열을 돌려준다."""
        return self.predict_raw(df[cols].to_numpy(np.float32))


def main():
    tr, va = C.load("train"), C.load("valid")
    cols = C.feature_cols(exclude_pop=True)     # 실시간용 73피처로 비교
    tr, va = C.encode(tr, va, cols)
    print(f"학습 {len(tr):,}두 / 평가 {len(va):,}두 · 피처 {len(cols)}개\n")

    model = MyModel(len(cols))
    # model.fit(tr, cols, epochs=10)

    print(C.report({"딥러닝 (템플릿 — 미구현)": model.predict(va, cols)}, va))
    print("\n※ baseline_lgbm.py 의 73피처 기준선과 같은 표에서 비교할 것")


if __name__ == "__main__":
    main()
