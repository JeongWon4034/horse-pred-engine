"""
LightGBM 기준선 — 딥러닝과 비교할 때 넘어야 할 선

랭킹 문제이므로 이진분류가 아니라 lambdarank 를 쓴다.
경주를 group 으로 묶어 "이 경주 안에서 누가 위인가"를 직접 최적화한다.

실행
    python baseline_lgbm.py            # valid 로 평가 (기본 — 비교는 여기서)
    python baseline_lgbm.py --test     # test 로 평가 (최종 1회만)
"""

import argparse

import lightgbm as lgb
import numpy as np

import common as C

PARAMS = dict(
    objective="lambdarank",          # 랭킹 목적함수 — 경주 단위로 순위를 맞춘다
    metric="ndcg", ndcg_eval_at=[3],
    lambdarank_truncation_level=5,   # 상위 5착까지 본다
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=200,            # 과적합이 심한 데이터라 크게 잡는다
    feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=1,
    verbose=-1, seed=0, num_threads=4,
)
N_ROUND = 200   # valid 최고점이 200 근처. 늘리면 train 만 오른다


def train_and_score(tr, ev, exclude_pop: bool):
    cols = C.feature_cols(exclude_pop=exclude_pop)
    a, b = C.encode(tr, ev, cols)
    ds = lgb.Dataset(a[cols].to_numpy(float),
                     label=a["y_rel"].to_numpy(),
                     group=C.race_groups(a))          # 순서 그대로 — 셔플 금지
    model = lgb.train(PARAMS, ds, num_boost_round=N_ROUND)
    return model, model.predict(b[cols].to_numpy(float)), cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true",
                    help="test 로 평가한다. 최종 1회만 쓸 것")
    args = ap.parse_args()
    split = "test" if args.test else "valid"

    tr = C.load("train")
    ev = C.load(split)
    print(f"학습 {len(tr):,}두 / 평가 {len(ev):,}두 · {ev['race_id'].nunique():,}경주 [{split}]\n")

    scores, importances = {}, {}
    for name, xp in (("LightGBM 77피처", False), ("LightGBM 73피처 (인기도 제외)", True)):
        m, s, cols = train_and_score(tr, ev, xp)
        scores[name] = s
        importances[name] = (m, cols)
    print(C.report(scores, ev))

    m, cols = importances["LightGBM 73피처 (인기도 제외)"]
    imp = sorted(zip(cols, m.feature_importance("gain")), key=lambda x: -x[1])
    tot = sum(v for _, v in imp) or 1
    print("\n[기여도 상위 8개 · 인기도 제외 모델]")
    for c, v in imp[:8]:
        print(f"  {c:<28}{v/tot*100:>5.1f}%")


if __name__ == "__main__":
    main()
