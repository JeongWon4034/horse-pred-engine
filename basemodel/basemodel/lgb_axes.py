# -*- coding: utf-8 -*-
"""축별 LightGBM(lambdarank) 6개 — 앙상블의 머신러닝 쪽.

    uv run python -m basemodel.lgb_axes --out artifacts/ensemble

torch 를 import 하지 않는다 (lgb_baseline.py 와 같은 이유 — OpenMP 충돌). ensemble.py 가
이 스크립트를 별도 프로세스로 부른다.

축마다 config.AXIS_FEATURES[축] 만 보고 lambdarank 하나를 학습한다 — 건모 장부의
"LGB 축 랭커 6개 (31.0%)" 와 같은 구성이고, 도연 ai/model/axes.py 의 1단(축마다 LightGBM →
경주 내 백분위)과 같은 구조다. 차이는 입력이 팀 데이터셋(schema v2)이라는 것뿐이다.

산출: {out}/lgb_axes_{split}.parquet — race_id · row_id · 축 6개(경주 내 순위 백분위 0~1)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from team_paths import TEAM_DATASET, TEAM_MODEL  # noqa: E402

sys.path.insert(0, str(TEAM_MODEL))
sys.path.insert(0, str(TEAM_DATASET))
import common as C      # noqa: E402
import schema_v2 as S   # noqa: E402

import config as cfg    # noqa: E402  (basemodel/config.py — torch 없음)

AXES = cfg.AXES
PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[3],
              lambdarank_truncation_level=5, learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, seed=0, num_threads=4)
N_ROUND = 200


def load_game() -> pd.DataFrame:
    """serve.load_game 과 같은 정제(clean → usable). torch 를 안 부르려고 여기 다시 둔다."""
    df = pd.read_parquet(TEAM_DATASET / "model" / "game.parquet")
    df = S.usable(S.clean(df), drop_flat_odds=True)
    return df.reset_index(drop=True)


def encode_all(frames: list[pd.DataFrame], cols: list[str]) -> list[pd.DataFrame]:
    """범주형을 정수 코드로 — 세 분할이 같은 사전을 쓴다 (C.encode 의 3-프레임 판)."""
    frames = [f.copy() for f in frames]
    for c in cols:
        if c in frames[0].columns and not pd.api.types.is_numeric_dtype(frames[0][c]):
            lv = sorted(set().union(*[set(f[c].dropna().astype(str)) for f in frames]))
            for f in frames:
                f[c] = pd.Categorical(f[c].astype(str), categories=lv).codes
    return frames


def race_pct(df: pd.DataFrame, s: np.ndarray) -> np.ndarray:
    """경주 내 순위 백분위 (동점 평균). 높을수록 좋음."""
    return pd.Series(s, index=df.index).groupby(df["race_id"].to_numpy()).rank(pct=True).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/ensemble")
    ap.add_argument("--rounds", type=int, default=N_ROUND)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tr, va, gm = C.load("train"), C.load("valid"), load_game()
    feats = {ax: [c for c in cfg.AXIS_FEATURES[ax] if c in tr.columns] for ax in AXES}
    all_cols = sorted({c for v in feats.values() for c in v})
    tr_e, va_e, gm_e = encode_all([tr, va, gm], all_cols)
    grp = C.race_groups(tr)
    y = tr["y_rel"].to_numpy()

    res = {sp: pd.DataFrame({"race_id": d["race_id"].to_numpy(), "row_id": d["row_id"].to_numpy()})
           for sp, d in (("valid", va), ("game", gm))}
    t0 = time.time()
    for ax in AXES:
        cols = feats[ax]
        m = lgb.train(PARAMS, lgb.Dataset(tr_e[cols].to_numpy(float), label=y, group=grp),
                      num_boost_round=a.rounds)
        for sp, d in (("valid", va_e), ("game", gm_e)):
            res[sp][ax] = race_pct(d, m.predict(d[cols].to_numpy(float)))
        print(f"  {ax:12s} 피처 {len(cols):2d}  ({time.time() - t0:.0f}s)")
    for sp, d in res.items():
        d.to_parquet(out / f"lgb_axes_{sp}.parquet", index=False)
        print(f"[저장] {out / f'lgb_axes_{sp}.parquet'}  {len(d):,}행")


if __name__ == "__main__":
    main()
