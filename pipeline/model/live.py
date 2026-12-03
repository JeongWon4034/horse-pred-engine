"""실경기 사전 예측 — 학습된 체크포인트로 아직 안 뛴 경주에 점수를 매긴다. 재학습 없음.

    PRE_DATE=20260911 bash build_live.sh                       # 먼저: 예정 경주를 new 분할에 넣는다
    PYTHONUTF8=1 uv run python -m model.live --date 20260911 --meet 부산경남 \
        --ckpt history_73_L20_s20260901 history_73_L20_s1 history_73_L20_s2 history_73_L20_s3 history_73_L20_s4 --lgb

무엇이 어디서 오나
  · 전처리(표준화·원핫 어휘·임베딩 어휘)는 팀 train 에서 fit — score.py 와 같다. 체크포인트와 어휘가 맞는지 assert
  · 예측 대상은 우리 원장으로 빌드한 data/build/dataset/v2/model/new.parquet 에서 --date(·--meet) 행만
  · 이력 풀은 같은 빌드의 train+valid+test+new 중 --date 보다 앞선 날짜 전부. 당일 앞 경주는 안 들어간다
    (history.build 가 날짜 < 오늘 만 허용 — 시점 누수 검사 포함)
  · LightGBM 73 은 팀 train 으로 그 자리에서 학습 (baseline 과 같은 파라미터)

산출물  experiments/pred/live_{date}[_{meet}].parquet  (race_id · chulNo · hrNo · hrName · 모델별 확률)
        같은 이름 .md — 경주별 표 (사전 공개용)
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .categorical import EMBED_COLS, encode_cats, fit_vocabs
from .data import feature_cols, fit_encoder, flatten_scores, load, to_races
from .evaluate import PRED_DIR, win_probs
from .history import POOL_COLS, build as build_hist, fit_stats
from .team import DATA, S
from .train import RUNS, build, predict

LIVE = DATA / "build" / "dataset" / "v2" / "model"


def load_target(date: int, meet: str | None) -> pd.DataFrame:
    # clean() 을 걸지 않는다 — 체크포인트는 팀 load()(f17ca36, usable 만) 의 raw 표기로 학습됐다.
    # 통합하면 '제4등급'→'제4' 가 원핫 어휘 밖으로 나가고 '국6등급'→'국6' 은 2010년대 표기 칸에 꽂힌다.
    df = pd.read_parquet(LIVE / "new.parquet")
    df = df[df["rcDate"] == date]
    if meet:
        code = {"서울": 1, "제주": 2, "부산경남": 3, "부경": 3}[meet]
        df = df[df["meet"].astype(int) == code]
    assert len(df), f"{date} {meet or ''} 행이 없다 — PRE_DATE 로 빌드했나"
    # 육종가·근친도는 우리 빌드에 재료가 없어 열이 없다 — 학습 때도 63~86% 결측이던 칸. NaN 으로 둔다
    for c in S.features():
        if c not in df.columns:
            df[c] = np.nan
    df = df.sort_values(["race_id", "X_chulNo"], kind="stable").reset_index(drop=True)
    return df


def load_live_pool(before: int) -> pd.DataFrame:
    frames = [S.clean(pd.read_parquet(LIVE / f"{sp}.parquet", columns=POOL_COLS))
              for sp in ("train", "valid", "test", "new")]
    pool = pd.concat(frames, ignore_index=True)
    pool = pool[pool["rcDate"] < before]
    pool["hrNo"] = pool["hrNo"].astype(str)
    pool["jkNo"] = pool["jkNo"].astype(str)
    return pool.sort_values(["hrNo", "rcDate", "race_id"], kind="stable").reset_index(drop=True)


def score_dl(ckpt: str, df: pd.DataFrame, tr_df: pd.DataFrame, pool: pd.DataFrame) -> np.ndarray:
    ck = torch.load(RUNS / f"{ckpt}.pt", weights_only=False)
    kind, market = ck["kind"], ck["market"]
    assert not market, "실시간 예측은 배당 없는 73피처 모델만"
    m = re.search(r"_L(\d+)", ckpt)
    hist_len = ck.get("hist_len", int(m.group(1)) if m else 10)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cols = feature_cols(exclude_pop=True)
    enc = fit_encoder(tr_df, cols)
    assert enc.names == ck["names"], "인코더가 학습 때와 다르다"
    vocabs = fit_vocabs(tr_df, EMBED_COLS) if kind != "linear" else {}
    for c, v in vocabs.items():
        assert v.index == ck["vocabs"][c], f"{c} 어휘가 학습 때와 다르다"

    extra = {}
    if kind in ("embed", "history", "attn"):
        extra["cat"] = encode_cats(df, vocabs)
    if kind in ("history", "attn"):
        stats = fit_stats(pool, int(tr_df["rcDate"].max()))
        extra["hist"], extra["hist_len"] = build_hist(df, pool, stats, L=hist_len)
        n = extra["hist_len"]
        print(f"  [{ckpt}] 이력 평균 {n.mean():.1f}/{hist_len}, 이력 0개 {np.mean(n == 0)*100:.0f}%")
    races = to_races(df, enc, extra)
    model = build(kind, enc, vocabs, dev)
    model.load_state_dict(ck["state"])
    T = {k: torch.as_tensor(v, device=dev) for k, v in races.extra.items()}
    return flatten_scores(predict(model, races, T, dev), races)


def score_lgb(df: pd.DataFrame, tr_df: pd.DataFrame) -> np.ndarray:
    import baseline_lgbm as B
    _, s, _ = B.train_and_score(tr_df, df, True)
    return s


def to_markdown(df: pd.DataFrame, probs: dict[str, np.ndarray], date: int, meet: str | None) -> str:
    lines = [f"# 사전 예측 {date} {meet or ''}", "",
             "확률은 경주 내 softmax(온도 1). 배당 미사용(73피처). 마체중은 모델 피처가 아니라 계량 전이어도 무관.", ""]
    for rid, g in df.groupby("race_id", sort=False):
        idx = g.index.to_numpy()
        r0 = g.iloc[0]
        lines.append(f"## {int(r0['rcNo'])}R  {int(r0['X_rcDist'])}m {r0['X_grade']}  {len(g)}두")
        lines.append("")
        head = "| 번 | 마명 | 기수번호 | " + " | ".join(probs) + " |"
        lines.append(head)
        lines.append("|---:|---|---|" + "---:|" * len(probs))
        key = list(probs)[-1]
        order = np.argsort(-probs[key][idx])
        for j in order:
            i = idx[j]
            row = df.loc[i]
            cells = " | ".join(f"{probs[k][i]*100:5.1f}" for k in probs)
            lines.append(f"| {int(row['X_chulNo'])} | {row['hrName']} | {row['jkNo']} | {cells} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=int, required=True)
    ap.add_argument("--meet", default=None, help="서울|제주|부산경남. 없으면 그날 전부")
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--lgb", action="store_true")
    ap.add_argument("--w-dl", type=float, default=0.8, help="앙상블에서 S3 평균 확률의 비중")
    a = ap.parse_args()
    torch.manual_seed(0)

    tr_df = load("train")
    df = load_target(a.date, a.meet)
    pool = load_live_pool(a.date)
    print(f"대상 {df['race_id'].nunique()}경주 {len(df)}두 · 이력 풀 {len(pool):,}행 (< {a.date})")

    probs: dict[str, np.ndarray] = {}
    dl = []
    for c in a.ckpt:
        dl.append(win_probs(df, score_dl(c, df, tr_df, pool)))
    if dl:
        probs["S3"] = np.mean(dl, axis=0)
    if a.lgb:
        probs["LGB"] = win_probs(df, score_lgb(df, tr_df))
    if dl and a.lgb:
        probs["앙상블"] = a.w_dl * probs["S3"] + (1 - a.w_dl) * probs["LGB"]

    name = f"live_{a.date}" + (f"_{a.meet}" if a.meet else "")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = df[["race_id", "rcNo", "X_chulNo", "hrNo", "hrName", "jkNo"]].copy()
    for k, v in probs.items():
        out[k] = v.astype(np.float32)
    out.to_parquet(PRED_DIR / f"{name}.parquet", index=False)
    md = to_markdown(df, probs, a.date, a.meet)
    Path(PRED_DIR / f"{name}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"→ {PRED_DIR / name}.parquet / .md")


if __name__ == "__main__":
    main()
