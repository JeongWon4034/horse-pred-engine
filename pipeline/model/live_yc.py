"""영천 예측 — live.py 의 포크. 학습 없이 기존 체크포인트로 영천(meet=4)만 점수를 매긴다.

    bash build_yc.sh                                           # 먼저: 영천을 new 분할에 넣는다
    PYTHONUTF8=1 uv run python -m model.live_yc --date 20260920 \\
        --ckpt attn_73 attn_73_s1 attn_73_s2 --lgb --score

live.py 와 다른 점
  · 대상·이력 풀을 data/build_yc/ 에서 읽는다 (본 빌드 data/build 는 건드리지 않음)
  · meet 필터에 영천(4) 추가. --meet 생략 시 기본값이 영천
  · --score: 결과가 이미 나온 경주면 실제 착순과 대조해 top-1/top-3 를 찍는다
  · load_target 에서 S.clean() 을 걸지 않는다 — 체크포인트는 raw 등급 표기로 학습됐다

주의 — 영천은 학습에 없는 경마장
  · F4_hr_meet_win_rate(경마장별 승률)는 영천에서 전부 결측. 팀 빌더가 NaN → 중앙값으로 대체
  · 영천 자체 경주의 y_speed_fig 는 par(기준시간) 없음. 예측엔 안 쓰이므로 무관
  · 이력 피처(F1·F3·F5)는 그 말의 과거 부경 경주에서 계산되므로 정상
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

LIVE = DATA / "build_yc" / "dataset" / "v2" / "model"
MEET_CODE = {"서울": 1, "제주": 2, "부산경남": 3, "부경": 3, "영천": 4}


def load_target(date: int, meet: str) -> pd.DataFrame:
    df = pd.read_parquet(LIVE / "new.parquet")
    df = df[(df["rcDate"] == date) & (df["meet"].astype(int) == MEET_CODE[meet])]
    assert len(df), f"{date} {meet} 행이 없다 — build_yc.sh 를 돌렸나 (사전 예측이면 PRE_DATE=)"
    for c in S.features():
        if c not in df.columns:
            df[c] = np.nan
    return df.sort_values(["race_id", "X_chulNo"], kind="stable").reset_index(drop=True)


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


def is_pre_race(g: pd.DataFrame) -> bool:
    """발주 전 행인가. PRE_DATE 빌드가 필터 통과용으로 ord=chulNo 를 박아두므로 그 흔적으로 판별.
    (전원이 자기 마번 그대로 들어오는 실제 경주는 사실상 없다)"""
    if "y_ord" not in g.columns or g["y_ord"].isna().any():
        return True
    return bool((g["y_ord"].to_numpy() == g["X_chulNo"].to_numpy()).all())


def score_against_actual(df: pd.DataFrame, probs: dict[str, np.ndarray]) -> list[str]:
    """결과가 나온 경주만 실제 착순과 대조. 발주 전 경주는 뺀다."""
    done = [rid for rid, g in df.groupby("race_id", sort=False) if not is_pre_race(g)]
    pend = df["race_id"].nunique() - len(done)
    if not done:
        return [f"(결과 없음 — 사전 예측 {pend}경주)"]
    out = ["## 채점", "", f"완료 {len(done)}경주 기준. 발주 전 {pend}경주는 제외.", "",
           "| 모델 | top-1 | top-3 | 경주 |", "|---|---:|---:|---:|"]
    for k, p in probs.items():
        h1 = h3 = n = 0
        for _, g in df.groupby("race_id", sort=False):
            idx = g.index.to_numpy()
            if is_pre_race(g):
                continue
            true1 = idx[g["y_ord"].to_numpy() == 1]
            if not len(true1):
                continue
            order = idx[np.argsort(-p[idx])]
            h1 += int(order[0] == true1[0])
            h3 += int(true1[0] in order[:3])
            n += 1
        if n:
            out.append(f"| {k} | {h1/n*100:.0f}% ({h1}/{n}) | {h3/n*100:.0f}% ({h3}/{n}) | {n} |")
    # 인기 1위마 기준선 (배당이 있을 때만)
    if "F6_mkt_rank" in df.columns and df["F6_mkt_rank"].notna().any():
        h1 = h3 = n = 0
        for _, g in df.groupby("race_id", sort=False):
            if is_pre_race(g) or g["F6_mkt_rank"].isna().all():
                continue
            fav = g.loc[g["F6_mkt_rank"].idxmin(), "y_ord"]
            h1 += int(fav == 1)
            h3 += int(fav <= 3)
            n += 1
        if n:
            out.append(f"| (시장) 인기1위 | {h1/n*100:.0f}% ({h1}/{n}) | {h3/n*100:.0f}% ({h3}/{n}) | {n} |")
    out.append("")
    return out


def to_markdown(df: pd.DataFrame, probs: dict[str, np.ndarray], date: int, meet: str, score: bool) -> str:
    lines = [f"# 영천 예측 {date} {meet}", "",
             "확률은 경주 내 softmax(온도 1). 배당 미사용(73피처). 영천은 학습에 없는 경마장 — 이력 피처만으로 예측.", ""]
    for rid, g in df.groupby("race_id", sort=False):
        idx = g.index.to_numpy()
        r0 = g.iloc[0]
        pre = is_pre_race(g)
        tag = "  [발주 전]" if pre else "  [완료]"
        lines.append(f"## {int(r0['rcNo'])}R  {int(r0['X_rcDist'])}m {r0['X_grade']}  {len(g)}두{tag}")
        lines.append("")
        head = "| 번 | 마명 | 기수번호 | " + " | ".join(probs) + (" |" if pre else " | 실제 |")
        lines.append(head)
        lines.append("|---:|---|---|" + "---:|" * len(probs) + ("" if pre else "---:|"))
        key = list(probs)[-1]
        order = np.argsort(-probs[key][idx])
        for j in order:
            i = idx[j]
            row = df.loc[i]
            cells = " | ".join(f"{probs[k][i]*100:5.1f}" for k in probs)
            act = " |" if pre else f" | {int(row['y_ord'])}착 |"
            lines.append(f"| {int(row['X_chulNo'])} | {row['hrName']} | {row['jkNo']} | {cells}{act}")
        lines.append("")
    if score:
        lines += score_against_actual(df, probs)
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=int, required=True)
    ap.add_argument("--meet", default="영천")
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--lgb", action="store_true")
    ap.add_argument("--w-dl", type=float, default=0.8)
    ap.add_argument("--score", action="store_true", help="결과가 있으면 실제 착순과 대조")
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

    name = f"live_{a.date}_{a.meet}"
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = df[["race_id", "rcNo", "X_chulNo", "hrNo", "hrName", "jkNo"]].copy()
    if "y_ord" in df.columns:
        out["y_ord"] = df["y_ord"]
    for k, v in probs.items():
        out[k] = v.astype(np.float32)
    out.to_parquet(PRED_DIR / f"{name}.parquet", index=False)
    md = to_markdown(df, probs, a.date, a.meet, a.score)
    Path(PRED_DIR / f"{name}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"→ {PRED_DIR / name}.parquet / .md")


if __name__ == "__main__":
    main()
