# -*- coding: utf-8 -*-
"""딥러닝(6축 타워) + 머신러닝(축별 LightGBM) 앙상블 → 서비스 적재용 축 점수표.

    uv run python -m basemodel.ensemble --ckpt artifacts/runs/axis_77_s20260901_final.pt

축마다 두 모델의 **경주 내 순위 백분위**를 w : (1−w) 로 섞고 다시 경주 내 순위 백분위 ×100 으로
낸다. 계약(docs/ai/AI-CONTRACT.md §3, schema.sql:307)은 "0~100, 경주 내 순위 기반 환산" 이므로
섞은 뒤에도 그 자를 지킨다 — 그래서 온도 T = 0.0445 도 그대로 맞는다.

    ax_k  =  rank_pct( w · rank_pct(타워_k) + (1−w) · rank_pct(LGB_k) ) × 100

왜 순위끼리 섞나 — 타워는 z-score(σ=1), LGB 는 lambdarank 점수라 자가 다르다. 순위로 바꾸면
둘 다 [0,1] 균등이라 w 가 "몇 대 몇" 그대로 읽힌다.

산출 ({out}/)
  axis_scores.csv        도연 ai/model/export.py 와 같은 컬럼 — ai/tools/pool_export.py 가 그대로 읽는다
  axis_scores.meta.json  temperature 0.0445 · 축 6개 · 프리셋 가중치 · valid 검증표
  valid_report.md        타워 / LGB / 앙상블 단독 top-1·top-3 + paired bootstrap

LightGBM 은 별도 프로세스(lgb_axes.py)에서 돈다 — torch 와 OpenMP 충돌.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .evaluate import compare, hits, metrics
from .serve import Scorer, load_game
from .team import ARTIFACTS, C

AXES = cfg.AXES
TEMPERATURE = 0.0445                      # BotConfigDefaults.TEMPERATURE — 순위 백분위 자에서 맞는 값
# 도연 CSV 컬럼명 (ai/model/config.py COL · ai/tools/pool_export.py AXIS)
COL = {"CONDITION": "ax_condition", "SPEED": "ax_speed", "RUNNING": "ax_running",
       "JOCKEY": "ax_jockey", "ENVIRONMENT": "ax_env", "ABILITY": "ax_rating"}
MEET_KO = {1: "서울", 2: "제주", 3: "부산경남"}


def race_pct(df: pd.DataFrame, s: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(s, float), index=df.index) \
        .groupby(df["race_id"].to_numpy()).rank(pct=True).to_numpy()


def tower_pct(sc: Scorer, df: pd.DataFrame, split: str) -> pd.DataFrame:
    """타워 축 점수(z) → 경주 내 순위 백분위. 시장 축은 버린다 (슬라이더가 아니다)."""
    rows = sc.axis_rows(df, split)
    return pd.DataFrame({ax: race_pct(df, rows[:, i]) for i, ax in enumerate(AXES)}, index=df.index)


def blend(df: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, w: float) -> pd.DataFrame:
    return pd.DataFrame({ax: race_pct(df, w * a[ax].to_numpy() + (1 - w) * b[ax].to_numpy())
                         for ax in AXES}, index=df.index)


def equal_sum(p: pd.DataFrame) -> np.ndarray:
    return p[AXES].to_numpy().sum(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=str(ARTIFACTS / "ensemble"))
    ap.add_argument("--w", type=float, default=0.5, help="타워 비중 (0=LGB 만, 1=타워만)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-lgb", action="store_true", help="lgb_axes_*.parquet 가 이미 있으면")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # ── 1. LightGBM 축 6개 (별도 프로세스) ──────────────────────────
    if not a.skip_lgb or not (out / "lgb_axes_valid.parquet").exists():
        print("[LGB] 축별 lambdarank 6개 — 별도 프로세스")
        subprocess.run([sys.executable, str(Path(__file__).with_name("lgb_axes.py")), "--out", str(out)],
                       check=True)

    va, gm = C.load("valid"), load_game()
    lgb_va = pd.read_parquet(out / "lgb_axes_valid.parquet")
    lgb_gm = pd.read_parquet(out / "lgb_axes_game.parquet")
    for d, l in ((va, lgb_va), (gm, lgb_gm)):
        assert (d["row_id"].to_numpy() == l["row_id"].to_numpy()).all(), "행 순서가 다르다"
    lgb_va.index, lgb_gm.index = va.index, gm.index

    # ── 2. 타워 ───────────────────────────────────────────────────
    sc = Scorer(Path(a.ckpt), device=a.device)
    t0 = time.time()
    tw_va, tw_gm = tower_pct(sc, va, "valid"), tower_pct(sc, gm, "game")
    print(f"[타워] valid {len(va):,}행 · game {len(gm):,}행  ({time.time() - t0:.1f}s)")

    # ── 3. 앙상블 + valid 검증 ─────────────────────────────────────
    en_va, en_gm = blend(va, tw_va, lgb_va, a.w), blend(gm, tw_gm, lgb_gm, a.w)
    cand = {"타워 (딥러닝)": tw_va, "LGB 축별 (머신러닝)": lgb_va, f"앙상블 w={a.w}": en_va}
    for ww in (0.3, 0.7):
        cand[f"앙상블 w={ww}"] = blend(va, tw_va, lgb_va, ww)
    rows, base_hits = [], hits(va, equal_sum(tw_va))
    for name, p in cand.items():
        m = metrics(va, equal_sum(p))
        d, lo, hi = compare(hits(va, equal_sum(p)), base_hits)
        rows.append({"model": name, **m, "vs_tower": f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"})
    rep = pd.DataFrame(rows)
    print("\n[valid 1,254경주 · 균등 가중 6축 합 · 팀 채점기]")
    print(rep[["model", "top1", "top3", "logloss", "vs_tower"]].to_string(index=False,
          float_format=lambda x: f"{x:.2f}"))
    print(f"  top-1 표준오차 ±{rep['se'].iloc[0]:.2f}%p")

    # ── 4. 적재용 CSV (도연 ai/model/export.py 형식) ───────────────
    preset = np.full(len(AXES), 100 / len(AXES))            # 균등. 프리셋 적합은 export.py 의 몫
    tbl = pd.DataFrame({
        "race_id": gm["rcDate"].astype(str).str.slice(0, 8) + "|" +
                   gm["meet"].astype(int).map(MEET_KO) + "|" + gm["rcNo"].astype(int).astype(str),
        "rc_date": gm["rcDate"].astype(str).str.slice(0, 8), "meet": gm["meet"].astype(int).map(MEET_KO),
        "rc_no": gm["rcNo"].astype(int), "rc_dist": gm["X_rcDist"].astype(int),
        "dusu": gm["X_dusu"].astype(int), "chul_no": gm["X_chulNo"].astype(int),
        "hr_no": gm["hrNo"].astype(str), "hr_name": gm["hrName"].astype(str),
    })
    for ax in AXES:
        tbl[COL[ax]] = (en_gm[ax].to_numpy() * 100).round(1)
    tbl["preset_score"] = (tbl[[COL[ax] for ax in AXES]].to_numpy() @ preset / 100).round(1)
    tbl["preset_rank"] = tbl.groupby("race_id")["preset_score"] \
        .rank(ascending=False, method="first").astype(int)
    tbl["ord"] = gm["y_ord"].astype(int).to_numpy()
    # 배당은 데이터셋에 F6_mkt_prob(정규화)만 있다 — 원값은 pool_export 가 race_detail.csv 에서 채운다
    tbl["win_odds"] = np.nan
    tbl["plc_odds"] = np.nan
    tbl = tbl.sort_values(["rc_date", "meet", "rc_no", "chul_no"]).reset_index(drop=True)
    tbl.to_csv(out / "axis_scores.csv", index=False, encoding="utf-8-sig")

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": {"tower_ckpt": str(a.ckpt), "lgb": "axis lambdarank ×6 (basemodel/lgb_axes.py)",
                  "blend": f"rank_pct({a.w}·tower + {1 - a.w:.2f}·lgb) × 100, per axis"},
        "n_rows": int(len(tbl)), "n_races": int(tbl["race_id"].nunique()),
        "date_range": [str(tbl["rc_date"].min()), str(tbl["rc_date"].max())],
        "axes": [{"name": ax, "column": COL[ax], "preset_weight": int(round(w))}
                 for ax, w in zip(AXES, preset)],
        "temperature": TEMPERATURE,
        "contract": {"score": "sum(weight_i * axis_i) / 100, weights sum to 100",
                     "win_prob": "softmax(score * temperature) within race",
                     "axis_scale": "rank percentile within race, 0~100"},
        "validation": rep.to_dict(orient="records"),
    }
    (out / "axis_scores.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    (out / "valid_report.md").write_text(rep.to_string(index=False, float_format=lambda x: f"{x:.2f}"),
                                         encoding="utf-8")
    print(f"\n[저장] {out}/axis_scores.csv  {len(tbl):,}행 {tbl['race_id'].nunique():,}경주 · meta · valid_report")


if __name__ == "__main__":
    main()
