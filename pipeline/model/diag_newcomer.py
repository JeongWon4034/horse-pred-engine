"""진단 — 신마가 많은 경주에서 S3 가 얼마나 무너지나, 기수만 보는 기준선이 거기서 S3 를 이기나.

    PYTHONUTF8=1 uv run python -m model.diag_newcomer

valid 1,254경주만 쓴다(test 미개봉). 저장된 예측(experiments/pred)을 읽으므로 재학습 없음.
경주를 '신마 비율'(F1_first_start 평균)로 묶고, 묶음마다 top-1(동점 1/k 가중)·top-3 를 찍는다.
기준선
  · JK365   F3_jk_win_rate_365 로만 줄 세움 (기수 최근 1년 승률)
  · JKlife  F3_jk_win_rate_life
  · 시장     F6_mkt_prob (참고. 실시간 조건에선 못 쓴다)
마지막에 '신마 비율 ≥ 임계' 경주에만 S3 확률과 기수 softmax 를 섞는 사후 블렌드(처방 C)를 훑는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load
from .evaluate import load_pred, win_probs

SEEDS = ["history_73_L20_s20260901", "history_73_L20_s1", "history_73_L20_s2", "history_73_L20_s3", "history_73_L20_s4"]
BINS = [(-0.01, 0.0, "신마 0%"), (0.0, 0.25, "0~25%"), (0.25, 0.5, "25~50%"), (0.5, 1.01, "50%+")]


def top1_tie(df: pd.DataFrame, s: np.ndarray) -> pd.Series:
    """경주별 적중 점수. 최고점 동점이면 그중 1착마 수 / 동점 수."""
    d = df[["race_id", "y_win"]].assign(_s=np.asarray(s, float))
    mx = d.groupby("race_id", sort=False)["_s"].transform("max")
    top = d[d["_s"] >= mx - 1e-12]
    g = top.groupby("race_id", sort=False)
    return g["y_win"].sum() / g.size()


def top3(df: pd.DataFrame, s: np.ndarray) -> pd.Series:
    d = df[["race_id", "y_plc"]].assign(_s=np.asarray(s, float))
    pick = d.loc[d.groupby("race_id", sort=False)["_s"].idxmax()]
    return pick.set_index("race_id")["y_plc"].astype(float)


def main() -> None:
    va = load("valid")
    va = va.sort_values(["race_id", "X_chulNo"], kind="stable").reset_index(drop=True)
    s3 = np.mean([load_pred(va, k) for k in SEEDS], axis=0)
    p_s3 = win_probs(va, s3)
    lgb = load_pred(va, "lgb_73")

    fill = lambda c: va[c].fillna(va[c].median()).to_numpy(float)
    cands = {
        "S3 seed5": s3,
        "LGB73": lgb,
        "JK365": fill("F3_jk_win_rate_365"),
        "JKlife": fill("F3_jk_win_rate_life"),
        "JKdist": fill("F3_jk_win_rate_dist"),
        "시장": va["F6_mkt_prob"].fillna(0).to_numpy(float),
    }
    race = va.groupby("race_id", sort=False).agg(new=("F1_first_start", "mean"), n=("hrNo", "size"),
                                                 win_new=("F1_first_start", lambda s: float(s.iloc[np.argmax(va.loc[s.index, "y_win"].to_numpy())])))
    t1 = pd.DataFrame({k: top1_tie(va, v) for k, v in cands.items()})
    t3 = pd.DataFrame({k: top3(va, v) for k, v in cands.items()})
    t1["new"] = race["new"]; t3["new"] = race["new"]

    print(f"valid {len(race)}경주 · 신마 비율 평균 {race['new'].mean()*100:.1f}% · 1착마가 신마인 경주 {race['win_new'].mean()*100:.1f}%\n")
    print("== top-1 (%) — 경주를 신마 비율로 묶음 ==")
    rows = []
    for lo, hi, name in BINS:
        m = (t1["new"] > lo) & (t1["new"] <= hi)
        r = {"묶음": name, "경주": int(m.sum()), "1착=신마%": round(race.loc[m.to_numpy(), "win_new"].mean() * 100, 1)}
        r.update({k: round(t1.loc[m, k].mean() * 100, 1) for k in cands})
        rows.append(r)
    r = {"묶음": "전체", "경주": len(t1), "1착=신마%": round(race["win_new"].mean() * 100, 1)}
    r.update({k: round(t1[k].mean() * 100, 1) for k in cands}); rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n== top-3 (%) ==")
    rows = []
    for lo, hi, name in BINS:
        m = (t3["new"] > lo) & (t3["new"] <= hi)
        rows.append({"묶음": name, "경주": int(m.sum()), **{k: round(t3.loc[m, k].mean() * 100, 1) for k in cands}})
    print(pd.DataFrame(rows).to_string(index=False))

    # S3 가 신마 경주에서 신마를 얼마나 고르나 vs 실제 1착 신마 비율
    pick = va.loc[pd.Series(p_s3).groupby(va["race_id"], sort=False).idxmax().to_numpy()]
    pick_new = pick.set_index("race_id")["F1_first_start"].astype(float)
    print("\n== S3 1위 픽이 신마인 비율 vs 실제 1착이 신마인 비율 ==")
    for lo, hi, name in BINS[1:]:
        m = (race["new"] > lo) & (race["new"] <= hi)
        print(f"  {name:8s} 픽=신마 {pick_new[m].mean()*100:5.1f}%  실제 1착=신마 {race.loc[m, 'win_new'].mean()*100:5.1f}%")

    # 처방 C 미리보기: 신마 비율 ≥ thr 경주에서 S3 확률 (1-a) + 기수365 softmax(온도 τ) a
    print("\n== 사후 블렌드 (신마 비율 ≥ thr 경주만, 나머지는 S3 그대로) — top-1 전체 % ==")
    jk = fill("F3_jk_win_rate_365")
    base = t1["S3 seed5"].mean() * 100
    print(f"  기준 S3 {base:.2f}")
    for thr in (0.25, 0.5):
        m_race = race["new"] >= thr
        m_row = va["race_id"].isin(race.index[m_race]).to_numpy()
        for tau in (0.05, 0.1):
            p_jk = win_probs(va, jk / tau)
            line = []
            for a in (0.2, 0.4, 0.6, 0.8, 1.0):
                mix = p_s3.copy()
                mix[m_row] = (1 - a) * p_s3[m_row] + a * p_jk[m_row]
                v = top1_tie(va, mix).mean() * 100
                line.append(f"a={a}: {v:.2f}({v-base:+.2f})")
            print(f"  thr {thr} τ {tau} ({int(m_race.sum())}경주)  " + "  ".join(line))


if __name__ == "__main__":
    main()
