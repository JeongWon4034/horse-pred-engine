"""사전 예측 채점 — 끝난 경주의 확정 결과·배당을 API 로 받아 live_{date}_{meet}.parquet 와 맞춘다.

    PYTHONUTF8=1 uv run python -m model.live_check --date 20260911

경주마다 우리 1위마의 착순, 시장 1위마(확정 단승 최저 배당)의 착순, 둘의 일치 여부, 경주 내 확률 상관을 찍는다.
배당은 경주 후에만 API 에 들어오므로 "사전에 시장을 봤다"가 아니라 "사후에 시장과 비교했다"이다.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ingest.ledger import call, key
from .evaluate import PRED_DIR

MEET_FILE = {"서울": "서울", "제주": "제주", "부경": "부산경남"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=int, required=True)
    a = ap.parse_args()
    rows, _ = call(key(), f"rc_date={a.date}")
    d = pd.DataFrame(rows)
    for c in ("ord", "rcNo", "chulNo"):
        d[c] = d[c].astype(int)
    d["w"] = pd.to_numeric(d["winOdds"], errors="coerce")

    tot = []
    for meet, g_meet in d.groupby("meet"):
        f = PRED_DIR / f"live_{a.date}_{MEET_FILE.get(meet, meet)}.parquet"
        if not f.exists():
            continue
        pred = pd.read_parquet(f)
        pred["rcNo"] = pred["rcNo"].astype(int)
        pred["chulNo"] = pred["X_chulNo"].astype(int)
        key_col = "앙상블" if "앙상블" in pred.columns else "S3"
        print(f"\n== {meet} ==")
        for rc, g in g_meet.groupby("rcNo"):
            g = g[g["ord"].between(1, 16)]
            if len(g) == 0 or g["ord"].max() == 0 or g["w"].max() <= 0:
                continue                                    # 아직 안 뛴 경주
            g = g.assign(mkt=(1 / g["w"]) / (1 / g["w"]).sum())
            p = pred[pred["rcNo"] == rc][["chulNo", "hrName", key_col]].rename(columns={key_col: "ours"})
            if p.empty:
                continue
            m = g[["chulNo", "ord", "w", "mkt"]].merge(p, on="chulNo")
            t = m.sort_values("mkt", ascending=False).iloc[0]
            o = m.sort_values("ours", ascending=False).iloc[0]
            win = int(m[m["ord"] == 1]["chulNo"].iloc[0])
            top3 = m.sort_values("ours", ascending=False)["chulNo"].head(3).tolist()
            corr = np.corrcoef(m["mkt"], m["ours"])[0, 1]
            tot.append((o["ord"] == 1, o["ord"] <= 3, t["ord"] == 1, o["chulNo"] == t["chulNo"]))
            print(f"{rc}R  1착 {win}번 · 우리 1위 {int(o.chulNo)}번 {o.hrName}({o.ours*100:.0f}%) {int(o.ord)}착"
                  f" · 시장 1위 {int(t.chulNo)}번 {t.hrName}({t.mkt*100:.0f}%, {t.w}배) {int(t.ord)}착"
                  f" · {'일치' if o.chulNo == t.chulNo else '불일치'} · 상관 {corr:.2f} · 우리 1·2·3위 {top3}")
    if tot:
        h = pd.DataFrame(tot, columns=["win", "plc", "mkt_win", "same"])
        n = len(h)
        print(f"\n{n}경주 — 우리 1착 {h.win.sum()}/{n} ({h.win.mean()*100:.0f}%) · 3착내 {h.plc.sum()}/{n}"
              f" · 시장 1착 {h.mkt_win.sum()}/{n} ({h.mkt_win.mean()*100:.0f}%) · 픽 일치 {h.same.sum()}/{n}")
        s = h[h.same]; ds = h[~h.same]
        if len(s):
            print(f"  일치 {len(s)}경주: 우리 {s.win.mean()*100:.0f}%  · 불일치 {len(ds)}경주: 우리 {ds.win.mean()*100:.0f}% / 시장 {ds.mkt_win.mean()*100:.0f}%" if len(ds) else
                  f"  일치 {len(s)}경주: 우리 {s.win.mean()*100:.0f}%")


if __name__ == "__main__":
    main()
