"""영천(meet=4) 원장 — 본 원장과 분리해서 따로 받는다.

    cd pipeline && uv run python -m ingest.ledger_yc            # 2025~2026
    cd pipeline && uv run python -m ingest.ledger_yc --reset

산출  data/raw/ledger_yc.csv   (컬럼 순서 = ledger_api.csv 와 동일)

왜 따로 받나
  · 영천은 2026-09 시범운영 시작(12주 72경주). 학습엔 안 넣고 예측만 한다.
    본 원장(ledger_api.csv)에 섞으면 학습·분할 규약이 흔들린다.
  · API 응답에 `meet` 필드가 없다 (서울·제주·부경은 있음). 여기서 "영천" 을 직접 채운다.
  · 구간기록은 부경 형식(bu* 접두사)으로 온다 — 순회경마라 부경 체계를 그대로 쓴다.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from .ledger import BASE, fetch, header_of

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

MAIN = ROOT / "data" / "raw" / "ledger_api.csv"
OUT = ROOT / "data" / "raw" / "ledger_yc.csv"
MEET_CODE, MEET_NAME = 4, "영천"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("y0", nargs="?", type=int, default=2025)
    ap.add_argument("y1", nargs="?", type=int, default=2026)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()

    k = os.environ.get("KRA_API_KEY") or os.environ.get("KRA_API_KEY_ENCODED")
    assert k, "KRA_API_KEY 없음 (pipeline/.env)"

    head = header_of(MAIN)
    assert head, f"본 원장이 없다: {MAIN} — 먼저 ingest.ledger 를 돌려 헤더를 확보할 것"
    assert "meet" in head

    if a.reset:
        OUT.unlink(missing_ok=True)

    rows_all: list[dict] = []
    t0 = time.time()
    for year in range(a.y0, a.y1 + 1):
        try:
            rows = fetch(k, f"meet={MEET_CODE}&rc_year={year}")
        except Exception as e:                                   # noqa: BLE001
            print(f"  {MEET_NAME} {year}: 실패 {e}")
            continue
        for r in rows:
            r.setdefault("meet", MEET_NAME)                      # ★ API 가 안 주는 필드
        rows_all += rows
        print(f"  {MEET_NAME} {year}  {len(rows):>5,}행  ({time.time()-t0:.0f}초)", flush=True)

    extra = {c for r in rows_all for c in r} - set(head)
    if extra:
        print(f"  ! 본 원장 헤더에 없는 컬럼 무시: {sorted(extra)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head, extrasaction="ignore")
        w.writeheader()
        for r in rows_all:
            w.writerow({c: r.get(c, "") for c in head})

    days = sorted({r["rcDate"] for r in rows_all})
    print(f"\n끝. {len(rows_all):,}행 · 개최일 {len(days)}일 ({days[0] if days else '-'} ~ {days[-1] if days else '-'}) → {OUT}")


if __name__ == "__main__":
    main()
