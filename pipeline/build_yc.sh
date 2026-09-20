#!/usr/bin/env bash
# 영천 예측용 빌드 — build_live.sh 의 포크. 본 빌드(data/build)는 건드리지 않는다.
#
#   cd pipeline && bash build_yc.sh                      # 결과가 나온 영천 경주 (사후 채점용)
#   cd pipeline && PRE_DATE=20260927 bash build_yc.sh    # 발주 전 예정 경주 (사전 예측용)
#
# 산출  data/build_yc/dataset/v2/model/{train,valid,test,game,new}.parquet
#       영천(meet=4)은 날짜와 무관하게 전부 "new" 로 간다 — 학습·검증·평가 어디에도 안 들어감
#
# build_live.sh 와 다른 점
#   · 원장 = ledger_api.csv + ledger_yc.csv (영천은 API 가 meet 을 안 줘서 ledger_yc 가 채움)
#   · 패치③ MEET_CODE/MEET_NAME 에 영천:4 추가 — 없으면 map() 이 NaN 을 내고 race_id 가 깨진다
#   · 패치④ SECT_ORD/SECT_TIME[4] = [3] — 영천 구간기록은 부경 형식(bu*). 순회경마라 같은 체계
#   · 패치① 확장: meet==4 → 무조건 "new". 8/24·8/25·8/31 시운전 경주가 test 로 새는 걸 막는다
set -euo pipefail

TEAM="${TEAM_REPO:-$HOME/Desktop/S15P21A304}"
B=data/build_yc

[ -f data/raw/ledger_api.csv ] || { echo "본 원장이 없다: uv run python -m ingest.ledger"; exit 1; }
[ -f data/raw/ledger_yc.csv ]  || { echo "영천 원장이 없다: uv run python -m ingest.ledger_yc"; exit 1; }
[ -d "$TEAM/.git" ] || { echo "팀 레포를 못 찾았다: $TEAM"; exit 1; }

mkdir -p "$B/data/raw" "$B/dataset/v2/model" "$B/dataset/v2/game" "$B/dataset/v2/sim"
for f in schema_v2.py aux_join.py ebv_join.py build_v2.py validate_v2.py; do
  git -C "$TEAM" show origin/develop:docs/dataset/$f > "$B/$f"
done
git -C "$TEAM" show origin/develop:docs/dataset/game_holdout.json > "$B/dataset/v2/game_holdout.json"
echo "팀 빌더 기준: $(git -C "$TEAM" log origin/develop -1 --format='%h %s')"

# ── 원장 합치기 ──────────────────────────────────────────────────────
PYTHONUTF8=1 uv run python - <<'PY'
import os
import pandas as pd
main = pd.read_csv("data/raw/ledger_api.csv", dtype=str, low_memory=False, keep_default_na=False)
yc   = pd.read_csv("data/raw/ledger_yc.csv",  dtype=str, low_memory=False, keep_default_na=False)
assert list(main.columns) == list(yc.columns), "컬럼 순서가 다르다 — ledger_yc 를 다시 받을 것"
d = pd.concat([main, yc], ignore_index=True)
d["meet"] = d["meet"].replace({"부경": "부산경남"})
print(f"원장 본 {len(main):,} + 영천 {len(yc):,} = {len(d):,}행")

pre = os.environ.get("PRE_DATE")
if pre:
    m = (d["rcDate"] == pre) & (d["ord"] == "0")
    fin = pd.to_numeric(d["ord"], errors="coerce").between(1, 16)
    d.loc[m, "ord"] = d.loc[m, "chulNo"]
    for c in ("rcTime", "winOdds", "plcOdds"):
        d.loc[m, c] = ""
    for meet in d.loc[m, "meet"].unique():
        mm = m & (d["meet"] == meet)
        g = d[(d["rcDate"] == pre) & fin & (d["meet"] == meet)]
        src = f"{pre} "
        if g.empty:
            g = d[(d["rcDate"] < pre) & fin & (d["meet"] == meet)]
            g = g[g["rcDate"] == g["rcDate"].max()]
            src = f"직전 개최일 {g['rcDate'].iloc[0]} "
        last = g.loc[g["rcNo"].astype(int).idxmax()]
        d.loc[mm, "track"] = last["track"]
        d.loc[mm, "weather"] = last["weather"]
        print(f"  {meet}: 예정 {mm.sum()}행 ← 주로 '{last['track']}' 날씨 '{last['weather']}' ({src}{int(last['rcNo'])}R 기준)")
    print(f"사전 예측 대상 {pre}: {m.sum()}행")
d.to_csv("data/build_yc/data/raw/ledger_2010_2026.csv", index=False, encoding="utf-8-sig")
PY

# ── 혈통 ─────────────────────────────────────────────────────────────
if [ -f data/raw/pedigree_api.json ]; then
PYTHONUTF8=1 uv run python - <<'PY'
import json, csv, io
ped = json.load(open("data/raw/pedigree_api.json", encoding="utf-8"))
with io.open("data/build_yc/data/raw/aux_pedigree.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["hrNo","faHrNo","faHrName","moHrNo","moHrName","damsireNo","damsireName","src"])
    w.writeheader()
    for r in ped:
        hn = str(r.get("hrNo","")).strip()
        if hn:
            w.writerow({"hrNo":hn, "faHrNo":str(r.get("faHrNo","")).strip(), "faHrName":str(r.get("faHrName","")).strip(),
                        "moHrNo":str(r.get("moHrNo","")).strip(), "moHrName":str(r.get("moHrName","")).strip(),
                        "damsireNo":"", "damsireName":"", "src":"API8_2"})
print(f"혈통 {len(ped):,}두")
PY
else
  echo "혈통 JSON 없음 — F2_sire_* 결측"
fi

# ── 패치 4개 ─────────────────────────────────────────────────────────
PYTHONUTF8=1 uv run python - <<'PY'
import io
p = "data/build_yc/build_v2.py"
s = io.open(p, encoding="utf-8").read()

def sub(old, new, tag):
    global s
    assert old in s, f"{tag} 대상을 못 찾았다 — 팀 빌더가 바뀌었나"
    s = s.replace(old, new)

# ③ 경마장 코드
sub('MEET_CODE = {"서울": 1, "제주": 2, "부산경남": 3, "1": 1, "2": 2, "3": 3}',
    'MEET_CODE = {"서울": 1, "제주": 2, "부산경남": 3, "영천": 4, "1": 1, "2": 2, "3": 3, "4": 4}', "패치③")
sub('MEET_NAME = {1: "서울", 2: "제주", 3: "부산경남"}',
    'MEET_NAME = {1: "서울", 2: "제주", 3: "부산경남", 4: "영천"}', "패치③")

# ④ 구간 컬럼 — 영천 = 부경 형식
sub('''SECT_TIME = {1: {"s1f": "seS1fAccTime", "g3f": "seG3fAccTime"},
             2: {"s1f": "jeS1fTime", "g3f": "jeG3fTime"},
             3: {"s1f": "buS1fAccTime", "g3f": "buG3fAccTime"}}''',
    '''SECT_TIME = {1: {"s1f": "seS1fAccTime", "g3f": "seG3fAccTime"},
             2: {"s1f": "jeS1fTime", "g3f": "jeG3fTime"},
             3: {"s1f": "buS1fAccTime", "g3f": "buG3fAccTime"}}
SECT_ORD[4] = SECT_ORD[3]      # [패치④] 영천 = 부경 형식 (순회경마)
SECT_TIME[4] = SECT_TIME[3]''', "패치④")

# ① 분할 고정 + 영천은 무조건 new
sub('''    rest = df[~is_game]
    last = int(rest["_ordinal"].max())
    t0 = last - S.TEST_WEEKS * 7
    v0 = t0 - S.VALID_WEEKS * 7
    df.loc[~is_game & (df["_ordinal"] > t0), "split"] = "test"
    df.loc[~is_game & (df["_ordinal"] > v0) & (df["_ordinal"] <= t0), "split"] = "valid"''',
    '''    # [패치①] 분할 경계를 팀 parquet 과 같은 날짜로 고정. 그 뒤 경주는 "new".
    d = df["rcDate"].astype("Int64")
    df.loc[~is_game & (d > 20251109) & (d <= 20260510), "split"] = "valid"
    df.loc[~is_game & (d > 20260510) & (d <= 20260830), "split"] = "test"
    df.loc[~is_game & (d > 20260830), "split"] = "new"
    # [패치① 확장] 영천(meet=4)은 날짜 무관 전부 "new" — 학습·검증·평가 어디에도 안 들어감
    df.loc[df["meet"] == 4, "split"] = "new"''', "패치①")

# ② 등급 정규화 해제
sub('    df["rank"] = df["rank"].map(S.normalize_grade)',
    '    # [패치②] 등급 정규화 해제 — 체크포인트 학습 조건(정규화 전)과 맞춤\n    # df["rank"] = df["rank"].map(S.normalize_grade)', "패치②")

s = s.replace('    for sp in ("train", "valid", "test", "game"):',
              '    for sp in ("train", "valid", "test", "game", "new"):')
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("패치 4개 적용")
PY

cd "$B" && PYTHONUTF8=1 uv run --project ../.. python build_v2.py model
