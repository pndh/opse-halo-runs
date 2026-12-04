#!/bin/bash
export PATH=/root/.local/bin:$PATH
cd /root/opse/data
for d in math-ai/amc23 math-ai/aime24 math-ai/aime25 MathArena/aime_2026 MathArena/hmmt_feb_2026; do
  uvx --from "huggingface_hub[cli]>=1.0" hf download $d --repo-type dataset --local-dir raw_$(basename $d) >/dev/null 2>&1
done
for f in test6.jsonl; do curl -sL -o lcb/$f https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/$f; done
uv run -q --python 3.12 --with pandas --with pyarrow --no-project python - <<'PY'
import pandas as pd, glob, json
def load(d):
    f=sorted(x for x in glob.glob(f"raw_{d}/**/*",recursive=True) if x.endswith((".parquet",".jsonl",".json")) and "README" not in x)[0]
    return pd.read_parquet(f) if f.endswith(".parquet") else pd.read_json(f,lines=f.endswith("l"))
def col(df,*names):
    for n in names:
        if n in df.columns: return n
    raise KeyError(f"{names} not in {list(df.columns)}")
rows=[]
for d,name in [("amc23","amc23"),("aime24","aime24"),("aime25","aime25"),("aime_2026","aime26"),("hmmt_feb_2026","hmmt26")]:
    df=load(d); p=col(df,"problem","question","Problem"); a=col(df,"answer","Answer")
    for _,r in df.iterrows(): rows.append({"bench":name,"problem":str(r[p]),"answer":str(r[a]).strip()})
    print(name,len(df))
with open("math_all.jsonl","w") as f:
    for r in rows: f.write(json.dumps(r)+"\n")
print("total",len(rows))
PY
python3 -c "import json;r=[json.loads(l) for l in open('lcb/test6.jsonl')];print('lcb test6',len(r))"
