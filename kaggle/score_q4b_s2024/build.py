import json
from pathlib import Path
H=Path(__file__).resolve().parent
SCORE = r'''
import json, os
os.environ["USE_TF"]="0"; os.environ["USE_FLAX"]="0"
from pathlib import Path
import numpy as np, pandas as pd, torch
from comet import download_model, load_from_checkpoint
import sacrebleu
print("cuda", torch.cuda.is_available(), flush=True)
DA=load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
QE=load_from_checkpoint(download_model("Unbabel/wmt20-comet-qe-da"))
print("models loaded", flush=True)
HYP=None
for c in Path('/kaggle/input').rglob('hyp_nllb_b_sub4842_seed42.parquet'):
    HYP=c; break
assert HYP, 'no hyp'
d=pd.read_parquet(HYP); d['eval_id']=d.eval_id.astype(str)
OUT=Path('/kaggle/working/scores'); OUT.mkdir(parents=True, exist_ok=True)
a=d[(d.dataset=='1688')&(d.hypothesis.astype(str).str.strip().ne(''))].copy()
o=DA.predict([{"src":str(s),"mt":str(m),"ref":str(r)} for s,m,r in zip(a.source,a.hypothesis,a.reference)], batch_size=16, gpus=1)
a['score']=np.asarray(o.scores,float)
a[['eval_id','score']].to_parquet(OUT/'scores_nllb_b_sub4842_seed42_1688.parquet', index=False)
print('DA', round(float(o.system_score),4), 'n', len(a), flush=True)
t=d[(d.dataset=='tiki')&(d.hypothesis.astype(str).str.strip().ne(''))].copy()
o=QE.predict([{"src":str(s),"mt":str(m)} for s,m in zip(t.source,t.hypothesis)], batch_size=16, gpus=1)
t['score']=np.asarray(o.scores,float)
t[['eval_id','score']].to_parquet(OUT/'scores_nllb_b_sub4842_seed42_tiki.parquet', index=False)
print('QE', round(float(o.system_score),4), 'n', len(t), flush=True)
print('done', flush=True)
'''
CELLS=[("markdown","# Score NLLB B sub4842 hyp (858)\n\nCOMET-da 1688 + QE Tiki, internet để tải model."),
("code","""import subprocess, sys, os
subprocess.run([sys.executable,'-m','pip','install','-q','uv'],check=True)
subprocess.run(['uv','venv','--python','3.12','/kaggle/working/venv'],check=True)
P='/kaggle/working/venv/bin/python'
subprocess.run(['uv','pip','install','--python',P,'torch','--index-url','https://download.pytorch.org/whl/cu121'],check=True)
subprocess.run(['uv','pip','install','--python',P,'numpy<2','pandas==2.2.3','pyarrow==17.0.0','unbabel-comet>=2.2','sacrebleu'],check=True)
print('venv ready')
"""),
("code",f"""from pathlib import Path
Path('/kaggle/working/score.py').write_text({SCORE!r}, encoding='utf-8')
print('score.py ok')
"""),
("code","""import subprocess
r=subprocess.run(['/kaggle/working/venv/bin/python','/kaggle/working/score.py'],capture_output=True,text=True)
print(r.stdout[-3000:]); print(r.stderr[-3000:]); r.check_returncode()
"""),
("code","""from pathlib import Path
for p in sorted(Path('/kaggle/working/scores').glob('*.parquet')): print(p, p.stat().st_size)
""")]
nb={"cells":[{"cell_type":k,"metadata":{},"source":s.splitlines(keepends=True)} for k,s in CELLS],
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":5}
META={"id":"nadsa091/tiki-score-nllb-b-sub4842","title":"Tiki Score Nllb B Sub4842","code_file":"score.ipynb",
"language":"python","kernel_type":"notebook","is_private":True,"enable_gpu":True,"enable_tpu":False,
"enable_internet":True,"dataset_sources":["nadsa091/nllb-b-sub4842-hyp"],"kernel_sources":[],
"model_sources":[],"competition_sources":["gemma-4-developer-agent"],"machine_shape":"NvidiaL4"}
(H/'score.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
(H/'kernel-metadata.json').write_text(json.dumps(META,indent=2),encoding='utf-8')
print('wrote')
