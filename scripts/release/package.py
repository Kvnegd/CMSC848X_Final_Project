"""Package the completed experiment without replay caches or changing original evidence."""
import hashlib,json,pathlib,tarfile,subprocess
ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=ROOT/'scratch/final-release';OUT.mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
manifest={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'archives':{}}
def pack(name,files):
 files=sorted(set(p for p in files if p.is_file())); assert files,name
 rows=[]
 with tarfile.open(OUT/name,'w',dereference=True) as t:
  for p in files:
   rel=str(p.relative_to(ROOT));t.add(p,arcname=rel,recursive=False);rows.append({'path':rel,'bytes':p.stat().st_size,'sha256':sha(p)})
 manifest['archives'][name]={'bytes':(OUT/name).stat().st_size,'sha256':sha(OUT/name),'files':rows}
 print(name,len(files),(OUT/name).stat().st_size,flush=True)
r=ROOT/'runs/camgame'
pack('results.tar',list((r/'eval').rglob('*.json'))+list((r/'diagnosis').rglob('*.json'))+list(r.glob('matched_*/*/s*/metrics.jsonl'))+list(r.glob('matched_*/*/s*/*/run_meta.json'))+list(r.glob('tracker_*/*/run_meta.json'))+list(r.glob('tracker_*/*/eval/*.json'))+list(r.glob('matched_*/*/s*/snapshot_c120.json')))
pack('recordings.tar',list((r/'chases/r1').rglob('*.npz'))+list((r/'chases/r1').glob('*.json')))
pack('world-models.tar',[p for f in ['tracker_R','tracker_VR','tracker_FR'] for p in (r/f).glob('*/ckpt_18000.pt')]+[p for f in ['tracker_R','tracker_VR','tracker_FR'] for p in (r/f).glob('*/run_meta.json')])
for fam,arm in [('GR','belief'),('VR','prior')]:
 for role in ['seeker','hider']:
  files=[]
  for seed in range(3):
   d=r/f'matched_{fam}'/role/f's{seed}'/arm
   assert (d/'c120.pt').exists()
   files.extend([d/'c120.pt',d/'run_meta.json'])
  pack(f'policies-{fam}-{role}.tar',files)
pack('browser-agents.tar',list((ROOT/'web/arena/agents').glob('*.bin'))+list((ROOT/'web/arena/agents').glob('*_parity.json')))
pack('presentation.tar',list((ROOT/'presentation-assets').glob('*.mp4'))+list((ROOT/'presentation-assets').glob('*.png'))+list((ROOT/'presentation-assets').glob('*.txt'))+list((ROOT/'presentation-assets').glob('*.json'))+list((ROOT/'presentation-assets/records').rglob('*.npz'))+list((ROOT/'presentation-assets/records').rglob('*.json')))
import shutil
paper=ROOT/'CMSC848X_Final_Project/main.pdf'
shutil.copyfile(paper,OUT/'DreamCatcher-paper.pdf')
manifest['paper']={'path':str(paper.relative_to(ROOT)),'sha256':sha(paper)}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
(OUT/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.glob('*.tar')))+f'{sha(OUT/"manifest.json")}  manifest.json\n'+f'{sha(paper)}  DreamCatcher-paper.pdf\n')
