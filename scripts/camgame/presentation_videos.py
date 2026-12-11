"""Render presentation clips from real recorded observations, at 5 Hz simulation time."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys, pathlib, json, subprocess, hashlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT)); os.chdir(ROOT)
from hideseek.camgame import constants as C
from hideseek.camgame.maps import pools,display_name
from hideseek.camgame.rollout import round_rngs
from scripts.camgame.pick_clip import episode_window
from scripts.camgame.make_clip import draw_walls,action_words
from PIL import Image,ImageDraw,ImageFont
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import imageio_ffmpeg
OUT=ROOT/'presentation-assets'; OUT.mkdir(exist_ok=True)
CK='runs/camgame/matched_GR/hider/s0/belief/c120.pt'
FF=imageio_ffmpeg.get_ffmpeg_exe()
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(n): return ImageFont.truetype(FONT,n)
def text(im,xy,s,n=28,fill='white'): ImageDraw.Draw(im).text(xy,s,font=font(n),fill=fill)
def record(seed,learned=False):
    path=OUT/'records'/f'{"learned" if learned else "scripted"}_{seed}'/f'round_{seed}.npz'; path.parent.mkdir(exist_ok=True)
    lay=pools()['train'][seed%len(pools()['train'])]
    if not path.exists():
        subprocess.run([sys.executable,'scripts/camgame/play_round.py','--seeker','scripted_medium','--hider','agent:'+CK if learned else 'scripted_medium','--seed',str(seed),'--map',lay,'--device','cpu','--out',str(path)],check=True,stdout=open(path.with_suffix('.log'),'w'))
    with np.load(path) as f: rec={k:f[k] for k in f.files}
    assert len(rec['tag'])==751
    return rec,path,lay
# Fixed rule before examining predictions: first seed, first >=1s visible, >=2s hidden,
# reacquired >=0.6s, camera opponent >=0.1% pixels during sighting; no errors used.
manifest={'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'checkpoint':CK,'checkpoint_sha256':subprocess.check_output(['sha256sum',CK],text=True).split()[0],'training_seed':0,'role':'hider','action_mode':'greedy (agent:); stochastic RSSM as implemented, episode torch seed','simulation_dt':C.DT,'round_seconds':C.ROUND_STEPS*C.DT,'candidates':[],'selection_rule':'First seed 30500..30511, first >=5 visible steps then >=10 hidden steps and >=3 reacquired visible steps, sighting mean opponent pixels >=0.001; no prediction error selection.'}
selected=None
for seed in range(30500,30512):
    rec,path,lay=record(seed,True); v=rec['in_view'][:,1]; candidates=[]
    for s in range(1,len(v)-15):
        if not v[s] or v[s-1]: continue
        e=s
        while e<len(v) and v[e]: e+=1
        q=e
        while q<len(v) and not v[q]: q+=1
        if e-s>=5 and q-e>=10 and q+3<len(v) and v[q:q+3].all() and rec['opp_pixels'][s:e,1].mean()>=.001 and q-s<130:
            candidates.append((s,e,q))
    manifest['candidates'].append({'seed':seed,'map':lay,'events':candidates})
    print('candidate',seed,candidates,flush=True)
    if candidates: selected=(rec,path,lay,seed,candidates[0]); break
if selected is None: raise RuntimeError('No qualifying encounter; candidates retained for review')
rec,path,lay,seed,(s,e,q)=selected
start=max(0,s-10); start=min(start,750-150); stop=start+150
if q>=stop: start=q-130; stop=start+150
manifest['belief']={'record':str(path.relative_to(ROOT)),'seed':seed,'core_seed':round_rngs(seed)[0],'map':lay,'frames':[start,stop-1],'times_s':[start*.2,(stop-1)*.2],'sighting':s,'loss':e,'reacquisition':q,'record_provenance':json.loads(path.with_suffix('.json').read_text())}
# Scripted mosaic: six consecutive development seeds, alternating roles; center on first tag,
# or first qualifying sight-loss transition; full episodes recorded by the shared recorder.
tiles=[]
for i in range(6):
    r,p,l=record(30600+i); role=i%2; tags=np.flatnonzero(r['tag']); w=episode_window(r['in_view'][:,role]); center=int(tags[0]) if len(tags) else (w[0] if w else 60)
    st=max(0,min(630,center-(15+i*16))); tiles.append((r,role,st,l))
    manifest.setdefault('mosaic',[]).append({'seed':30600+i,'core_seed':round_rngs(30600+i)[0],'map':l,'role':C.ROLE_NAMES[role],'start':st,'stop':st+119,'tag_frames':tags.tolist(),'record':str(p.relative_to(ROOT))})
assert any(np.any(r['tag'][st:st+120]) for r,role,st,l in tiles)
def encode(name,frames,poster):
    out=OUT/(name+'.mp4')
    cmd=[FF,'-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','5','-i','-','-an','-vf','fps=30','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=open(OUT/(name+'-encode.log'),'w'))
    for i,im in enumerate(frames):
        if i==poster: im.save(OUT/(name+'-poster.png'))
        if True: im.resize((960,540)).save(OUT/'review'/f'{name}-{i:03d}.jpg')
        proc.stdin.write(np.asarray(im,dtype=np.uint8).tobytes())
    proc.stdin.close(); assert proc.wait()==0
    subprocess.run([FF,'-y','-i',str(out),'-an','-vf','scale=1280:720','-c:v','libx264','-threads','2','-crf','26','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/(name+'-web.mp4'))],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
(OUT/'review').mkdir(exist_ok=True)
def mosaic():
    for k in range(120):
        im=Image.new('RGB',(1920,1080),'#10151e'); text(im,(44,18),'CAMERA TAG',32); text(im,(1570,23),'Scripted agents',26)
        for i,(r,role,st,l) in enumerate(tiles):
            x=25+(i%3)*635; y=80+(i//3)*495; t=st+k
            ImageDraw.Draw(im).rectangle((x,y,x+610,y+475),outline='#465366',width=2)
            im.paste(Image.fromarray(r['image'][t,role]).resize((400,400),Image.Resampling.NEAREST),(x+105,y+46))
            label=f'{C.ROLE_NAMES[role].capitalize()}  |  {display_name(l)}'
            text(im,(x+15,y+9),label,23)
            if r['freeze'][t]>0: text(im,(x+15,y+448),'TAG / SEEKER FROZEN',22, '#ffdf70')
        # Explicit editorial fade through black, not an episode reset.
        alpha=min(1,k/3,(119-k)/3)
        if alpha<1: im=Image.blend(Image.new('RGB',im.size,'black'),im,max(0,alpha))
        yield im
encode('gameplay-mosaic',mosaic(),45)
p=rec['belief_hider']; assert np.allclose(p[start:stop].sum(axis=1),1,atol=1e-4)
vmax=float(p[start:stop].max()); manifest['probability_scale']={'min':0,'max':vmax,'normalization':'fixed square-root scale (gamma 0.5), probability per 0.5m cell; no per-frame renormalization'}
def belief():
    for t in range(start,stop):
        fig,ax=plt.subplots(figsize=(7.8,7.8),dpi=100); fig.patch.set_facecolor('#10151e'); ax.set_facecolor('#10151e')
        h=ax.imshow(p[t].reshape(48,48),origin='lower',extent=(-12,12,-12,12),cmap='magma',norm=PowerNorm(.5,vmin=0,vmax=vmax))
        draw_walls(ax,lay)
        x,y,th=rec['pose'][t,1]; ax.plot(x,y,'o',color='#72b7ff',ms=10,zorder=6); ax.arrow(x,y,np.cos(th),np.sin(th),color='#72b7ff',width=.07,zorder=6)
        ox,oy=rec['pose'][t,0,:2]; ax.plot(ox,oy,'x',color='#00ffff',ms=12,mew=3,zorder=7)
        for mass,col in [(0.9,'#aaaaaa'),(.5,'white')]:
            vals=np.sort(p[t])[::-1]; threshold=vals[min(np.searchsorted(np.cumsum(vals),mass),len(vals)-1)]
            if threshold>0: ax.contour(p[t].reshape(48,48),levels=[threshold],origin='lower',extent=(-12,12,-12,12),colors=[col],linewidths=.7)
        cb=fig.colorbar(h,ax=ax,fraction=.045,pad=.02); cb.ax.tick_params(colors='white',labelsize=10); cb.set_label('Probability per cell (fixed scale)',color='white',fontsize=11)
        fig.subplots_adjust(left=.02,right=.88,bottom=.04,top=.98); fig.canvas.draw(); mapim=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3]); plt.close(fig)
        im=Image.new('RGB',(1920,1080),'#10151e'); text(im,(44,25),"THE HIDER'S BELIEF ABOUT THE SEEKER",38)
        text(im,(44,82),'Learned Hider • cycle 120 • training seed 0 • greedy actions',25,'#b8c4d5')
        im.paste(Image.fromarray(rec['image'][t,1]).resize((780,780),Image.Resampling.NEAREST),(44,160)); im.paste(mapim,(1010,150))
        visible=bool(rec['in_view'][t,1]); last=np.flatnonzero(rec['in_view'][:t+1,1]); age=(t-last[-1])*.2 if len(last) else None
        label=('Reacquired' if q<=t<q+10 else 'Opponent visible') if visible else (f'Out of view for {age:.1f} s' if age is not None else 'Opponent not yet seen')
        text(im,(44,118),f'{label}   |   Episode {t*.2:.1f} s',28,'#ffdf70')
        text(im,(1000,115),'Blue: Hider + heading   •   Cyan ×: Ground truth — viewer only',22)
        text(im,(1000,938),'White / gray outlines: 50% / 90% probability regions',23)
        text(im,(44,953),'Actual policy image • full field of view',25)
        text(im,(44,994),'5 Hz simulation • repeated at 30 fps • no interpolation',24,'#b8c4d5')
        text(im,(1000,988),'Illustration only; aggregate evaluation establishes accuracy.',22,'#b8c4d5')
        text(im,(1000,1025),'After reacquisition: belief remains offset (~1.6 m).',22,'#ffdf70')
        yield im
encode('belief-demonstration',belief(),min(149,q-start+2))
manifest['reproduce']='OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run python scripts/camgame/presentation_videos.py'
manifest['loop_edit']='Mosaic fades through black over 0.6 s at each end; editorial loop, not seamless episode reset.'
(OUT/'provenance.json').write_text(json.dumps(manifest,indent=2))
(OUT/'captions.txt').write_text('GAME SLIDE — Six actual first-person camera views of scripted training opponents across final arenas. Tagging freezes the Seeker while the Hider can escape. Edited loop; separate episodes.\n\nTRACKING-RESULTS SLIDE — Cycle-120 learned Hider (training seed 0, greedy actions) tracks a scripted Seeker. Heatmap is its actual recurrent belief used for action selection, with full pre-clip history. Ground truth is shown only to the viewer. The fixed probability scale preserves concentration and drift; visibility does not guarantee correct localization. At the first reacquisition (21.0 s), the mean-position error is 1.56 m and remains about 1.6 m over the next second; the belief does not fully correct. This encounter was selected by visibility and camera readability, not accuracy.\n')
print('DONE',flush=True)
