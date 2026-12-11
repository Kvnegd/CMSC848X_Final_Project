"""Verify and safely restore selected release archives into a fresh checkout."""
import argparse,hashlib,pathlib,tarfile
ROOT=pathlib.Path(__file__).resolve().parents[2]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def unpack(folder):
 checks={line.split()[1]:line.split()[0] for line in (folder/'SHA256SUMS').read_text().splitlines()}
 archives=sorted(folder.glob('*.tar'))
 if not archives: raise SystemExit('No .tar assets found in '+str(folder))
 for archive in archives:
  if checks.get(archive.name)!=sha(archive):raise ValueError('Checksum mismatch: '+archive.name)
  with tarfile.open(archive) as t:
   members=t.getmembers()
   for m in members:
    p=pathlib.PurePosixPath(m.name);dest=ROOT/m.name
    if not m.isfile() or p.is_absolute() or '..' in p.parts or not dest.resolve().is_relative_to(ROOT):
     raise ValueError('Unsafe archive path: '+m.name)
    if dest.exists():
     h=hashlib.sha256()
     with t.extractfile(m) as src:
      for b in iter(lambda:src.read(1024*1024),b''):h.update(b)
     if sha(dest)!=h.hexdigest():raise ValueError('Refusing to overwrite different file: '+m.name)
   for m in members:
    dest=ROOT/m.name
    if not dest.exists():
     dest.parent.mkdir(parents=True,exist_ok=True)
     with t.extractfile(m) as src,dest.open('wb') as dst:
      import shutil
      shutil.copyfileobj(src,dst,1024*1024)
  print('Verified and restored',archive.name)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('downloads',type=pathlib.Path);a=ap.parse_args();unpack(a.downloads.resolve())
