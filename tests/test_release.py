"""Release restoration must reject corrupted assets and paths outside the checkout."""
import hashlib,importlib.util,io,pathlib,tarfile
import pytest
spec=importlib.util.spec_from_file_location('release_unpack',pathlib.Path(__file__).parents[1]/'scripts/release/unpack.py')
u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
def asset(tmp_path,name='runs/demo.txt',content=b'evidence'):
 d=tmp_path/'downloads';d.mkdir();a=d/'sample.tar'
 with tarfile.open(a,'w') as t:
  m=tarfile.TarInfo(name);m.size=len(content);t.addfile(m,io.BytesIO(content))
 (d/'SHA256SUMS').write_text(hashlib.sha256(a.read_bytes()).hexdigest()+'  sample.tar\n')
 return d
def test_restore_is_idempotent_and_preserves_edits(tmp_path,monkeypatch):
 root=tmp_path/'checkout';root.mkdir();monkeypatch.setattr(u,'ROOT',root);d=asset(tmp_path)
 u.unpack(d);u.unpack(d);assert (root/'runs/demo.txt').read_bytes()==b'evidence'
 (root/'runs/demo.txt').write_text('local edit')
 with pytest.raises(ValueError,match='overwrite'):u.unpack(d)
def test_rejects_traversal(tmp_path,monkeypatch):
 monkeypatch.setattr(u,'ROOT',tmp_path/'checkout');d=asset(tmp_path,'../escape')
 with pytest.raises(ValueError,match='Unsafe'):u.unpack(d)
def test_rejects_corruption(tmp_path):
 d=asset(tmp_path);(d/'sample.tar').write_bytes(b'corrupt')
 with pytest.raises(ValueError,match='Checksum'):u.unpack(d)
