"""Build a flat source/document/test update, with no photos or trained weights."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from scripts.export_repository import PROJECT,export,verify
from followup06.protocol import implementation_hash,verify_installation,check_frozen


def build(destination):
    check_frozen(); destination=Path(destination).resolve(); archive=destination.with_suffix('.zip')
    if archive.exists(): raise FileExistsError('Choose a fresh destination')
    count=export(PROJECT,destination); exported=destination/'EXPORT_MANIFEST.json'; inventory=json.loads(exported.read_text())
    manifest=destination/'FOLLOWUP06_UPDATE_MANIFEST.json'
    manifest.write_text(json.dumps(dict(format_version=1,description='Broad Followup06 research campaign',
        implementation_sha256=implementation_hash(),files=inventory['files']),indent=2)+'\n')
    inventory['files'].append(dict(path=manifest.name,sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
    exported.write_text(json.dumps(inventory,indent=2)+'\n'); assert verify(destination)==count+1
    checked=verify_installation(destination)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(destination.rglob('*')):
            if path.is_file(): z.write(path,path.relative_to(destination).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None; assert len(z.namelist())==count+2
    (PROJECT/manifest.name).write_bytes(manifest.read_bytes())
    return dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),**checked)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    print(json.dumps(build(a.out),indent=2))


if __name__=='__main__': main()
