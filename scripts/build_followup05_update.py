"""Create the flat Followup05 source/test/document update with integrity checks."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from scripts.export_repository import PROJECT,export,verify
from followup05.protocol import implementation_hash,verify_installation


def build(destination):
    destination=Path(destination).resolve();archive=destination.with_suffix('.zip')
    if archive.exists():raise FileExistsError('Choose a fresh export destination')
    count=export(PROJECT,destination);export_path=destination/'EXPORT_MANIFEST.json';inventory=json.loads(export_path.read_text())
    manifest=destination/'FOLLOWUP05_UPDATE_MANIFEST.json'
    manifest.write_text(json.dumps(dict(format_version=1,description='Followup05 source, tests and documentation',
        implementation_sha256=implementation_hash(),files=inventory['files']),indent=2)+'\n')
    inventory['files']=inventory['files']+[dict(path=manifest.name,sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())]
    export_path.write_text(json.dumps(inventory,indent=2)+'\n');assert verify(destination)==count+1
    checked=verify_installation(destination)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(destination.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(destination).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;assert len(z.namelist())==count+2
    (PROJECT/manifest.name).write_bytes(manifest.read_bytes())
    return dict(archive=str(archive),bytes=archive.stat().st_size,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),**checked)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.out),indent=2))


if __name__=='__main__':main()
