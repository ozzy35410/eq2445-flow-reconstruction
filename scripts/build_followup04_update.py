"""Build a flat, integrity-checked source update; excludes data and checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from scripts.export_repository import PROJECT,export,verify
from followup04.protocol import verify_installation,implementation_hash


def build(destination):
    destination=Path(destination).resolve()
    count=export(PROJECT,destination)
    export_path=destination/'EXPORT_MANIFEST.json'
    inventory=json.loads(export_path.read_text())
    installation=dict(format_version=1,description='Followup04 complete source/test/document update',
                      implementation_sha256=implementation_hash(),files=inventory['files'])
    manifest=destination/'FOLLOWUP04_UPDATE_MANIFEST.json'
    manifest.write_text(json.dumps(installation,indent=2)+'\n')
    inventory['files']=inventory['files']+[dict(path=manifest.name,sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())]
    export_path.write_text(json.dumps(inventory,indent=2)+'\n')
    assert verify(destination)==count+1
    checked=verify_installation(destination)
    archive=destination.with_suffix('.zip')
    if archive.exists():raise FileExistsError('Choose a new archive path: '+str(archive))
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(destination.rglob('*')):
            if path.is_file():stream.write(path,path.relative_to(destination).as_posix())
    with zipfile.ZipFile(archive) as stream:
        assert stream.testzip() is None
        assert len(stream.namelist())==count+2
    # Allows the development tree to exercise the same installation guard.
    (PROJECT/manifest.name).write_bytes(manifest.read_bytes())
    return dict(archive=str(archive),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                bytes=archive.stat().st_size,**checked)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(build(args.out),indent=2))


if __name__=='__main__':main()
