"""Preserve held-out identities while extending training data or source resolution."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path,PurePosixPath
import random
import shutil
import tarfile
import tempfile
import urllib.request
import numpy as np
from PIL import Image,ImageOps
from eq2445.data import file_hash,read_manifest,load_rgb
from eq2445.protocol import stable_seed
from .protocol import DATA_URL,SOURCE_PAGE,validation_signature,implementation_hash

IMAGE_SUFFIXES={'.jpg','.jpeg','.png','.webp','.bmp'}


def fingerprint(root,relative):
    root=Path(root).resolve();path=root/relative
    if path.is_symlink() or root not in path.resolve().parents or not path.is_file():raise ValueError('Missing/unsafe source image: '+relative)
    with Image.open(path) as im:
        rgb=ImageOps.exif_transpose(im).convert('RGB')
        pixel_hash=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest();size=rgb.size
    return dict(sha256=file_hash(path),pixel_sha256=pixel_hash),size


def validate_original(root,manifest_path):
    original=read_manifest(manifest_path)
    if original.get('grouped'):raise ValueError('Automatic expansion requires independent-image groups; supply an explicit group mapping for grouped data')
    for row in original['images']:
        path=(Path(root)/row['path']).resolve()
        if Path(root).resolve() not in path.parents or file_hash(path)!=row['sha256']:raise ValueError('Original source changed: '+row['path'])
    return original


def expanded_manifest(root,original,target,seed=2455):
    if original.get('grouped'):raise ValueError('Cannot infer groups of additional images')
    root=Path(root).resolve();records=[dict(r) for r in original['images']]
    counts=Counter(Path(r['path']).parent.as_posix() for r in records if r['split']=='train')
    if target<=sum(counts.values()):raise ValueError('Expanded training count must increase')
    seen_paths={r['path'] for r in records};seen_pixels={r['pixel_sha256'] for r in records}
    candidates=defaultdict(list)
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            relative=path.relative_to(root).as_posix()
            if relative not in seen_paths and Path(relative).parent.as_posix() in counts:
                candidates[Path(relative).parent.as_posix()].append(relative)
    for category,items in candidates.items():random.Random(stable_seed(category,'expand_training',seed)).shuffle(items)
    skipped_duplicates=0
    while sum(counts.values())<target:
        available=[c for c in counts if candidates[c]]
        if not available:raise ValueError('Not enough unique unused training images for target %d'%target)
        category=min(available,key=lambda c:(counts[c],c));relative=candidates[category].pop()
        fingerprints,_=fingerprint(root,relative)
        if fingerprints['pixel_sha256'] in seen_pixels:
            skipped_duplicates+=1;continue
        records.append(dict(path=relative,group=relative,split='train',**fingerprints))
        seen_pixels.add(fingerprints['pixel_sha256']);counts[category]+=1
    result=dict(original,source_root=str(root),images=sorted(records,key=lambda r:r['path']),
                extension=dict(training_target=target,selection_seed=seed))
    return result,dict(skipped_duplicate_candidates=skipped_duplicates,train_class_counts=dict(sorted(counts.items())))


def extract_selected(archive,destination,required):
    """Read regular selected JPEG members, never invoke tar extraction methods."""
    destination=Path(destination).resolve();seen=set()
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            parts=PurePosixPath(member.name).parts
            if '..' in parts or PurePosixPath(member.name).is_absolute():raise ValueError('Unsafe dataset member')
            if not parts or parts[0]!='imagenette2-320':continue
            if len(parts)<4 or parts[1]!='train':continue
            relative=PurePosixPath(*parts[2:]).as_posix()
            if relative not in required:continue
            if not member.isfile() or member.issym() or member.islnk() or relative in seen:raise ValueError('Invalid/duplicated selected dataset member')
            if member.size>64*1024**2:raise ValueError('Unexpected image member size')
            path=destination/relative;path.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as source,path.open('xb') as output:shutil.copyfileobj(source,output)
            seen.add(relative)
    if seen!=set(required):raise ValueError('Official archive is missing required photo identities')


def ensure_source320(source_root,required,download_root):
    source_root=Path(source_root);required=set(required)
    if all((source_root/n).is_file() for n in required):return dict(origin='existing_source',url=DATA_URL)
    download_root=Path(download_root);download_root.mkdir(parents=True,exist_ok=True)
    archive=download_root/'imagenette2-320.tgz';part=download_root/'imagenette2-320.tgz.part'
    if not archive.exists():
        print('Downloading the official Imagenette 320-pixel source...',flush=True)
        with urllib.request.urlopen(DATA_URL,timeout=30) as response,part.open('wb') as output:
            shutil.copyfileobj(response,output,length=1024**2)
        # tarfile must read the complete gzip stream before anything is installed.
        with tempfile.TemporaryDirectory(dir=download_root) as temp:extract_selected(part,Path(temp),required)
        part.replace(archive)
    with tempfile.TemporaryDirectory(dir=download_root) as temp:
        staged=Path(temp);extract_selected(archive,staged,required)
        # Existing user files are verified and never overwritten.
        for relative in sorted(required):
            target=source_root/relative;candidate=staged/relative
            if source_root.resolve() not in target.resolve().parents:raise ValueError('320-pixel destination escapes its root')
            if target.exists():
                if target.is_symlink() or file_hash(target)!=file_hash(candidate):raise ValueError('Existing 320-pixel image differs from archive: '+relative)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with candidate.open('rb') as source,target.open('xb') as output:shutil.copyfileobj(source,output)
    return dict(origin='official_download',url=DATA_URL,archive_sha256=file_hash(archive),archive_bytes=archive.stat().st_size,
                integrity='Computed SHA256 recorded; no publisher checksum was supplied by the linked dataset page.')


def remapped_manifest(root,original,old_root,minimum_side=256):
    root=Path(root).resolve();records=[];pixels=set();sizes=[];cross_source=[]
    for row in original['images']:
        hashes,size=fingerprint(root,row['path'])
        if min(size)<minimum_side:raise ValueError('Source too small for the resolution pilot: '+row['path'])
        if hashes['pixel_sha256'] in pixels:raise ValueError('Duplicate decoded content across remapped identities')
        pixels.add(hashes['pixel_sha256']);sizes.append(min(size))
        records.append(dict(row,**hashes))
        a=load_rgb(Path(old_root)/row['path'],64);b=load_rgb(root/row['path'],64)
        mse=float(np.mean(((a.astype(np.float64)-b.astype(np.float64))/2)**2))
        if mse>.05:raise ValueError('Cross-source photo mismatch requires inspection: '+row['path'])
        cross_source.append(mse)
    return dict(original,source_root=str(root),images=records,source_variant='imagenette2-320'),dict(
        minimum_selected_side=min(sizes),maximum_selected_short_side=max(sizes),
        mean_cross_source_64_mse=float(np.mean(cross_source)),maximum_cross_source_64_mse=max(cross_source),
        interpretation='Exact photo/class filenames and splits preserved. The 160 and 320 source pixels differ; all resolution pilots use this same 320 source.')


def publish(manifest,output,receipt,details,original_path):
    output,receipt=Path(output),Path(receipt);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists() or receipt.exists():raise FileExistsError('Use a fresh dataset output directory')
    temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(manifest,indent=2)+'\n')
    read_manifest(temporary);temporary.replace(output)
    result=dict(source_sha256=implementation_hash(),original_manifest_sha256=file_hash(original_path),manifest_sha256=file_hash(output),
                split_counts=dict(Counter(r['split'] for r in manifest['images'])),
                validation_signature_64=validation_signature(manifest,64),final_test_scored=False,**details)
    receipt.write_text(json.dumps(result,indent=2)+'\n');return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kind',choices=['expanded','source320'],required=True)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--original-manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--source320-root',type=Path);p.add_argument('--downloads',type=Path)
    p.add_argument('--training-target',type=int,default=6000);a=p.parse_args()
    original=validate_original(a.root,a.original_manifest)
    if a.kind=='expanded':manifest,details=expanded_manifest(a.root,original,a.training_target)
    else:
        if a.source320_root is None or a.downloads is None:p.error('320-pixel source paths are required')
        download=ensure_source320(a.source320_root,[r['path'] for r in original['images']],a.downloads)
        manifest,details=remapped_manifest(a.source320_root,original,a.root)
        details.update(download=download,source_page=SOURCE_PAGE)
    details['kind']=a.kind
    print(json.dumps(publish(manifest,a.output,a.receipt,details,a.original_manifest),indent=2),flush=True)


if __name__=='__main__':main()
