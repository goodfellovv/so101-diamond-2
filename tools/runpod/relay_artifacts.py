"""Pack complete training artifacts for Runpod's encrypted file relay."""

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

REPORT_EXTENSIONS = {'.json', '.log', '.csv'}
CHECKPOINT_PATH = re.compile(r'policy/checkpoints/[0-9]+')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pack(runs, archive, checkpoints):
    manifests = sorted(runs.glob('*/checkpoints.json'))
    files = set()
    for manifest in manifests:
        run = manifest.parent
        for entry in json.loads(manifest.read_text()):
            if not isinstance(entry, str) or not CHECKPOINT_PATH.fullmatch(entry):
                raise ValueError(f'Invalid checkpoint declaration in {manifest}')
            checkpoint = run / entry
            key = checkpoint.relative_to(runs).as_posix()
            if key not in checkpoints:
                continue
            if not (checkpoint / 'pretrained_model/model.safetensors').is_file():
                raise ValueError(f'Missing completed weights in {checkpoint}')
            files.add(checkpoint)
    if len(files) != len(checkpoints):
        raise ValueError('One or more checkpoints are not listed as complete')

    files.update(
        path for path in runs.rglob('*')
        if path.suffix in REPORT_EXTENSIONS and path.is_file() and not path.is_symlink()
        and 'checkpoints' not in path.relative_to(runs).parts and path.name != 'receive.log'
    )
    if not files:
        raise ValueError('No matching artifacts')
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix('.partial')
    with tarfile.open(temporary, 'w') as bundle:
        for path in sorted(files):
            member = path.relative_to(runs).as_posix()
            if path.is_dir():
                bundle.add(path, arcname=member)
            else:
                with path.open('rb') as stream:
                    info = bundle.gettarinfo(fileobj=stream, arcname=member)
                    bundle.addfile(info, stream)
    temporary.replace(archive)
    manifest = archive.with_suffix(archive.suffix + '.sha256')
    manifest.write_text(f'{sha256(archive)}  {archive.name}\n')


def extract(archive, output):
    manifest = archive.with_suffix(archive.suffix + '.sha256')
    digest, filename = manifest.read_text().split()
    if filename != archive.name or digest != sha256(archive):
        raise ValueError(f'Transfer integrity check failed for {archive}')
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:') as bundle:
        bundle.extractall(output, filter='data')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    upload = commands.add_parser('pack')
    upload.add_argument('runs', type=Path)
    upload.add_argument('archive', type=Path)
    upload.add_argument('checkpoints', nargs='*')
    download = commands.add_parser('extract')
    download.add_argument('archive', type=Path)
    download.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'pack':
        pack(args.runs, args.archive, set(args.checkpoints))
    else:
        extract(args.archive, args.output)


if __name__ == '__main__':
    main()
