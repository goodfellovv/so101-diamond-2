"""Copy and verify completed Runpod artifacts using an authenticated SSH connection."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import time
from pathlib import Path

CHECKPOINT_PATH = re.compile(r'policy/checkpoints/\d+')
REMOTE_MANIFEST = r'''
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = []
for directory in json.loads(sys.argv[2]):
    checkpoint = root / directory
    for item in sorted(checkpoint.rglob('*')):
        if item.is_file() and not item.is_symlink():
            with item.open('rb') as stream:
                checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
                files.append((item.relative_to(root).as_posix(), checksum))
print(json.dumps(dict(files)))
'''


def completed_checkpoints(root):
    keys = []
    for manifest in sorted(root.rglob('checkpoints.json')):
        for path in json.loads(manifest.read_text()):
            if not isinstance(path, str) or not CHECKPOINT_PATH.fullmatch(path):
                raise ValueError(f'Invalid checkpoint path in {manifest}')
            checkpoint = (manifest.parent / path).relative_to(root)
            keys.append(checkpoint.as_posix())
    return keys


def pull(ssh_config, host, remote, local, *, verify=False):
    shell = ['ssh', '-F', str(ssh_config), '-o', 'BatchMode=yes']
    source = f'{host}:{remote.rstrip("/")}/'
    target = str(local) + '/'
    rsync = ['rsync', '-rt', '--delay-updates', '--partial-dir=.rsync-partial', '--bwlimit=24000',
             '-e', shlex.join(shell)]
    subprocess.run(
        [*rsync, '--exclude=**/policy/checkpoints/***', '--include=*/', '--include=*.json',
         '--include=*.log', '--include=*.csv', '--include=*.txt', '--exclude=*', source, target],
        timeout=90, check=True,
    )
    checkpoints = completed_checkpoints(local)
    if checkpoints:
        subprocess.run(
            [*rsync, '--relative', '--files-from=-', source, target],
            input='\n'.join(f'{key}/' for key in checkpoints) + '\n',
            text=True, timeout=360, check=True,
        )
    if verify:
        command = shlex.join(['python3', '-c', REMOTE_MANIFEST, remote, json.dumps(checkpoints)])
        output = subprocess.check_output([*shell, host, command], timeout=300, text=True)
        checkpoint_manifest = json.loads(output)
        if not checkpoint_manifest:
            raise ValueError('No completed checkpoint reported by the Pod')
        for checkpoint in checkpoints:
            if f'{checkpoint}/pretrained_model/model.safetensors' not in checkpoint_manifest:
                raise ValueError(f'Missing remote weights for {checkpoint}')
        for name, expected in checkpoint_manifest.items():
            with (local / name).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    raise ValueError(f'Checkpoint transfer checksum mismatch for {name}')
        with (local / 'verified-checkpoints.json').open('w') as out:
            json.dump(checkpoint_manifest, out, indent=2)
            out.write('\n')
        print(f'Verified {len(checkpoint_manifest)} checkpoint files', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ssh_config', type=Path)
    parser.add_argument('host')
    parser.add_argument('remote')
    parser.add_argument('local', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--interval', type=int, default=0)
    args = parser.parse_args()
    if not re.fullmatch(r'/[A-Za-z0-9/_.-]+', args.remote):
        parser.error('remote must be a simple absolute directory')
    args.local.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            pull(args.ssh_config, args.host, args.remote, args.local, verify=args.verify)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            if not args.interval:
                raise
            print(f'Artifact sync will retry: {error}', flush=True)
        if not args.interval:
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
