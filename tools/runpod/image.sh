#!/usr/bin/env bash
set -euo pipefail

# Official Runpod PyTorch 2.8.0 template, Linux/amd64 manifest.
RUNPOD_IMAGE='runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851'

case ${1:-} in
    reference)
        printf '%s\n' "$RUNPOD_IMAGE"
        ;;
    prepare)
        wheelhouse=${2:?wheelhouse directory required}
        source_python=${3:?Python from the verified LeRobot 0.7 environment required}
        known_wheels=${4:?directory with the verified LeRobot wheel required}
        mkdir -p "$wheelhouse"
        "$source_python" -m pip freeze --exclude-editable \
            | sed -E '/^(torch|torchvision|torchaudio|ruff|pytest|iniconfig|pluggy|cmake)==/Id; s/^torchcodec==.*/torchcodec==0.7.0/' \
            > "$wheelhouse/requirements.txt"
        "$source_python" -m pip --disable-pip-version-check download --only-binary=:all: \
            --no-deps --find-links "$known_wheels" --dest "$wheelhouse" \
            --requirement "$wheelhouse/requirements.txt"
        (cd "$wheelhouse" && sha256sum requirements.txt ./*.whl > SHA256SUMS)
        ;;
    install)
        wheelhouse=$(realpath "${2:?wheelhouse directory required}")
        venv=${3:?target venv required}
        (cd "$wheelhouse" && sha256sum --check --quiet SHA256SUMS)
        python3 -m venv --system-site-packages "$venv"
        "$venv/bin/python" -m pip --disable-pip-version-check install --ignore-installed \
            --no-deps --no-index --find-links "$wheelhouse" \
            --requirement "$wheelhouse/requirements.txt"
        ;;
    *)
        echo 'usage: image.sh reference | prepare WHEELHOUSE SOURCE_PYTHON KNOWN_WHEELS | install WHEELHOUSE VENV' >&2
        exit 2
        ;;
esac
