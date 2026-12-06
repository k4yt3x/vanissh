#!/bin/sh
# Invalid type/target combinations must fail before key generation or GPU discovery.
set -eu
vanissh=$(realpath "$1")
shift
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
cd "$workdir"

reject() {
    expected=$1
    shift
    if CUDA_VISIBLE_DEVICES='' "$vanissh" "$@" -o "$workdir/key" > /dev/null 2> "$workdir/error"; then
        echo "unexpected success: $*" >&2
        exit 1
    fi
    grep -Fq -- "$expected" "$workdir/error" && [ ! -e "$workdir/key" ] || {
        printf 'unexpected result for %s: ' "$*" >&2
        cat "$workdir/error" >&2
        exit 1
    }
}

reject 'Key type' --key-type unknown -P A
for part in -p -s -c; do
    reject 'only fingerprint patterns' --key-type mldsa44-ed25519 "$part" A
    reject 'only fingerprint patterns' -S A "$part" A -t mldsa44-ed25519 -g 0
done
if [ "${1:-}" = no-mldsa ]; then
    reject 'ML-DSA-44' -t mldsa44-ed25519 -P A
fi
