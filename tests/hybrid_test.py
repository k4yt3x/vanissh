#!/usr/bin/env python3
"""Check hybrid fingerprint searches and both signing seeds against OpenSSH."""

import base64
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def output(*args, cwd=None):
    return subprocess.check_output(args, text=True, cwd=cwd).strip()


def check_key(binary, backend, temp, index, patterns):
    key = temp / f"id{index}"
    result = output(
        binary, *backend, "-t", "mldsa44-ed25519", *patterns, "-o", key, cwd=temp
    )
    public = output("ssh-keygen", "-y", "-f", key, cwd=temp)
    assert public.startswith("ssh-mldsa44-ed25519 ") and public in result.splitlines()
    assert key.stat().st_mode & 0o777 == 0o600

    allowed = temp / "allowed_signers"
    allowed.write_text(f"vanissh {public}\n")
    msg = temp / f"message{index}"
    msg.write_bytes(b"hybrid key verification\n")
    subprocess.run(
        ["ssh-keygen", "-q", "-Y", "sign", "-f", key, "-n", "test", msg],
        check=True,
        cwd=temp,
    )
    subprocess.run(
        [
            "ssh-keygen",
            "-q",
            "-Y",
            "verify",
            "-f",
            allowed,
            "-I",
            "vanissh",
            "-n",
            "test",
            "-s",
            str(msg) + ".sig",
        ],
        input=msg.read_bytes(),
        check=True,
        cwd=temp,
    )
    fingerprint = output("ssh-keygen", "-lf", key, "-E", "sha256", cwd=temp).split()[1]
    assert fingerprint in result.splitlines()
    blob = base64.b64decode(public.split()[1], validate=True)
    return fingerprint.removeprefix("SHA256:"), blob[:-32]


def main():
    if (
        not shutil.which("ssh")
        or not shutil.which("ssh-keygen")
        or ("ssh-mldsa44-ed25519" not in output("ssh", "-Q", "key").splitlines())
    ):
        print("OpenSSH 10.6 or newer is required to verify hybrid keys")
        return 77
    binary, *backend = sys.argv[1:]
    binary = Path(binary).resolve()
    with tempfile.TemporaryDirectory() as dirname:
        temp = Path(dirname)
        # A single search exercises the conjunction, not three matching keys.
        fp1, prefix1 = check_key(
            binary, backend, temp, 1, ["-P", "SHA256:A", "-S", "E", "-C", "+"]
        )
        assert fp1.startswith("A") and fp1.endswith("E") and "+" in fp1
        # Lowercase 'e' is impossible in the last position unless -i is honored.
        fp2, prefix2 = check_key(
            binary, backend, temp, 2, ["-P", "b", "-S", "e", "-C", "x", "-i"]
        )
        assert fp2.lower().startswith("b") and fp2.endswith("E") and "x" in fp2.lower()
        assert prefix1 != prefix2, "distinct output keys reused the ML-DSA public key"
    return 0


if __name__ == "__main__":
    sys.exit(main())
