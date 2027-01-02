"""Generate the RS256 key pair for core-service into ./secrets (git-ignored).

uv run python scripts/gen_keys.py            # refuses to overwrite existing keys
uv run python scripts/gen_keys.py --force    # rotate (all issued tokens become invalid)
"""

import argparse
import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from prizma_common.auth import jwk_thumbprint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("secrets"))
    parser.add_argument("--bits", type=int, default=2048, choices=(2048, 3072, 4096))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    private_path = args.out / "jwt_private.pem"
    public_path = args.out / "jwt_public.pem"
    if private_path.exists() and not args.force:
        print(f"{private_path} exists; use --force to rotate", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=args.bits)
    private_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    public_path.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    # Owner-only on POSIX. The container user reads it through a read-only bind mount.
    os.chmod(private_path, 0o600)
    print(f"wrote {private_path} and {public_path} (kid={jwk_thumbprint(key.public_key())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
