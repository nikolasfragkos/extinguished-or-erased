"""Seeds derived from labels, the same in every process and on every machine."""

import hashlib
import json

SEED_BITS = 31  # leaves room for seed + i and fits every seeding API


def derive_seed(seed: int, *labels: str | int) -> int:
    """A stable seed for (seed, *labels), from a SHA-256 of their JSON encoding.

    Python's ``hash`` of a string changes between processes, so it is not used; every
    (seed, group, phase) gets its own reproducible seed.
    """
    payload = json.dumps([int(seed), *labels]).encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & ((1 << SEED_BITS) - 1)
