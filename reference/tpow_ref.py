#!/usr/bin/env python3
"""Independent Python/numpy reference of TPoW (written from SPEC.md only).

    python3 reference/tpow_ref.py check tests/vectors/tpow-tiny.json [max_units]
    python3 reference/tpow_ref.py digests tpow-v1 <seed-hex> <first> <n>

Slow but simple; used to cross-check the Rust reference and the CUDA device code.
"""
import hashlib
import json
import struct
import sys

import numpy as np

PARAMS = {
    "tpow-v1": dict(d=4096, hidden_layers=4, e=64, h=32, m=16),
    "tpow-tiny": dict(d=256, hidden_layers=2, e=64, h=32, m=4),
}
Q_MUL = 0x9E3779B1


def _require(cond: bool, msg: str) -> None:
    """Explicit runtime check (never stripped by python3 -O)."""
    if not cond:
        raise ValueError(msg)


def validate_params(p: dict) -> None:
    d, L, e, h, m = p["d"], p["hidden_layers"], p["e"], p["h"], p["m"]
    _require(d > 0 and e > 0 and h > 0 and m > 0 and L >= 0, f"invalid dimensions: {p}")
    _require(e % 32 == 0, "e must be a multiple of 32 (rows start on PRG block boundaries)")
    _require(d % 64 == 0 and e % 64 == 0, "d and e must be multiples of 64")
    _require(h % 16 == 0, "h must be a multiple of 16")
    # |c| <= max(e, d) * 128 * 128 < 2^31 guarantees exact signed int32 accumulation.
    _require(d < 131_072 and e < 131_072, "d and e must be < 131072 so |c| < 2^31")
    _require(L + 2 <= 0x00FF_FFFF, "too many layers for 24-bit layer stream id")


def _validate_seed(seed: bytes) -> None:
    _require(isinstance(seed, (bytes, bytearray)) and len(seed) == 32, f"seed must be 32 bytes, got {len(seed)}")


def stream_bytes(seed: bytes, stream: int, first_block: int, nbytes: int) -> bytes:
    _validate_seed(seed)
    _require(0 <= stream <= 0xFFFFFFFF, f"stream {stream} out of u32 range")
    _require(first_block >= 0 and nbytes >= 0, "negative block or byte count")
    out = bytearray()
    blk = first_block
    prefix = b"tpow/v1P" + bytes(seed) + struct.pack("<I", stream)
    while len(out) < nbytes:
        out += hashlib.sha256(prefix + struct.pack("<Q", blk)).digest()
        blk += 1
    return bytes(out[:nbytes])


def layer_shapes(p: dict):
    d, L, e, h = p["d"], p["hidden_layers"], p["e"], p["h"]
    return [(d, e)] + [(d, d)] * L + [(h, d)]


def ops_per_unit(p: dict) -> int:
    return p["m"] * sum(2 * out * inp for out, inp in layer_shapes(p))


def generate(p: dict, seed: bytes):
    validate_params(p)
    _validate_seed(seed)
    layers = []
    for l, (out, inp) in enumerate(layer_shapes(p)):
        w = np.frombuffer(stream_bytes(seed, 0x57000000 | l, 0, out * inp), dtype=np.int8).reshape(out, inp)
        b = np.frombuffer(stream_bytes(seed, 0x42000000 | l, 0, out * 4), dtype="<u4")
        layers.append((w.astype(np.int64), b.astype(np.uint64)))
    return layers


def q(c: np.ndarray, b: np.ndarray) -> np.ndarray:
    b_u64 = np.asarray(b, dtype=np.uint64) & 0xFFFFFFFF
    v = ((c.astype(np.int64) & 0xFFFFFFFF).astype(np.uint64) + b_u64) & 0xFFFFFFFF
    v = (v * Q_MUL) & 0xFFFFFFFF
    return (v >> 24).astype(np.uint8).view(np.int8)


def unit_limit(p: dict) -> int:
    """Units are valid for u < floor(2^64 / (m*e/32)) (SPEC.md §5): 2^59 for tpow-v1."""
    validate_params(p)
    return (1 << 64) // (p["m"] * (p["e"] // 32))


def unit_digest(p: dict, seed: bytes, layers, unit: int) -> bytes:
    _validate_seed(seed)
    m, e = p["m"], p["e"]
    limit = unit_limit(p)
    if not 0 <= unit < limit:
        raise ValueError(f"unit {unit} outside the domain u < {limit} (SPEC.md §5)")
    x = np.frombuffer(stream_bytes(seed, 0x58000000, unit * m * (e // 32), m * e), dtype=np.int8).reshape(m, e)
    for w, b in layers:
        c = x.astype(np.int64) @ w.T  # exact: |c| < 2^31
        if int(np.abs(c).max()) >= 2**31:
            raise OverflowError("accumulator reached 2^31 (violates exact int32 guarantee)")
        x = q(c, b[None, :])
    msg = b"tpow/v1D" + bytes(seed) + struct.pack("<Q", unit) + x.tobytes()
    return hashlib.sha256(msg).digest()[:16]


def main():
    args = sys.argv[1:]
    if args and args[0] == "check" and len(args) in (2, 3):
        with open(args[1], encoding="utf-8") as f:
            vec = json.load(f)
        max_units = int(args[2]) if len(args) == 3 else 1 << 30
        _require(max_units >= 1, "max_units must be >= 1")
        p = vec["params"]
        validate_params(p)
        seed = bytes.fromhex(vec["seed"])
        _validate_seed(seed)
        if "ops_per_unit" in vec:
            _require(ops_per_unit(p) == vec["ops_per_unit"], "ops_per_unit mismatch")
        got_x0 = stream_bytes(seed, 0x58000000, 0, 32).hex()
        _require(got_x0 == vec["x_prg_block0"], f"x_prg_block0 mismatch: {got_x0}")
        layers = generate(p, seed)
        _require(len(layers) == len(vec["layers"]), "layer count mismatch")
        for l, ((w, b), lv) in enumerate(zip(layers, vec["layers"])):
            _require(w[0, :16].astype(np.int8).tobytes().hex() == lv["w_first16"], f"layer {l} weights")
            _require([int(v) for v in b[:4]] == lv["b_first4"], f"layer {l} biases")
            if "w_prg_block0" in lv:
                _require(stream_bytes(seed, 0x57000000 | l, 0, 32).hex() == lv["w_prg_block0"], f"layer {l} w_prg_block0")
            if "b_prg_block0" in lv:
                _require(stream_bytes(seed, 0x42000000 | l, 0, 32).hex() == lv["b_prg_block0"], f"layer {l} b_prg_block0")
            if "w_row0_sum" in lv:
                _require(int(w[0].sum()) == lv["w_row0_sum"], f"layer {l} w_row0_sum")
        n = 0
        for item in vec["digests"][:max_units]:
            got = unit_digest(p, seed, layers, item["unit"]).hex()
            status = "ok  " if got == item["digest"] else "FAIL"
            print(f"{status} unit {item['unit']} {got}")
            if got != item["digest"]:
                sys.exit(1)
            n += 1
        _require(n > 0, "no digests in vector file")
        print(f"PYTHON REFERENCE OK ({vec['function']}, {n} units)")
    elif args and args[0] == "digests" and len(args) == 5:
        if args[1] not in PARAMS:
            print(f"unknown function {args[1]!r} (expected one of {sorted(PARAMS)})", file=sys.stderr)
            sys.exit(2)
        p = PARAMS[args[1]]
        seed = bytes.fromhex(args[2])
        _validate_seed(seed)
        first = int(args[3])
        count = int(args[4])
        limit = unit_limit(p)
        if first < 0 or count < 0 or first + count > limit:
            raise ValueError(f"unit range [{first}, {first} + {count}) outside u < {limit} (SPEC.md §5)")
        layers = generate(p, seed)
        for u in range(first, first + count):
            print(unit_digest(p, seed, layers, u).hex())
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
