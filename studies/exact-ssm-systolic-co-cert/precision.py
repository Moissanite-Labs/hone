"""Finite binary32 and bfloat16 controls, expressed entirely in rationals."""

from fractions import Fraction as Q


def _binary(x, p):
    """Round once to p significant bits. Only zero and normals are in scope."""
    if p not in (8, 24) or type(x) not in (int, Q):
        raise ValueError("expected an exact operand and precision 8 or 24")
    if not x:
        return Q(0)
    mag = abs(x)
    if not Q(1, 1 << 126) <= mag < 1 << 128:
        raise ValueError("operand outside the normal range")
    e = mag.numerator.bit_length() - mag.denominator.bit_length()
    if mag < Q(2) ** e:
        e -= 1
    unit = Q(2) ** (e + 1 - p)
    result = round(x / unit) * unit  # Fraction.__round__ resolves ties to even
    if abs(result) >= 1 << 128:
        raise ValueError("rounding overflow")
    return result


def _accumulators(matrix, state, bias, p):
    """Bias and state are in Q15 code units. Round each fused sum only once."""
    n = len(state)
    if not n or len(bias) != n or len(matrix) != n or any(len(r) != n for r in matrix):
        raise ValueError("inconsistent block dimensions")
    if any(type(x) is not int or not -32768 <= x <= 32767 for x in state):
        raise ValueError("invalid Q15 state")
    inputs = tuple(_binary(x, p) for x in state)
    for row, b in zip(matrix, bias):
        acc = _binary(b, p)
        for w, x in zip(row, inputs):
            acc = _binary(_binary(w, p) * x + acc, p)
        yield acc


def _clip(acc):
    return min(32767, max(-32768, round(acc)))


def step(matrix, state, bias, p):
    """Requantise one dense, ordered FMA pass back to signed Q15."""
    return tuple(map(_clip, _accumulators(matrix, state, bias, p)))


def self_test():
    """Each result is ordered as exact, binary32, bfloat16."""
    precisions = (24, 8)
    for p in precisions:
        half = Q(1, 1 << p)
        for sign in (1, -1):
            if (_binary(sign * (1 + half), p) != sign or
                    _binary(sign * (1 + 3 * half), p) != sign * (1 + 4 * half)):
                raise ArithmeticError("binary tie resolution")
        # The product alone rounds to 3 + 8*half. Fusing keeps the residual.
        fused = next(_accumulators(((1 + 2 * half,),), (3,), (-3,), p))
        if fused != 6 * half:
            raise ArithmeticError("intermediate product was rounded")
        for bad in (Q(1, 1 << 127), (1 << 128) - 1):
            try:
                _binary(bad, p)
            except ValueError:
                continue
            raise ArithmeticError("accepted an out-of-range value")

    h, delta, s = Q(1, 2), Q(1, 8192), 16384
    matrix = ((h, h), (Q(1, 4), h))

    def exact(state, bias):
        return tuple(b + sum(w * x for w, x in zip(row, state))
                     for row, b in zip(matrix, bias))

    def first(state, b):
        bias = (b, 0)
        arms = [next(_accumulators(matrix, state, bias, p)) for p in precisions]
        return (exact(state, bias)[0], *arms)

    # Saturation hides the incorrect branch on the first row.
    clip = tuple(map(round, first((32767, 32767), h - delta)))
    residual = first((s, -s), delta)
    if clip != (32767, 32768, 32768) or residual != (delta, 0, 0):
        raise ArithmeticError("lost the clip or cancellation witness")

    bias = (h + delta, 4096)
    ref = (s, s)
    arms = [ref, ref]
    for _ in range(64):
        ref = tuple(map(_clip, exact(ref, bias)))
        arms = [step(matrix, x, bias, p) for x, p in zip(arms, precisions)]
        if ref != (s + 1, s) or arms != [(s, s), (s, s)]:
            raise ArithmeticError("lost the separated fixed points")
    return {"clip": clip, "residual": residual, "after64": (ref, *arms)}


def recalibrate(value, step_size, bits, p):
    """Low-bit affine readout after rounded operands and a rounded quotient."""
    ratio = _binary(_binary(value, p) / _binary(step_size, p), p)
    zero = (1 << (bits - 1)) - 1
    return min((1 << bits) - 1, max(0, zero + round(ratio)))
