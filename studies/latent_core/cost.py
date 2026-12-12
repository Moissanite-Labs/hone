"""Dense reference arithmetic for one complete, batch-one forward pass."""

from .latent import CODE, GRU_INPUT, GRU_WIDTH, INNER
from .tasks import CLASSES, SLOTS
from .transformer import FF, HEADS, LAYERS, WIDTH


def flops(arm: str, task: str, depth: int, burst: int = 0) -> int:
    """Count scalar arithmetic, including nonlinearities, excluding comparisons.

    A dot of length k costs 2k-1, or 2k with bias. Count the specified dense
    shapes, independent of CPU fusion, SIMD and softmax implementation.
    """
    length = (depth if task == "C" else SLOTS) + burst
    if arm in ("slots", "hybrid"):
        # Key comparisons, argmax, masking and gathers are discrete.
        read = CODE * (2 * SLOTS - 1)
        if task == "B" and arm == "hybrid":
            # Four unscaled learned dots, softmax and four-way read.
            read = (2 * CODE - 1) * CLASSES + 4 * CLASSES - 1 + CODE * (2 * CLASSES - 1)
        elif task == "B":
            read += 2 * CODE * SLOTS + 4 * SLOTS - 1  # scaled dots + softmax
        elif arm == "hybrid" and task == "C" and depth > SLOTS:
            read = 0  # Pops move entire frames without a dense read.
        cell = 10 * CODE * INNER + 2 * CODE  # two affine maps, product, tanh
        return depth * (read + cell) + 2 * CODE * CLASSES
    if arm == "gru":
        # Six biased maps, two sigmoids, reset, tanh and mixing.
        step = 6 * GRU_WIDTH * (GRU_INPUT + GRU_WIDTH) + 11 * GRU_WIDTH
        return length * GRU_INPUT + (length + 1 + depth) * step + 2 * GRU_WIDTH * CLASSES
    if arm not in ("cot", "direct"):
        raise ValueError(arm)

    total = length + depth
    copies = length if arm == "cot" and task == "C" else 0
    queries = total + copies
    if arm == "cot":
        # Full prefill, then one new query and KV pair per prediction.
        pairs = length**2 + depth * length + depth * (depth + 1) // 2 + copies**2
        outputs = depth + copies
    else:
        pairs = total**2
        outputs = 1
    norm = 7 * WIDTH + 3  # mean, centered variance, reciprocal sqrt, affine
    block = 2 * norm + 8 * WIDTH**2 + 4 * WIDTH * FF + 2 * WIDTH
    # Per head: scaled dot + mask, stable softmax (4k-1), weighted sum.
    attention = (4 * WIDTH + 5 * HEADS) * pairs - (WIDTH + HEADS) * queries
    layout = total * (9 * WIDTH // 2) + copies * WIDTH
    return (layout + LAYERS * (queries * block + attention)
            + outputs * (norm + 2 * WIDTH * CLASSES))


def tokens(arm: str, task: str, depth: int, burst: int = 0) -> int:
    """Emitted words including the answer. Stack copies are parallel."""
    if arm != "cot":
        return 1
    return depth + (depth + burst if task == "C" else 0)
