"""Distinguish matrix storage, non-embedding arrays and the whole parameter set."""
import argparse
import json
import runpy
from pathlib import Path


IN = runpy.run_path(str(Path(__file__).with_name("inputs.py")))


def run(allocation, quality):
    manifest, _ = IN["package"]()
    aux = manifest["accounting"]["total_aux_bytes"]
    emb = manifest["accounting"]["total_emb_bytes"]
    copies = sum(manifest["entries"]["core.memory."+k]["nbytes"] for k in ("k1", "k2"))
    result = {}
    for arm in ("e8p12", "hybrid_attention", "hybrid_frontier", "e8p16"):
        packed = quality[arm]["core_bytes"]
        result[arm] = dict(packed=packed, non_embedding=packed+aux,
                           non_embedding_including_normalised_keys=packed+aux+copies,
                           all_parameter_arrays=packed+aux+emb,
                           all_parameter_arrays_and_normalised_keys=packed+aux+emb+copies)
    front = allocation["frontier"]
    caps = {}
    for extra in (0, aux, aux+copies):
        best = next(p for p in reversed(front) if p[0]+extra < 24*2**20)
        caps[str(extra)] = {"bytes": best[0]+extra, "mask": best[1], "sse": best[2]}
    return dict(aux_bytes=aux, embedding_bytes=emb, normalised_key_copies=copies,
                arms=result, best_under_24_by_extra_bytes=caps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("allocation", type=Path)
    parser.add_argument("quality", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.allocation.read_text()), json.loads(args.quality.read_text())), indent=2))
