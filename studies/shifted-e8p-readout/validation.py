"""Rebuild the train-only vocabulary and authenticate the entire held-out token stream."""
import argparse
import hashlib
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


WT = "datasets/Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/"
FW = "datasets/HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/"
DIGEST = "9124f9c90dc048b72e3445d414669ad71c1cffcbd849245ff80dd8a5677f8974"


def lines(fs, path, keep):
    with fs.open(path, "rb", block_size=2**20) as f:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=["text"]):
            for line in batch.column(0).to_pylist():
                if line and keep(line):
                    yield line


def prepare(dest):
    fs = HfFileSystem(token=False)
    wt = list(islice(lines(fs, WT+"train-00000-of-00002.parquet", str.strip), 60000))
    fw = list(islice(lines(fs, FW+"000_00000.parquet", lambda s: len(s) >= 120), 15000))
    if (len(wt), len(fw)) != (60000, 15000):
        raise ValueError("incomplete training prefix")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=8192, min_frequency=2, special_tokens=["<unk>", "<eos>"])
    tok.train_from_iterator(wt+fw, trainer=trainer)
    val = lines(fs, WT+"validation-00000-of-00001.parquet", str.strip)
    eos = tok.token_to_id("<eos>")
    ids = np.array([i for s in val for i in (*tok.encode(s).ids, eos)], dtype="<u2")
    if hashlib.sha256(ids.tobytes()).hexdigest() != DIGEST:
        raise ValueError("validation vocabulary or source mismatch")
    dest.write_bytes(ids.tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    prepare(p.parse_args().destination)
