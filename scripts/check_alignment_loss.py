"""Offline control for a single shared description. No MPNet inference or model fitting."""
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from check_alignment import UP, SEGMENTS, config, split_rows

sys.path.insert(0, str(UP / "alignment"))
from model.embedding_alignment import EmbeddingAlignmentModel

seed = config("config.yaml")["seed"]
torch.manual_seed(seed)
settings = config("training/default.yaml")
model_config = config("model/default.yaml")
data = pd.read_parquet(SEGMENTS / "train_segments.parquet")
train, valid = split_rows(data, seed, settings["train_val_split"])
assert train.desc.nunique() == 1 and train.dataset_name.nunique() == 2 and len(train) == 2
# The upstream trainer does not pass this disabled config key to the constructor.
if model_config.pop("align_anomalies_only", False):
    raise ValueError("Expected the released default configuration")
model = EmbeddingAlignmentModel(**model_config)
x = torch.tensor(np.stack(train["amazon_chronos-2"]), dtype=torch.float32)
# A shared unit vector tests the loss algebra when all descriptions are identical.
# It has no semantic meaning. It is never used for real retrieval.
text = torch.zeros((2, model_config["desc_emb_dim"]))
text[:, 0] = 1
z, w = model(x, text)
loss, _ = model.compute_loss(z, w, descriptions=train.desc.tolist(), desc_emb=text,
                             series_ids=train.dataset_name.tolist(), ts_emb=x)
loss.backward()
gradient = max(p.grad.abs().max().item() for p in model.parameters() if p.grad is not None)
print("Offline control only. Real Chronos vectors, identical synthetic text vectors, no optimizer step.")
print("Training segments",len(train),"loss",loss.item(),"max absolute gradient",gradient)
assert loss.item() == 0 and gradient < 1e-6
print("Verify top-5 behavior on a square matrix of the expected validation size.")
try:
    torch.zeros((len(valid),len(valid))).topk(5,dim=1)
except RuntimeError as err:
    print("Expected error for validation size", len(valid), str(err))
else:
    raise AssertionError("Unexpected validation behavior")
