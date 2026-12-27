"""Fetch the pinned Amazon model once. Subsequent experiments verify it offline."""
from hashlib import file_digest
from pathlib import Path

REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"
MODEL = Path(__file__).resolve().parents[1] / "weights/chronos-2"
SHA256 = {
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
}


def verify():
    for name, expected in SHA256.items():
        with (MODEL / name).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
    print("Verified amazon/chronos-2", REVISION)


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download

    for filename in SHA256:
        if not (MODEL / filename).exists():
            hf_hub_download("amazon/chronos-2", filename, revision=REVISION, local_dir=MODEL)
    verify()
