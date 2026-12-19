import json
import struct

import pytest
from conftest import ROOT
from bloom100m.export import export
from bloom100m.train import sha256_file

CONFIGS = sorted((ROOT / "configs").glob("*.json"))


def tiny_safetensors(path):
    data = struct.pack("<2f", 1.0, 2.0)
    header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, len(data)]}}).encode()
    header += b" " * ((8 - len(header) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.name)
def test_exported_config_hashes_to_recorded_config_sha256(tmp_path, config):
    """Training records sha256_file(--config) (train.py settings["config_sha256"]); export copies it into
    metrics.json, so the exported config.json must hash to it."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    tiny_safetensors(ckpt / "model.safetensors")
    settings = {"config_sha256": sha256_file(config), "tokenizer_sha256": "t", "manifest_sha256": "m",
                "peak_lr": 1e-3, "warmup_steps": 1, "decay_frac": 0.1, "final_frac": 0.1, "total_steps": 2}
    (ckpt / "state.json").write_text(json.dumps({"step": 1, "tokens_seen": 1, "params": 2,
                                                 "skipped_steps": 0, "settings": settings}))
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}")
    out = tmp_path / "out"
    export(ckpt, config, tok, out)
    metrics = json.loads((out / "metrics.json").read_text())
    assert sha256_file(out / "config.json") == metrics["config_sha256"]
