import csv

import pytest

from src.data_pipeline.build_splits import build, script
from src.data_pipeline.load_dataset import load_dataset, LABELS
from src.data_pipeline.normalize import normalize


def test_normalization():
    text = "آهـــلاً @abc https://example.net، زوييييين!!! 😂 333 merci"
    assert normalize(text) == "اهلا <USER> <URL>، زويين!!! 😂 333 merci"
    assert script(text) == "mixed"
    assert script("فرحان @name") == "arabic"


def test_alignment(tmp_path):
    audit = build(output=tmp_path)
    raw = load_dataset("data/raw/ary")
    assert raw == load_dataset(tmp_path / "ary_raw")
    normalized = load_dataset(tmp_path / "ary_normalized")
    assert [a["rows"] for a in audit.values()] == [1608, 267, 812]
    for split, rows in raw.items():
        assert normalized[split] == [dict(r, text=normalize(r["text"])) for r in rows]


def test_training(tmp_path):
    from transformers import XLMRobertaConfig, XLMRobertaModel, BertTokenizer
    from src.models.second_encoder.train import configuration, run

    model = tmp_path / "tiny"
    model.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]
    (model / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizer(str(model / "vocab.txt")).save_pretrained(model)
    XLMRobertaModel(XLMRobertaConfig(
        vocab_size=32, hidden_size=8, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=16, max_position_embeddings=64,
    )).save_pretrained(model)
    for split in ("train", "dev", "test"):
        with (tmp_path / f"{split}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "text", *LABELS])
            writer.writerow(["eng", "ignored", *([0] * 6)])
            for i in range(2):
                writer.writerow([f"ary_{split}_{i}", ["hello", "world"][i], *([i] * 6)])
    assert build(tmp_path, tmp_path)["train"]["rows"] == 2
    cfg = configuration()
    cfg.update(model_name=str(model), data_dir=str(tmp_path / "ary_raw"), output_root=str(tmp_path))
    cfg["search"].update(n_trials=1, grid=dict(lr=[2e-5], epochs=[1], batch_size=[2], max_length=[16]))
    assert run(cfg)["metrics"]
    for seed in (42, 43, 44):
        assert (tmp_path / "raw" / f"seed_{seed}" / "test_predictions.csv").exists()
    with (tmp_path / "test.csv").open("a") as f:
        f.write("ary_dev_0,hello,0,0,0,0,0,0\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_dataset(tmp_path)
