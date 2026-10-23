import json

import pytest

from genealogy import ModelAncestry as A
from genealogy.loading import load_model


def test_real_huggingface_roundtrip_with_labels(tmp_path, save_model):
    ancestry = A("dev-student", (A("teacher", (A("root"),)),), (1.0,), "code")
    path = save_model(tmp_path / "labeled", ancestry)
    model, tokenizer = load_model(path)
    assert model.ancestry == ancestry
    assert model.config.model_ancestry == ancestry.to_dict()
    assert not model.training
    assert tokenizer("the cat").input_ids == [1, 2]


def test_missing_label_is_distinct_from_known_no_teachers(tmp_path, save_model):
    unlabeled = save_model(tmp_path / "unlabeled")
    base = save_model(tmp_path / "base", A("base"))
    assert load_model(unlabeled)[0].ancestry is None
    assert load_model(base)[0].ancestry == A("base")


def test_bad_config_label_fails(tmp_path, save_model):
    path = tmp_path / "broken"
    save_model(path)
    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    config["model_ancestry"] = {"model_id": "s", "teachers": "bad"}
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_model(str(path))
