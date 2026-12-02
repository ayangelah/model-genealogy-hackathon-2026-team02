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


def test_apertus_text_blind_checkpoint_uses_existing_loader_and_scorer(
    tmp_path, save_model
):
    from transformers import (
        Apertus1p5TextConfig,
        Apertus1p5TextForCausalLM,
        AutoTokenizer,
    )

    from genealogy.baselines import loss_features, no_teachers
    from genealogy.scoring import score

    tokenizer = AutoTokenizer.from_pretrained(save_model(tmp_path / "tokenizer"))
    assert tokenizer is not None
    model_id = "model-08b9afcd1ea748f28f2a297e6d5a540e"
    path = tmp_path / model_id
    config = Apertus1p5TextConfig(
        vocab_size=32,
        output_vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    Apertus1p5TextForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    model, tokenizer = load_model(path)
    assert type(model) is Apertus1p5TextForCausalLM
    assert model.ancestry is None
    assert len(loss_features(model, tokenizer, ["the cat"])) == 1

    predictions = {model_id: no_teachers(model_id)}
    organizer_answers = {model_id: A(model_id, (A("teacher"),))}
    assert score(predictions, organizer_answers) == {"edge_f1": 0.0, "exact_match": 0.0}
