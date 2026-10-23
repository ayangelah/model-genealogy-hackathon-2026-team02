import json
import subprocess
import sys

import pytest

from example import run
from genealogy import ModelAncestry as A
from genealogy.scoring import read_ancestries, score


def test_cli_loads_models_predicts_and_scores_without_target_labels(
    tmp_path, save_model
):
    reference = save_model(tmp_path / "reference", A("reference", (A("teacher"),)))
    target = save_model(tmp_path / "target")
    manifest = tmp_path / "models.json"
    manifest.write_text(
        json.dumps({"references": [{"id": reference}], "targets": [{"id": target}]})
    )
    probes = tmp_path / "probes.txt"
    probes.write_text("the cat sat\nthe dog sat\n")
    output = tmp_path / "predictions.json"
    subprocess.run(
        [
            sys.executable,
            "example.py",
            "--models",
            str(manifest),
            "--probes",
            str(probes),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert score(read_ancestries(output), {target: A(target, (A("teacher"),))}) == {
        "edge_f1": 1,
        "exact_match": 1,
    }


@pytest.mark.parametrize(
    "manifest",
    [
        {"references": [], "targets": [{"id": "s"}]},
        {"references": [{"id": "s"}], "targets": []},
        {"references": [{"id": "s"}], "targets": [{"id": "s"}]},
        {"references": [{"id": "s"}, {"id": "s"}], "targets": [{"id": "t"}]},
    ],
)
def test_rejects_manifest_overlap_or_duplicates(manifest):
    with pytest.raises(ValueError):
        run(manifest, ["the cat"])


def test_requires_reference_labels(tmp_path, save_model):
    path = save_model(tmp_path / "unlabeled")
    with pytest.raises(ValueError, match="no ancestry label"):
        run({"references": [{"id": path}], "targets": [{"id": "target"}]}, ["the cat"])
