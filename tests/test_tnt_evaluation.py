import numpy as np


def test_official_evaluator_samples_mesh_surfaces():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    source = (
        root / "third_party" / "tanks_and_temples_evaluation" / "run.py"
    ).read_text(encoding="utf-8")
    assert "mesh.sample_points_uniformly(number_of_points=12800000)" in source
    assert "Vector3dVector(mesh.vertices)" not in source


def test_official_fscore_is_zero_when_precision_and_recall_are_zero(tmp_path):
    from third_party.tanks_and_temples_evaluation.evaluation import (
        get_f1_score_histo2,
    )

    precision, recall, fscore, *_ = get_f1_score_histo2(
        0.01,
        str(tmp_path),
        5,
        np.array([1.0]),
        np.array([1.0]),
        verbose=False,
    )
    assert (precision, recall, fscore) == (0.0, 0.0, 0.0)
