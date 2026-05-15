from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.submission import SubmissionGenerator


def test_generate_and_validate_submission_preserves_id_order(tmp_path):
    sample_path = tmp_path / "sample_submission.csv"
    output_path = tmp_path / "submission.csv"
    test_ids = pd.Series([10, 11, 12], name="id")
    sample = pd.DataFrame({"id": test_ids, "Heart Disease": [0.0, 0.0, 0.0]})
    sample.to_csv(sample_path, index=False)

    generator = SubmissionGenerator()
    submission = generator.generate_submission([0.1, 0.8, 0.4], test_ids, output_path)
    result = generator.validate_submission(
        submission,
        sample_path,
        test_ids=test_ids,
        output_path=output_path,
    )

    assert output_path.exists()
    assert list(submission.columns) == ["id", "Heart Disease"]
    assert submission["id"].tolist() == [10, 11, 12]
    assert result.row_count == 3
    assert result.ids_match_test is True
    assert result.probabilities_min == pytest.approx(0.1)
    assert result.probabilities_max == pytest.approx(0.8)


def test_generate_submission_rejects_invalid_probability_range(tmp_path):
    generator = SubmissionGenerator()

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        generator.generate_submission([0.2, 1.2], [1, 2], tmp_path / "bad.csv")


def test_validate_submission_rejects_reordered_ids(tmp_path):
    sample_path = tmp_path / "sample_submission.csv"
    sample = pd.DataFrame({"id": [1, 2, 3], "Heart Disease": [0.0, 0.0, 0.0]})
    sample.to_csv(sample_path, index=False)
    bad_submission = pd.DataFrame({"id": [1, 3, 2], "Heart Disease": [0.2, 0.3, 0.4]})

    with pytest.raises(ValueError, match="IDs do not match"):
        SubmissionGenerator().validate_submission(
            bad_submission,
            sample_path,
            test_ids=[1, 2, 3],
        )


def test_blend_predictions_normalizes_weights_and_clips_roundoff():
    generator = SubmissionGenerator()
    blended = generator.blend_predictions(
        {
            "model_a": np.array([0.0, 0.5, 1.0]),
            "model_b": np.array([0.2, 0.7, 0.9]),
        },
        weights={"model_a": 2.0, "model_b": 1.0},
    )

    np.testing.assert_allclose(blended, np.array([0.06666667, 0.56666667, 0.96666667]))


def test_blend_predictions_rejects_misaligned_lengths():
    generator = SubmissionGenerator()

    with pytest.raises(ValueError, match="expected 2"):
        generator.blend_predictions({"a": [0.1, 0.2], "b": [0.3]})
