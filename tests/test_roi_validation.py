import numpy as np
import pytest

from jdll_cross_goose.full_validation import membership_ap


def test_reserved_run_accepts_its_own_roi_cache_and_protects_existing_models(tmp_path):
    from jdll_cross_goose.training import check_output_directory

    directory = tmp_path / "run"
    dataset = directory / ".annotation_cache" / "dataset"
    dataset.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        check_output_directory(directory, dataset, True)
    (dataset / "jdll-source-pairs.json").write_text("{}")
    check_output_directory(directory, dataset, True)
    with pytest.raises(FileExistsError):
        check_output_directory(directory, tmp_path / "elsewhere", True)
    with pytest.raises(FileExistsError):
        check_output_directory(directory, dataset, False)
    (directory / "weights.ckpt").write_bytes(b"existing model")
    with pytest.raises(FileExistsError):
        check_output_directory(directory, dataset, True)


def test_validation_counts_an_occluded_object():
    prediction = np.array([[1, 1, 0], [1, 1, 0]])
    visible = [0, 1, 3, 4]
    occluded = [1, 4]
    np.testing.assert_array_equal(membership_ap([visible, occluded], prediction), [.5, .5, .5])
    np.testing.assert_array_equal(membership_ap([visible], prediction), [1, 1, 1])
    np.testing.assert_array_equal(membership_ap([], prediction), [0, 0, 0])
    np.testing.assert_array_equal(membership_ap([], np.zeros_like(prediction)), [1, 1, 1])
