from spcap import lineage
from spcap.training import run


def test_library_versions_is_one_public_helper_for_train_evaluate_and_prepare_data():
    versions = lineage.library_versions()
    assert set(versions) == {"torch", "torchvision", "transformers"}
    assert all(v is None or isinstance(v, str) for v in versions.values())
    assert not hasattr(run, "_library_versions")  # the private copy in training/run.py is gone
