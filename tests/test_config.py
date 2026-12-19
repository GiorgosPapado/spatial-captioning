import os

from spcap.config import Settings, expand_env, load_config


def test_expand_env_default_and_override(monkeypatch):
    monkeypatch.delenv("SOME_UNSET_VAR", raising=False)
    assert expand_env("${SOME_UNSET_VAR:-fallback}") == "fallback"
    monkeypatch.setenv("SOME_UNSET_VAR", "x")
    assert expand_env({"a": ["${SOME_UNSET_VAR:-fallback}"]}) == {"a": ["x"]}


def test_data_root_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(tmp_path))
    assert Settings().data_root == tmp_path


def test_default_yaml_loads_with_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(tmp_path))
    cfg = load_config()
    assert os.path.normpath(cfg["data_root"]) == os.path.normpath(str(tmp_path))
    assert cfg["detector"]["name"] == "torchvision_maskrcnn_v2"


def test_missing_config_is_empty(tmp_path):
    assert load_config(tmp_path / "missing.yaml") == {}
