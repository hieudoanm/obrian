from obrian.core.config import Config


def test_explicit_root(tmp_path):
    c = Config(root=tmp_path / "obr")
    assert c.root == tmp_path / "obr"
    assert c.models_dir == tmp_path / "obr" / "models"
    assert c.cache_dir == tmp_path / "obr" / "cache"
    assert c.logs_dir == tmp_path / "obr" / "logs"
    assert c.state_file == tmp_path / "obr" / "runtime-state.json"
    assert c.registry_file == tmp_path / "obr" / "models" / "registry.json"
    assert c.config_file == tmp_path / "obr" / "config.yaml"


def test_env_var_overrides_root(tmp_path, monkeypatch):
    monkeypatch.setenv("OPEN_BRAIN_HOME", str(tmp_path / "env-root"))
    c = Config()
    assert c.root == tmp_path / "env-root"


def test_new_env_var_wins_over_legacy(tmp_path, monkeypatch):
    monkeypatch.setenv("OBRIAN_HOME", str(tmp_path / "new-root"))
    monkeypatch.setenv("OPEN_BRAIN_HOME", str(tmp_path / "old-root"))
    assert Config().root == tmp_path / "new-root"


def test_ensure_dirs(tmp_path):
    c = Config(root=tmp_path / "obr")
    c.ensure_dirs()
    for d in (c.models_dir, c.cache_dir, c.logs_dir):
        assert d.is_dir()
