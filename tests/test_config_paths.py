"""Tests of the resolution of the paths of the configuration."""

from pathlib import Path

from wqu.config import _resolve_path


def test_relative_paths_keep_symbolic_links(tmp_path: Path):
    external = tmp_path / "external" / "processed"
    external.mkdir(parents=True)
    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    (project / "data" / "processed").symlink_to(external)
    resolved = _resolve_path("data/processed", project / "configs" / "..")
    assert resolved == project / "data" / "processed"
    assert resolved.parent == project / "data"


def test_absolute_and_user_paths_are_kept(tmp_path: Path):
    assert _resolve_path(str(tmp_path / "a"), tmp_path / "project") == tmp_path / "a"
    assert _resolve_path("~/data", tmp_path) == Path.home() / "data"
