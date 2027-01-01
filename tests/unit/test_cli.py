"""Unit tests of the ``litmetrics`` command (``litmetrics/__init__.py``).

The command passes its arguments on to ``streamlit run`` plus the theme and the upload limit,
which Streamlit would otherwise only read from ``.streamlit/config.toml`` in the folder the app
starts in.
"""

import tomllib
from pathlib import Path

from litmetrics import streamlit_args
from litmetrics.config import LoadConfig

ROOT = Path(__file__).resolve().parents[2]


def _config() -> dict:
    return tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))


def test_theme_is_passed_as_an_absolute_path_inside_the_package():
    """The theme is an existing file of the package, and the user's arguments are kept.

    Case: the app started outside the project root, or installed, finds no theme and every chart
    fails; or an argument of the user is lost.
    Affects: litmetrics/__init__.py (streamlit_args, THEME), ui/theme.toml
    How: builds the arguments with a port and checks the path and the end of the list.
    """
    args = streamlit_args(["--server.port", "1"])
    (base,) = [a.removeprefix("--theme.base=") for a in args if a.startswith("--theme.base=")]
    assert Path(base).is_file()
    assert Path(base).is_relative_to(ROOT / "src" / "litmetrics")
    assert args[-2:] == ["--server.port", "1"]


def test_config_toml_only_points_at_the_same_theme():
    """``.streamlit/config.toml`` sets only ``theme.base``, to the theme of the command.

    Case: a color left in config.toml overrides the theme, or a plain ``streamlit run`` looks
    different from ``litmetrics``.
    Affects: .streamlit/config.toml, litmetrics/__init__.py (THEME)
    How: reads the theme section of config.toml and compares the file it names.
    """
    theme = _config()["theme"]
    assert set(theme) == {"base"}
    assert f"--theme.base={ROOT / theme['base']}" in streamlit_args([])


def test_upload_limit_is_passed_on():
    """The upload limit of the config is passed on the command line.

    Case: an installed app does not read .streamlit/config.toml and rejects files over 200 MB.
    Affects: litmetrics/__init__.py (streamlit_args), config.py (LoadConfig.max_upload_mb)
    How: builds the arguments and looks for the option.
    """
    assert f"--server.maxUploadSize={LoadConfig.max_upload_mb}" in streamlit_args([])


def test_upload_limit_given_by_the_user_wins():
    """A limit given by the user is kept and not duplicated.

    Case: two ``--server.maxUploadSize`` options, the user's silently overridden.
    Affects: litmetrics/__init__.py (streamlit_args)
    How: passes a limit of 50 and checks it is the only one.
    """
    args = streamlit_args(["--server.maxUploadSize=50"])
    assert [a for a in args if a.startswith("--server.maxUploadSize")] == [
        "--server.maxUploadSize=50"
    ]


def test_config_toml_has_the_same_upload_limit():
    """``config.toml`` and ``LoadConfig`` agree on the upload limit.

    Case: ``streamlit run`` (config.toml) and ``litmetrics`` (LoadConfig) accept different sizes.
    Affects: .streamlit/config.toml, config.py (LoadConfig.max_upload_mb)
    How: reads the limit from config.toml and compares.
    """
    assert _config()["server"]["maxUploadSize"] == LoadConfig.max_upload_mb
