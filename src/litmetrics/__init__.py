"""litmetrics package. ``main`` is the ``litmetrics`` command declared in pyproject.toml."""

import sys
from pathlib import Path

# The theme, inside the package: found in a clone of the repository and in an installed package
# alike.
THEME = Path(__file__).resolve().parent / "ui" / "theme.toml"


def main() -> None:
    """Start the Streamlit app, as ``streamlit run src/litmetrics/app.py`` would. Command-line
    arguments are passed on to ``streamlit run`` (``uv run litmetrics --server.port 8502``).

    The theme is always passed as an absolute ``--theme.base``, and the upload limit as
    ``--server.maxUploadSize``: Streamlit only reads ``.streamlit/config.toml`` from the
    directory the app starts in, so without them the app started from any other directory (or
    installed as a package) has no theme, every chart fails and large files are rejected.
    """
    # Imported here: this module runs on any ``import litmetrics...``, and ``core`` must stay
    # importable without loading Streamlit.
    from streamlit.web import cli

    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), *streamlit_args(sys.argv[1:])]
    sys.exit(cli.main())


def streamlit_args(argv: list[str]) -> list[str]:
    """Arguments for ``streamlit run``: the theme and the upload limit
    (``LoadConfig.max_upload_mb``) unless ``argv`` sets one, then ``argv``.
    """
    from litmetrics.config import LoadConfig

    # Command-line options win over .streamlit/config.toml.
    args = [f"--theme.base={THEME}"]
    if not any(a.startswith("--server.maxUploadSize") for a in argv):
        args.append(f"--server.maxUploadSize={LoadConfig.max_upload_mb}")
    return [*args, *argv]
