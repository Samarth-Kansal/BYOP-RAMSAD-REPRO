"""Python 3.14 inspects help strings when registering options. Hydra supplies a lazy object."""

import argparse
import runpy
import sys
from pathlib import Path

original = argparse.ArgumentParser.add_argument


def add_argument(self, *flags, **kwargs):
    if "--shell-completion" in flags and type(kwargs.get("help")).__name__ == "LazyCompletionHelp":
        kwargs["help"] = "Install or uninstall shell completion"
    return original(self, *flags, **kwargs)


if sys.version_info >= (3, 14):
    argparse.ArgumentParser.add_argument = add_argument
runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "RAMSAD/alignment/train.py"), run_name="__main__"
)
