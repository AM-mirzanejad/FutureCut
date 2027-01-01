"""Jupyter integration.

    %load_ext futurecut.magic
    %%futurecut
    <paste the pipeline cell you are about to trust>

Or audit a file:  %futurecut path/to/pipeline.py
"""
from __future__ import annotations

from pathlib import Path

from .cli import render_text
from .scanner import scan_path, scan_source


def load_ipython_extension(ipython) -> None:  # pragma: no cover - notebook only
    from IPython.core.magic import register_cell_magic, register_line_magic

    @register_cell_magic
    def futurecut(line, cell):  # noqa: ARG001
        print(render_text(scan_source("<cell>", cell)))

    @register_line_magic
    def futurecut_file(line):  # noqa: ANN001
        print(render_text(scan_path(Path(line.strip()))))

    ipython.register_magic_function(futurecut, "cell", "futurecut")
    ipython.register_magic_function(futurecut_file, "line", "futurecut")
