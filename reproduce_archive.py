"""Regenerate the thesis comparison tables and figures from the archived runs."""

import runpy

from experiments.archive_tables import main

if __name__ == "__main__":
    main()
    runpy.run_module("experiments.archive_figures", run_name="__main__")
