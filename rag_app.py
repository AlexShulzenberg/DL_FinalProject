"""Alternate course entry point for the integrated CV and NLP app."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
