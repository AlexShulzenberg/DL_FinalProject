#!/usr/bin/env python
# coding: utf-8

"""App settings: all paths resolved from this file location, not from the CWD."""

from dataclasses import dataclass
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / 'config.json'
DATA_PATH = APP_DIR / 'data'
IMGS_PATH = DATA_PATH
DB_PATH = DATA_PATH / 'db'
LOG_PATH = APP_DIR / 'history.log'


@dataclass(frozen=True)
class Settings:
    """All app paths in one place."""

    app_dir: Path
    config_path: Path
    data_path: Path
    imgs_path: Path
    db_path: Path
    log_path: Path


SETTINGS = Settings(
    app_dir=APP_DIR,
    config_path=CONFIG_PATH,
    data_path=DATA_PATH,
    imgs_path=IMGS_PATH,
    db_path=DB_PATH,
    log_path=LOG_PATH,
)
