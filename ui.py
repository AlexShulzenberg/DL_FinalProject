#!/usr/bin/env python
# coding: utf-8

"""Shared helpers: config loading, local file store, logging."""

import datetime
import json

import streamlit as st

from app.config import CONFIG_PATH, DB_PATH, IMGS_PATH, LOG_PATH


@st.cache_data(show_spinner=False)
def load_cfg():
    """
    Read `config.json` (classes, categories, threshold); cached between reruns.

    """
    with open(CONFIG_PATH) as file:
        cfg = json.load(file)
    return cfg


class Store:
    """Local file store: image folders, friends DB, history log."""

    def __init__(self, imgs_path, db_path, log_path):
        self.imgs_path = imgs_path
        self.db_path = db_path
        self.log_path = log_path

    def ensure_dirs(self):
        """Create data and db folders if missing."""
        for path in [self.imgs_path, self.db_path]:
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)

    def log(self, event):
        """Append a timestamped line to `history.log`."""
        msg = f'{datetime.datetime.now()} - {event}\n'
        with open(self.log_path, 'a') as file:
            file.write(msg)


store = Store(imgs_path=IMGS_PATH, db_path=DB_PATH, log_path=LOG_PATH)
