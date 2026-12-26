#!/usr/bin/env python
# coding: utf-8

"""Streamlit entrypoint: navigation (st.navigation / st.Page) + sidebar box."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import SETTINGS
from app.ui import load_cfg, store

st.set_page_config(page_title="AI image assistant", page_icon=":material/mood:", layout="wide")


def page(key, title, icon, default=False):
    return st.Page(f"views/{key}.py", title=title, icon=f":material/{icon}:", default=default)


PAGES = {
    "home": page("home", "AI image assistant", "home", default=True),
    "classify": page("classify", "Classify images", "image_search"),
    "extract_texts": page("extract_texts", "Extract texts (OCR)", "description"),
    "texts_search": page("texts_search", "Texts search", "search"),
    "gallery": page("gallery", "Gallery", "photo_library"),
    "friends": page("friends", "Friends database", "group"),
    "logs": page("logs", "Logs and stats", "monitoring"),
}
SECTIONS = {
    "Start": ["home"],
    "Image tools": ["classify", "gallery", "friends"],
    "Text tools": ["extract_texts", "texts_search"],
    "Results": ["logs"],
}
menu = {sec: [PAGES[k] for k in keys if k in PAGES] for sec, keys in SECTIONS.items()}
pg = st.navigation({sec: pages for sec, pages in menu.items() if pages})

with st.sidebar:
    st.divider()
    cfg = load_cfg()
    st.markdown("**AI image assistant** · CV final project")
    st.caption(f"Categories: {len(cfg['classes'])} + `other`")
    st.caption(f"Store: **local files** (`{SETTINGS.data_path.name}/`)")
    st.caption(f"Logs: `{store.log_path.name}`")

store.ensure_dirs()
pg.run()
