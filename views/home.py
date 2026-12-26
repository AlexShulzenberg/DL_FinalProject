#!/usr/bin/env python
# coding: utf-8

"""Home page: app overview, configured categories, links."""

import streamlit as st

from app.ui import load_cfg

st.set_page_config(
    page_title='AI image assistant',
    page_icon=':mag:',
)

st.header('AI image assistant', divider='rainbow')
st.markdown(
    """
    AI image assistant is an application that will help you
    to work with your images and organize them by categories.
    It can also help you to identify your friends at the photo
    or recognize and extract text from the images.
    ### The application can:
    - describe images
    - find objects and people
    - find the right category for image
    ### How does it work?
    - many computer vision models are under the hood
    - images are stored in a database with categories
    - application has a friendly UI to help you
    """
)
st.divider()

cfg = load_cfg()
st.write('#### Categories configured (config.json)')
st.caption(', '.join(cfg['classes']))
st.caption(f'Uncertain images go to `other` (threshold: {cfg["th_others"]})')
st.divider()

st.markdown(
    """
    More information:
    - DL course page https://github.com/vgarshin/dlba_course_miba_26
    - Telegram channel https://t.me/+3LUzUw42-_M0ZDVi
    """
)
