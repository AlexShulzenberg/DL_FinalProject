#!/usr/bin/env python
# coding: utf-8

"""Logs and stats: history of image processing events."""

import streamlit as st

from app.config import LOG_PATH

# page headers and info text
st.set_page_config(
    page_title='Logs and stats',
    page_icon=':gear:'
)
st.header('Stats of AI-assistant for image processing', divider='rainbow')

if LOG_PATH.exists():
    with open(LOG_PATH) as file:
        logs = file.read()
    st.text(logs)
else:
    st.info('No logs yet — upload an image on the Classify images page.')
st.divider()
