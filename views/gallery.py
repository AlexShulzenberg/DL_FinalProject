#!/usr/bin/env python
# coding: utf-8

"""Gallery: images stored by categories in the local store."""

import os

import streamlit as st

from app.ui import load_cfg, store

# page headers and info text
st.set_page_config(
    page_title='Gallery',
    page_icon=':microscope:'
)
st.header('Database contains images by the categories', divider='rainbow')

st.markdown(
    """
    Here you can see all the images
    classified by the categories with
    help of AI-assistant.
    """
)
st.divider()

N_COLS = 3
IMGS_PATH = str(store.imgs_path)
APP_CONFIG = load_cfg()
DB_DICT = {**APP_CONFIG['db_dict'], 'other': 'other'}
CLASSES = list(DB_DICT.keys())


@st.cache_data(show_spinner=False)
def imgs_data(path, classes, db_dict):
    data = {}
    for c in classes:
        cat_path = f'{path}/{db_dict[c]}'
        os.makedirs(cat_path, exist_ok=True)
        img_files = [
            f for f in os.listdir(cat_path)
            if f.lower().endswith('.jpg')
        ]
        data[c] = [{
            'img_name': f,
            'img_path': f'{cat_path}/{f}'
        } for f in img_files]
    return data


# display a gallery of images
n_cols = st.slider('Width:', min_value=1, max_value=5, value=N_COLS)
if st.button('Refresh'):
    imgs_data.clear()
imgs_list = imgs_data(path=IMGS_PATH, classes=CLASSES, db_dict=DB_DICT)
for c in CLASSES:
    st.write(f'#### Gallery of images from category -{DB_DICT[c]}-')
    cols = st.columns(n_cols)
    for i, img in enumerate(imgs_list[c]):
        with cols[i % n_cols]:
            st.image(
                img['img_path'],
                caption=img['img_name'],
                width='stretch'
            )
    st.divider()
