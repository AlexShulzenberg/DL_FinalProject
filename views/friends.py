#!/usr/bin/env python
# coding: utf-8

"""Friends database: gallery of friends' photos + upload new ones."""

import io
import os

import streamlit as st
from PIL import Image

from app.ui import store

# page headers and info text
st.set_page_config(
    page_title='Friends database',
    page_icon=':microscope:'
)
st.header('Database contains images of the friends', divider='rainbow')

st.markdown(
    """
    Here you can see all images of the friends
    and update databes with new people.
    """
)
st.divider()

N_COLS = 3
DB_PATH = str(store.db_path)


@st.cache_data(show_spinner=False)
def imgs_data(path):
    img_files = [
        f for f in os.listdir(path)
        if f.lower().endswith('.jpg')
    ]
    data = [{
        'img_name': f.replace('.jpg', ''),
        'img_path': f'{path}/{f}'
    } for f in img_files]
    return data


# display a gallery of images
st.write('#### Gallery')
n_cols = st.slider('Width:', min_value=1, max_value=5, value=N_COLS)
imgs_list = imgs_data(path=DB_PATH)
cols = st.columns(n_cols)
for i, img in enumerate(imgs_list):
    with cols[i % n_cols]:
        st.image(
            img['img_path'],
            caption=img['img_name'],
            width='stretch'
        )
st.divider()

# upload more images
st.write('#### Upload your image')
uploaded_file = st.file_uploader('Select an image file (JPEG format)')
if uploaded_file is not None:
    file_name = uploaded_file.name
    if '.jpg' in file_name:
        bytes_data = uploaded_file.read()
        img = Image.open(io.BytesIO(bytes_data))
        img.save(f'{DB_PATH}/{file_name}')

        # logging and refresh of the gallery
        store.log(f'file "{file_name}" saved in database')
        imgs_data.clear()
        st.success(f'Saved: {DB_PATH}/{file_name}')
    else:
        st.error('File read error', icon='⚠️')
st.divider()
