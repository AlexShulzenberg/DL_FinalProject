#!/usr/bin/env python
# coding: utf-8

"""Extract text from images and PDF files."""

import os
import io
import pytesseract
import streamlit as st
from PIL import Image
from pdf2image import convert_from_bytes

####################################
########## YOUR CODE HERE ##########
####################################
# You will need to download a model
# to implement summarization from
# HugginFace Hub.
#
# You may want to use following models:
# https://huggingface.co/Falconsai/text_summarization
# https://huggingface.co/knkarthick/MEETING_SUMMARY
# ...or any other you like, but think of
# the size of the model (<1GB recommended)
#
# Your code may look like this:
#from transformers import pipeline
#with st.spinner('Please wait, application is initializing...'):
#    MODEL_SUM_NAME = '<YOUR_MODEL>'
#    SUMMARIZATOR = pipeline("summarization", model=MODEL_SUM_NAME)
####################################

# page headers and info text
st.set_page_config(
    page_title='Extract texts',
    page_icon=':microscope:'
)
st.header('Extract and summarize text', divider='rainbow')

st.markdown(
    f"""
    Upload an image or PDF to extract and summarize its text.
    """
)
st.divider()

####################################
########## YOUR CODE HERE ##########
####################################
# Use example from the class with
# OCR model for text extracting from
# the image or PDF file.
#
# Do not forget to add text summarization
# model and display the output to the OCR
# application's page
####################################

import shutil

if shutil.which('tesseract') is None:
    windows_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    if os.path.isfile(windows_path):
        pytesseract.pytesseract.tesseract_cmd = windows_path

from app import rag
from pypdf import PdfReader


def extract_upload(upload, lang):
    data = upload.getvalue()
    if not upload.name.lower().endswith(".pdf"):
        with Image.open(io.BytesIO(data)) as image:
            return pytesseract.image_to_string(image, lang=lang)
    pages = []
    for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
        content = (page.extract_text() or "").strip()
        if not content:
            image = convert_from_bytes(data, first_page=number, last_page=number)[0]
            content = pytesseract.image_to_string(image, lang=lang)
        pages.append(content)
    return "\n\n".join(pages)


uploaded_file = st.file_uploader("Upload an image or PDF", type=["jpg", "jpeg", "png", "pdf"])
language = st.selectbox("OCR language", ["eng", "rus", "eng+rus"],
                        help="Install the corresponding Tesseract language data before scanning.")
if uploaded_file and st.button("Extract text"):
    try:
        with st.spinner("Extracting text..."):
            extracted = extract_upload(uploaded_file, language)
        st.session_state["ocr_text"] = extracted
        st.session_state["ocr_source"] = uploaded_file.name
        st.session_state["ocr_editor"] = extracted
    except Exception as exc:
        st.error(f"Could not read this file. Check Tesseract, the language pack and, for scanned PDFs, Poppler. {exc}")

if "ocr_text" in st.session_state:
    source = st.session_state.get("ocr_source", "scan")
    st.caption(f"Current source: {source}. Edited text is available in Texts search in this session.")
    st.session_state.setdefault("ocr_editor", st.session_state["ocr_text"])
    text = st.text_area("Extracted text", key="ocr_editor", height=250)
    st.session_state["ocr_text"] = text
    st.session_state["ocr_for_search"] = (source, text)
    if st.button("Summarize"):
        if text.strip():
            with st.spinner("Creating summary with Qwen..."):
                try:
                    st.text(rag.summarize([text]))
                except Exception as exc:
                    st.error(f"Could not run Qwen: {exc}")
        else:
            st.warning("There is no text to summarize.")
