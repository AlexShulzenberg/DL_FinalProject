#!/usr/bin/env python
# coding: utf-8

"""Extract texts (OCR): template page for the final project assignment."""

import os
import io
import pytesseract
import pandas as pd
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
import re

if shutil.which('tesseract') is None:
    windows_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    if os.path.isfile(windows_path):
        pytesseract.pytesseract.tesseract_cmd = windows_path

@st.cache_resource
def load_summarizer():
    from transformers import pipeline
    return pipeline(
        'summarization',
        model='Falconsai/text_summarization'
    )


def summarize_text(text, summarizer):
    tokenizer = summarizer.tokenizer
    limit = tokenizer.model_max_length
    tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    budget = limit - tokenizer.num_special_tokens_to_add(pair=False)
    if len(tokens) <= budget:
        chunks = [text]
    else:
        sentences = re.split(r'(?<=[.!?])\s+', re.sub(r'\s+', ' ', text.strip()))
        chunks = []
        current = ''
        for sentence in sentences:
            candidate = f'{current} {sentence}'.strip()
            if len(tokenizer.encode(candidate, add_special_tokens=True, verbose=False)) <= limit:
                current = candidate
                continue
            if current:
                chunks.append(current)
                current = ''
            sentence_tokens = tokenizer.encode(sentence, add_special_tokens=False, verbose=False)
            while len(sentence_tokens) > budget:
                chunks.append(tokenizer.decode(sentence_tokens[:budget], skip_special_tokens=True))
                sentence_tokens = sentence_tokens[budget:]
            current = tokenizer.decode(sentence_tokens, skip_special_tokens=True)
        if current:
            chunks.append(current)

    summaries = []
    for chunk in chunks:
        token_count = len(tokenizer.encode(chunk, add_special_tokens=False, verbose=False))
        if token_count < 30:
            summaries.append(chunk)
            continue
        max_length = min(130, max(30, int(token_count * 0.45)))
        result = summarizer(
            chunk,
            max_new_tokens=max_length,
            min_new_tokens=min(20, max_length - 1),
            truncation=False,
        )
        summaries.append(result[0]['summary_text'].strip())
    return ' '.join(summaries)


uploaded_file = st.file_uploader(
    'Upload an image or PDF',
    type=['jpg', 'jpeg', 'png', 'pdf']
)

if uploaded_file is not None:
    if st.button('Extract text'):
        with st.spinner('Extracting text...'):
            if uploaded_file.type == 'application/pdf':
                images = convert_from_bytes(uploaded_file.getvalue())
            else:
                images = [Image.open(uploaded_file)]

            text = '\n\n'.join(
                pytesseract.image_to_string(image, lang='eng')
                for image in images
            )

            st.session_state['ocr_text'] = text

if 'ocr_text' in st.session_state:
    text = st.text_area(
        'Extracted text',
        value=st.session_state['ocr_text'],
        height=250
    )

    if st.button('Summarize'):
        if text.strip():
            with st.spinner('Creating summary...'):
                result = summarize_text(text, load_summarizer())
                st.write('#### Summary')
                st.write(result)
        else:
            st.warning('There is no text to summarize.')
