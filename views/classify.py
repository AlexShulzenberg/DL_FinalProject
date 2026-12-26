#!/usr/bin/env python
# coding: utf-8

"""Classify images: caption, object detection, zero-shot categories, faces."""

import io
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    pipeline,
)
from ultralytics import YOLO

# environment workaround (see Topic 7): prime OpenCV's cascade detector
# BEFORE TensorFlow is imported by DeepFace, otherwise the detector may
# crash (segfault) later
_prime = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
_prime.detectMultiScale(np.zeros((64, 64), dtype=np.uint8), 1.1, 10)

from deepface import DeepFace

from app.ui import load_cfg, store

# page headers and info text
st.set_page_config(
    page_title='Classify images',
    page_icon=':bar_chart:'
)
st.header('AI-assistant for your images', divider='rainbow')
st.markdown(
    """
    You can upload your image here and it will be
    classified by predefined classes and saved to
    gallery.
    The assistant can also give a caption to the image
    and find your friends at the photo.
    """
)
st.divider()

####################################
########## YOUR CODE HERE ##########
####################################
# Experiment with new version YOLO
# models and try segmentation model
# as an alternative:
# https://docs.ultralytics.com/tasks/segment/
# NOTE: the latest YOLO26 is available
# (detection: `yolo26n.pt`, segmentation:
# `yolo26n-seg.pt`); YOLO11 is a stable
# fallback.
#
# Your code may look like this:
#MODEL_SEG_NAME = '<YOUR_VERSION_YOLO>'
#MODEL_SEG = YOLO(MODEL_SEG_NAME)
####################################

MODEL_CAP_NAME = 'Salesforce/blip-image-captioning-base'
MODEL_DET_NAME = 'yolo26n-seg.pt'
MODEL_ZERO_NAME = 'openai/clip-vit-base-patch16'


@st.cache_resource(show_spinner=False)
def load_models():
    """
    Load all CV models once; Streamlit keeps them between reruns.

    """
    with st.spinner('Please wait, application is initializing...'):
        # caption model
        processor_cap = BlipProcessor.from_pretrained(MODEL_CAP_NAME)
        model_cap = BlipForConditionalGeneration.from_pretrained(MODEL_CAP_NAME)
        # detection objects model
        model_det = YOLO(MODEL_DET_NAME)
        # classification model
        classifier_zero = pipeline(
            'zero-shot-image-classification', model=MODEL_ZERO_NAME
        )
    return processor_cap, model_cap, model_det, classifier_zero


####################################
########## YOUR CODE HERE ##########
####################################
# You may want to change the list of
# classes so you will have to edit
# `config.json` file and update it
# with new data.
# You do not have to change the code
# below but think of naming classes
# and categories for zero-shot classifier
# to work correctly.
# You will have to test your new classes
# with the new images uploading
####################################
APP_CONFIG = load_cfg()
CLASSES = APP_CONFIG['classes']
DB_DICT = APP_CONFIG['db_dict']
TH_OTHERS = APP_CONFIG['th_others']
IMGS_PATH = str(store.imgs_path)
for k, v in DB_DICT.items():
    imgs_path = f'{IMGS_PATH}/{v.strip()}'
    if not os.path.exists(imgs_path):
        os.makedirs(imgs_path)
imgs_path = f'{IMGS_PATH}/other'
if not os.path.exists(imgs_path):
    os.makedirs(imgs_path)

# faces detection and recognition config
DEEPFACE_MODELS = [
    'VGG-Face',
    'Facenet',
    'Facenet512',
    'OpenFace',
    'DeepFace',
    'DeepID',
    'ArcFace',
    'Dlib',
    'SFace',
    'GhostFaceNet'
]
DB_PATH = str(store.db_path)

PROCESSOR_CAP, MODEL_CAP, MODEL_DET, CLASSIFIER_ZERO = load_models()


def img_caption(model, processor, img, text=None):
    """
    Uses BLIP model to caption image.

    """
    res = None
    if text:
        # conditional image captioning
        inputs = processor(img, text, return_tensors='pt')
    else:
        # unconditional image captioning
        inputs = processor(img, return_tensors='pt')
    out = model.generate(**inputs)
    res = processor.decode(out[0], skip_special_tokens=True)
    return res


def img_detect(model, img):
    """
    Run YOLO inference on an image.

    """
    result = model(img)[0]
    boxes = result.boxes  # boxes object for bounding box outputs
    names = model.names
    objs = []
    for c, p in zip(boxes.cls, boxes.conf):
        objs.append({names[int(c)]: p.item()})
    img_rgb = img.copy()
    if result.masks is not None:
        draw = ImageDraw.Draw(img_rgb, 'RGBA')
        colors = [(33, 200, 190), (255, 166, 57), (126, 149, 255), (236, 100, 160)]
        for i, mask in enumerate(result.masks.xy):
            if len(mask) >= 3:
                color = colors[i % len(colors)]
                draw.polygon(mask.flatten().tolist(), fill=color + (34,),
                             outline=color + (210,), width=max(2, img.width // 400))
    else:
        img_rgb = Image.fromarray(result.plot()[..., ::-1])
    labels = [(names[int(c)], float(p), tuple(map(int, box)))
              for c, p, box in zip(boxes.cls, boxes.conf, boxes.xyxy)]
    return objs, img_rgb, labels


def draw_object_labels(image, labels):
    draw = ImageDraw.Draw(image)
    size = max(12, image.width // 45)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        font = ImageFont.load_default(size=size)
    for label, confidence, (x1, y1, x2, y2) in labels:
        text = f'{label} {confidence:.2f}'
        bounds = draw.textbbox((0, 0), text, font=font)
        width, height = bounds[2] + 8, bounds[3] + 8
        x = max(0, min(x1, image.width - width))
        y = max(0, min(y2 - height, image.height - height))
        draw.rectangle((x, y, x + width, y + height), fill='#243746')
        draw.text((x + 4, y + 2), text, font=font, fill='white')


def zeroshot(classifier, classes, img):
    scores = classifier(
        img,
        candidate_labels=classes
    )
    return scores


def expression_label(bgr, box, face):
    x, y, w, h = box
    crop = bgr[y:y+h, x:x+w]
    samples = [face['emotion']]
    for view in (crop, cv2.flip(crop, 1)):
        scores = DeepFace.analyze(view, actions=['emotion'], detector_backend='skip',
                                  silent=True)[0]['emotion']
        samples.append(scores)
    means = {k: np.mean([s[k] for s in samples]) for k in samples[0]}
    first = max(means, key=means.get)
    return f'{first.capitalize()} {means[first]:.0f}%'


def draw_face(image, box, name, emotion):
    x, y, w, h = box
    draw = ImageDraw.Draw(image)
    size = max(12, image.width // 36)
    for font_name in ('DejaVuSans.ttf', 'arial.ttf'):
        try:
            font = ImageFont.truetype(font_name, size)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default(size=size)

    pad = max(3, size // 4)
    label = f'{name}\n{emotion}'
    bounds = draw.multiline_textbbox((0, 0), label, font=font)
    width = bounds[2] + 2 * pad
    height = bounds[3] + 2 * pad
    left = max(0, min(x, image.width - width))
    top = y - height
    if top < 0:
        top = max(0, min(y + h, image.height - height))
    draw.rectangle((x, y, x + w, y + h), outline='#62f5d3', width=max(2, pad // 2))
    draw.rectangle((left, top, left + width, top + height), fill='#102534')
    draw.multiline_text((left + pad, top + pad), label, font=font, fill='white')


st.write('#### Upload your image')
uploaded_file = st.file_uploader('Select an image file (JPEG format)')
if uploaded_file is not None:
    file_name = uploaded_file.name
    if '.jpg' in file_name:
        # input text for conditional image captioning
        text = st.text_input(
            'Input text for conditional image captioning (if needed)',
            ''
        )
        with st.spinner('Please wait...'):
            bytes_data = uploaded_file.read()
            img = Image.open(io.BytesIO(bytes_data)).convert('RGB')
            original, detection = st.columns(2)
            original.markdown('##### Original')
            original.image(img, width='stretch')
            detection.markdown('##### Segmentation')
            preview = detection.empty()

            # image caption model for uploaded image
            caption = img_caption(
                model=MODEL_CAP,
                processor=PROCESSOR_CAP,
                img=img,
                text=text
            )
            original.caption(caption)
            store.log(f'file "{file_name}" got caption "{caption}"')

            # object detection model for uploaded image
            objs, img_det, object_labels = img_detect(
                model=MODEL_DET,
                img=img
            )
            preview.image(img_det, width='stretch')
            counts = Counter(label for obj in objs for label in obj)
            objs = ', '.join(f'{label} ({count})' for label, count in counts.items())
            detection.markdown(f"**Objects:** {objs or 'None'}")
            store.log(f'file "{file_name}" objects detected "{objs}"')

            # classifying image with zero-shot model
            scores = zeroshot(
                classifier=CLASSIFIER_ZERO,
                classes=CLASSES,
                img=img
            )
            max_score = sorted(scores, key=lambda x: x['score'])[-1]
            if max_score['score'] >= TH_OTHERS:
                category = max_score['label']
                save_path = DB_DICT[category]
            else:
                category = 'a photo of unknown stuff'
                save_path = 'other'
            img.save(f'{IMGS_PATH}/{save_path}/{file_name}')
            best = DB_DICT[max_score['label']]
            score = max_score['score']
            if save_path == 'other':
                detection.write(f'**Category:** other (best match: {best}, {score:.1%})')
            else:
                detection.write(f'**Category:** {save_path} ({score:.1%})')
            store.log(
                f'file "{file_name}" saved as "{save_path}" category "{category}"'
            )

            # plot a diagram with scores and scores output
            df = pd.DataFrame(scores)
            df['label'] = df['label'].map(DB_DICT)
            st.markdown('##### Classification scores')
            st.bar_chart(df.set_index('label'), height=220)

            ####################################
            ########## YOUR CODE HERE ##########
            ####################################
            # Your goal is to implement emotion
            # recognition for the faces found.
            #
            # Use DeepFace framework as we did
            # in the previous classes. Print out
            # the emotion for the people found
            # at the image.
            #
            # Your code may look like this:
            #results = DeepFace.analyze(<YOUR_IMG>)
            #for i, res in enumerate(results):
            #    emotion = res['dominant_emotion']
            ####################################
            bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            faces = DeepFace.analyze(
                img_path=bgr, actions=['emotion'], enforce_detection=False, silent=True
            )
            faces = [face for face in faces if face['face_confidence'] > 0]
            verifier = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
            )
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            verified = verifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                minSize=(20, 20))

            def confirmed(face):
                a = face['region']
                x, y, w, h = (a[k] for k in ('x', 'y', 'w', 'h'))
                for vx, vy, vw, vh in verified:
                    intersection = max(0, min(x+w, vx+vw)-max(x, vx)) * max(0, min(y+h, vy+vh)-max(y, vy))
                    union = w*h + vw*vh - intersection
                    if union and intersection / union >= 0.4:
                        return True
                return False

            faces = [face for face in faces if confirmed(face)]
            person_boxes = [box for label, confidence, box in object_labels
                            if label == 'person' and confidence >= 0.4]
            if person_boxes:
                def near_head(face):
                    area = face['region']
                    cx = area['x'] + area['w'] / 2
                    cy = area['y'] + area['h'] / 2
                    return any(x1 <= cx <= x2 and y1 <= cy <= y1 + 0.75 * (y2 - y1)
                               for x1, y1, x2, y2 in person_boxes)
                faces = [face for face in faces if near_head(face)]
            rotated_faces = []
            if person_boxes:
                # Confirm tilted faces at two rotation angles before using them.
                detector = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                )
                height, width = bgr.shape[:2]
                candidates = []
                for angle in (-30, -20, 20, 30):
                    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
                    rotated = cv2.warpAffine(bgr, matrix, (width, height))
                    found = detector.detectMultiScale(
                        cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY), 1.1, 5,
                        minSize=(40, 40)
                    )
                    inverse = cv2.invertAffineTransform(matrix)
                    for x, y, w, h in found:
                        cx, cy = inverse @ np.array([x + w / 2, y + h / 2, 1])
                        region = {'x': max(0, int(cx - w / 2)),
                                  'y': max(0, int(cy - h / 2)),
                                  'w': min(int(w), width), 'h': min(int(h), height)}
                        if near_head({'region': region}):
                            candidates.append((angle, cx, cy, w, region, rotated[y:y+h, x:x+w]))
                for index, (angle, cx, cy, w, region, crop) in enumerate(candidates):
                    if not any(other_angle != angle and abs(cx - ox) < w * .45 and abs(cy - oy) < w * .45
                               for j, (other_angle, ox, oy, _, _, _) in enumerate(candidates) if j != index):
                        continue
                    if any(abs(cx - (f['region']['x'] + f['region']['w'] / 2)) < w * .6
                           and abs(cy - (f['region']['y'] + f['region']['h'] / 2)) < w * .6
                           for f in faces):
                        continue
                    result = DeepFace.analyze(
                        crop, actions=['emotion'], detector_backend='skip', silent=True
                    )[0]
                    result['region'] = region
                    faces.append(result)
                    rotated_faces.append((region, crop))
            names = {}
            coords = ('x', 'y', 'w', 'h')
            if faces and any(p.suffix.lower() == '.jpg' for p in Path(DB_PATH).iterdir()):
                results = DeepFace.find(
                    img_path=bgr, db_path=DB_PATH, model_name=DEEPFACE_MODELS[0],
                    distance_metric='cosine', threshold=0.6,
                    enforce_detection=False, silent=True
                )
                for result in results:
                    if not result.empty:
                        match = result.iloc[0]
                        box = tuple(int(match['source_' + k]) for k in coords)
                        names[box] = Path(match['identity']).stem.split('__')[0]
                for region, crop in rotated_faces:
                    result = DeepFace.find(
                        img_path=crop, db_path=DB_PATH, model_name=DEEPFACE_MODELS[0],
                        detector_backend='skip', distance_metric='cosine', threshold=0.6,
                        silent=True
                    )
                    if result and not result[0].empty:
                        names[tuple(region[k] for k in coords)] = Path(result[0].iloc[0]['identity']).stem.split('__')[0]

            for face in faces:
                box = tuple(int(face['region'][k]) for k in coords)
                x, y, w, h = box
                img_det.paste(img.crop((x, y, x + w, y + h)), (x, y))
            draw_object_labels(img_det, object_labels)
            for face in faces:
                box = tuple(int(face['region'][k]) for k in coords)
                draw_face(img_det, box, names.get(box, 'Unknown'), expression_label(bgr, box, face))
            preview.image(img_det, width='stretch')
            store.log(f'file "{file_name}" ' + (', '.join(names.values()) or 'no known faces found'))
    else:
        st.error('Please upload a .jpg file.')
