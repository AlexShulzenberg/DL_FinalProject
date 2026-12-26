# AI image assistant — CV final project (Topic 9)

Base Streamlit application for the *Deep Learning for Business Applications*
final project (MiBA course). It combines the models from previous topics:
BLIP image captioning (Topic 6), YOLO object detection (Topic 5), CLIP
zero-shot classification (Topic 6), DeepFace face recognition (Topic 7) and
Tesseract OCR (Topic 8).

## Quick start

```bash
cd dlba_f26/topic_09/app
pip install -r requirements.txt
streamlit run app.py --server.port 20000 --browser.gatherUsageStats False
```

In the JupyterHub environment the app is available at:

```
https://<JUPYTERHUB_HOST_NAME><JUPYTERHUB_SERVICE_PREFIX>proxy/20000/
```

First run downloads model weights (BLIP and CLIP to `~/.cache/huggingface`,
YOLO `*.pt` to the app folder) — keep an eye on your disk quota.

## Application structure

```
app/
├── app.py               # entrypoint: st.navigation / st.Page + sidebar box
├── __init__.py          # makes app/ a regular package (app.config imports)
├── config.py            # SETTINGS: paths resolved from this file, not the CWD
├── ui.py                # load_cfg() (cached config.json) + store (dirs, log)
├── config.json         # classes, category names, threshold
├── requirements.txt
├── data/               # local store (created automatically)
│   ├── db/             # friends' photos (file name = person name)
│   ├── <category>/     # images classified by category
│   └── other/          # uncertain images
├── history.log         # processing events (created automatically)
└── views/              # one file per page
    ├── home.py           # overview and configured categories
    ├── classify.py       # caption + YOLO + zero-shot + faces pipeline
    ├── extract_texts.py  # OCR template (final project task)
    ├── texts_search.py   # text search template (final project task)
    ├── gallery.py        # images grouped by category
    ├── friends.py        # friends database gallery + upload
    └── logs.py           # history.log viewer
```

## Configuration

Edit `config.json`:

- `classes` — prompts for the CLIP zero-shot classifier;
- `db_dict` — mapping class prompt → storage subfolder in `data/`;
- `th_others` — minimum top-class score, below which an image goes to `other`.

Folder paths are derived from the app location (`config.py`), so the app can
be started from any working directory.

## Final project tasks (HOME ASSIGNMENT, Topic 9)

1. Enlarge the number of categories for uploaded image classification
   (`config.json`, then test on the Classify images page).
2. Change YOLO detection to a segmentation model — use a new YOLO version.
   The latest **YOLO26** is available with the installed `ultralytics`
   (`yolo26n.pt` for detection, `yolo26n-seg.pt` for segmentation); YOLO11 is
   a stable fallback. See the scaffold comment in `views/classify.py`.
3. Apply an emotion detector to the faces found (scaffold in
   `views/classify.py`).
4. Implement the OCR page with Tesseract (`views/extract_texts.py`).
5. Add text summarization to the OCR page (`views/extract_texts.py`).

Code marked with `########## YOUR CODE HERE ##########` is the assignment
scaffold — do not remove these comments.

## Troubleshooting

- **Corrupted model cache.** If a model fails to load with an error like
  `OSError: It looks like the config file at '.../models--Salesforce--blip-image-captioning-base/snapshots/.../preprocessor_config.json' is not a valid JSON file.`,
  the Hugging Face cache was downloaded incompletely or corrupted. Remove the
  broken model folder (or start the app with a clean model cache) and reload:
  ```bash
  rm -rf /home/jovyan/.cache/huggingface/hub/models--Salesforce--blip-image-captioning-base
  ```
  The model is downloaded again on the next run.
- **Gallery looks out of date.** On the Gallery page press the **Refresh**
  button (`views/gallery.py`) to clear the cached image listings and update the
  view after new images are classified or uploaded.

## Notes

- Models are loaded once per session via `st.cache_resource` (BLIP, YOLO,
  CLIP, DeepFace). Image listings are cached via `st.cache_data` and
  invalidated with targeted `.clear()` calls.
- All events are appended to `history.log` through `store.log()`
  (`ui.py`), visible on the Logs and stats page.
- Everything is stored in local files under `data/` — no external
  integrations or network services.
