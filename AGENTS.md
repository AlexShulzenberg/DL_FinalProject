# AGENTS.md — AI image assistant (topic_09 final project app)

Guidelines for AI coding agents working in `dlba_f26/topic_09/app/`.

## What this is

Base Streamlit app for the students' CV final project (MiBA course, Topic 9).
It combines course models: BLIP captioning, YOLO detection, CLIP zero-shot,
DeepFace faces, Tesseract OCR. Students fork/extend it — many files are
deliberately unfinished templates.

## Layout

- `app.py` — entrypoint: `st.navigation` / `st.Page` navigation with
  `PAGES` / `SECTIONS` dicts and the sidebar info box. Run with
  `streamlit run app.py --server.port 20000 --browser.gatherUsageStats False`
  from this directory. (`app.py` + `__init__.py`: the package marker keeps
  `from app.config import ...` working despite the `app.py` file name.)
- `config.py` — `SETTINGS`: all paths (`APP_DIR`, `DATA_PATH`, `IMGS_PATH`,
  `DB_PATH`, `LOG_PATH`, `CONFIG_PATH`) resolved from the file location.
- `ui.py` — `load_cfg()` (cached `config.json` reader), `store`
  (`ensure_dirs()`, `log(event)` → `history.log`).
- `views/` — one file per page; registered in `app.py` `PAGES`.
- `config.json` — semantic config only: `classes`, `db_dict`, `th_others`.
  No paths here.
- `requirements.txt` — must stay in sync with the pins in
  `topic_09/topic_09_cvfinalproject.ipynb` (opencv-python<5 before
  ultralytics; tensorflow-cpu/tf-keras==2.21.0, protobuf<8,
  deepface==0.0.95).

## Rules

1. **Do not remove assignment scaffolds.** Comments marked
   `########## YOUR CODE HERE ##########` in `views/classify.py`,
   `views/extract_texts.py`, `views/texts_search.py` are the HOME ASSIGNMENT
   instructions. Keep them verbatim; only fix reported typos.
2. **Template pages are intentionally empty.** `extract_texts.py` and
   `texts_search.py` contain `<YOUR_..._HERE>` placeholders — that is the
   intended state; students implement them.
3. **Paths always come from `config.py` / `ui.py`, never from the CWD** or
   hardcoded absolute paths (the old `imgs_path` in `config.json` pointed to
   a non-existent `dlba` dir and was removed).
4. **Models load through `@st.cache_resource`** (see `load_models()` in
   `views/classify.py`); listings through `@st.cache_data`, invalidated with
   targeted `fn.clear()` calls — never clear all caches at module level.
5. **Logging only via `store.log()`**; never write to `history.log` directly.
6. Do not write into `data/` except through the app flows (uploads,
   classification saves). `data/db/*.jpg` files are the friends DB.
7. YOLO weights (`*.pt`) download into the CWD on first load; never commit
   them, nor `history.log`, `data/`, `__pycache__/` (see `.gitignore`).
8. YOLO versions: recommend the latest **YOLO26** (`yolo26n.pt`,
   `yolo26n-seg.pt` — verified working with `ultralytics` 8.4.229); YOLO11 is
   the fallback. The default in code remains `yolov8n.pt` as the course
   baseline.

## Known issues / troubleshooting

- **Corrupted model cache.** A model may fail to load with
  `OSError: It looks like the config file at '.../models--Salesforce--blip-image-captioning-base/snapshots/.../preprocessor_config.json' is not a valid JSON file.`
  — the Hugging Face cache is incomplete/corrupted. Fix by starting the app
  with a clean model cache, or by removing the broken model folder so it is
  re-downloaded:
  ```bash
  rm -rf /home/jovyan/.cache/huggingface/hub/models--Salesforce--blip-image-captioning-base
  ```
- **Gallery refresh.** `views/gallery.py` caches image listings via
  `@st.cache_data`; users may need to press the **Refresh** button to clear
  `imgs_data` and see newly classified/uploaded images.

## Verification

No lint/test pipeline; verify by running the app:

```bash
streamlit run app.py --server.port 21017 --server.headless true
```

and/or smoke-test a single page with Streamlit `AppTest`
(`streamlit.testing.v1.AppTest.from_file`), pre-inserting the parent of
`app/` into `sys.path`. Model loading in `views/classify.py` is slow on CPU
(~1–2 min); page smoke tests without upload are quick.

## Environment

- Python 3.12, no GPU (`torch.cuda.is_available() == False`).
- No root access: never `sudo`/`apt`; `pip` only.
- Disk quota is limited: BLIP + CLIP caches live in `~/.cache/huggingface`
  (several GB); check `du` before triggering new model downloads.
- Model caches reused across runs: BLIP (`Salesforce/blip-image-captioning-base`),
  CLIP (`openai/clip-vit-base-patch16`) are already in the Hub cache.
