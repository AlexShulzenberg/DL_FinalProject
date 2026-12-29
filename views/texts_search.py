#!/usr/bin/env python
# coding: utf-8

"""Search documents and saved chats."""

import json
import streamlit as st

####################################
# ######### YOUR CODE HERE ##########
# ###################################
#
# Wait until NLP part is finished.
#
# ###################################

# page headers and info text
st.set_page_config(
    page_title='Texts search',
    page_icon=':microscope:'
)
st.header('Stellaris assistant', divider='rainbow')

st.markdown(
    f"""
    Ask about selected documents or start with a chat tag to search only its messages.
    """
)


####################################
# ######### YOUR CODE HERE ##########
# ###################################
#
# Wait until NLP part is finished.
#
# ###################################

from app import rag
from app import chat_store as history

history.initialize()
chats = history.chats()
state = st.session_state
active = next((c for c in chats if c["id"] == state.get("active_chat")), chats[0])
chat_id = state.active_chat = active["id"]
show_history = state.setdefault("history_open", True)


def switch(chat):
    state.active_chat = chat
    st.rerun()


def edit_title(current=None):
    with st.form(f"title_{current}", clear_on_submit=True):
        title = st.text_input("Chat name", max_chars=60,
                              value=active["title"] if current else "")
        if st.form_submit_button("Rename" if current else "Create chat", type="primary"):
            try:
                switch(history.save_title(title, current))
            except ValueError as exc:
                st.warning(str(exc))


with st.expander("Documents and search settings"):
    uploads = st.file_uploader("Add documents for this session", type=list(rag.TYPES),
                               accept_multiple_files=True)
    extra = [(f"Upload {i} - {f.name}", f.getvalue()) for i, f in enumerate(uploads, 1)]
    scan, text = state.get("ocr_for_search", ("", ""))
    if text.strip() and st.checkbox(f"Include OCR text from {scan}", value=True):
        extra.append((f"OCR - {scan}.txt", text.encode()))
    st.button("Refresh folder", help=str(rag.ROOT))
    docs, errors = rag.documents(extra)
    for error in errors:
        st.warning(error)
    selected = st.multiselect("Search in", list(docs), default=list(docs))
    left, right = st.columns(2)
    k = left.slider("Maximum passages", 1, 10, 4, help="The answer can cite fewer passages. Select documents above to restrict the search.")
    size = left.slider("Chunk size (words)", 25, 200, 120, 5)
    weight = right.slider("Semantic weight (remaining weight goes to TF-IDF)", 0., 1., .65, .05)
    minimum = right.slider("Minimum similarity", 0., 1., .10, .01)
    selected_docs = {name: docs[name] for name in selected}
    overlap = history.overlap_for(size)
    count = len(rag.split_docs(selected_docs, size, overlap))
    st.caption(f"{len(selected)} documents | {count} passages | {overlap} words of overlap")
    st.caption("Tagged questions use only the named chat, even if documents are selected.")

search_tab, summary_tab = st.tabs(["Chat", "Summarization"])
with search_tab:
    main, panel = st.columns([3, 1]) if show_history else (st.container(), None)
    if panel:
        with panel, st.container(border=True):
            st.subheader("History")
            with st.popover("New chat", icon=":material/add:", width="stretch"):
                edit_title()
            with st.popover("Rename or delete", icon=":material/settings:", width="stretch"):
                edit_title(chat_id)
                st.divider()
                st.text(f'Delete "{active["title"]}" and all its messages?')
                if st.button("Delete this chat", key=f"delete_chat_{chat_id}"):
                    history.remove(chat_id)
                    switch(None)
            term = st.text_input("Find a chat", placeholder="Filter by name",
                                 label_visibility="collapsed")
            with st.container(height=280, border=False):
                for chat in chats:
                    if term.casefold() not in chat["slug"]:
                        continue
                    if st.button(history.tag(chat["title"]), key=f'open_{chat["id"]}',
                                 width="stretch", type="primary" if chat["id"] == chat_id else "secondary",
                                 help=f'{chat["total"]} messages'):
                        switch(chat["id"])
            st.caption("Local history is shared by everyone with access to this app.")

    with main:
        heading, toggle = st.columns([3, 1])
        heading.subheader(active["title"])
        if toggle.button("Hide history" if panel else "History", icon=":material/history:",
                         width="stretch"):
            state.history_open = not show_history
            st.rerun()
        rows = history.messages(chat_id)
        feed = st.container(height=450, border=True)
        with feed:
            if not rows:
                st.markdown("**What would you like to find?**")
                st.caption('Try “What are Astral Rifts?” or search a single chat with a tag.')
                st.code(f'{history.tag(active["title"])} What did we discuss?', language=None)
            for msg in rows:
                with st.chat_message(msg["role"]):
                    body, controls = st.columns([9, 1])
                    hits = json.loads(msg["evidence"])
                    message, cited, other = history.grouped_sources(msg["body"], hits, compact=True)
                    body.text(message)
                    if controls.button("", icon=":material/delete:", help="Delete message",
                                       key=f'delete_{msg["id"]}'):
                        history.remove(chat_id, msg["id"])
                        st.rerun()
                    groups = [("Cited passages", cited, 1),
                              ("Other matches" if cited else "Search results", other, len(cited) + 1)]
                    for title, items, start in groups:
                        if not items:
                            continue
                        with st.expander(f"{title} ({len(items)})", expanded=msg["kind"] == "results"):
                            for rank, (chunk, score, dense, lex) in enumerate(items, start):
                                source, page, number, snippet = chunk[:4]
                                location = f" | p. {page}" if snippet else ""
                                st.text(f"[{rank}] {source}{location} | passage {number}")
                                st.caption(f"Score {score:.3f} · E5 {dense:.3f} · TF-IDF {lex:.3f}")
                                st.text(history.preview(chunk))
        search_only = st.toggle("Search only", help="Show matching passages without running Qwen.")
        prompt = st.chat_input('Ask a question or type @"Chat name" and your question',
                               max_chars=1000, key=f"ask_{chat_id}")
        if prompt:
            with feed.chat_message("user"):
                st.text(prompt)
            with st.spinner("Searching messages or documents..." if search_only else "Preparing answer..."):
                history.respond(chat_id, prompt, selected_docs, k, weight, size, minimum, search_only)
            st.rerun()

with summary_tab:
    if selected:
        name = st.selectbox("Document to summarize", selected)
        mode = st.radio("Summary model", ["Qwen (multilingual)", "Falconsai (English)"], horizontal=True)
        if st.button("Summarize document"):
            with st.spinner("Summarizing the document in sections..."):
                try:
                    summarize = rag.english_summary if mode.startswith("Falconsai") else rag.summarize
                    st.text(summarize(docs[name]))
                except Exception as exc:
                    st.error(f"Could not run the model. Check Hugging Face access and memory. {exc}")
    else:
        st.info("Select a document in search settings.")
