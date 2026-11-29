"""Streamlit front end for the Agri RAG API.

Run:  streamlit run app\\streamlit_app.py
"""
import os

import requests
import streamlit as st

DEFAULT_API = os.environ.get("AGRI_API", "http://localhost:8000")

st.set_page_config(page_title="Agri RAG", layout="centered")
st.title("Tamil Nadu Agriculture Q&A")
st.caption(
    "Answers come only from official TNAU and Tamil Nadu government documents. "
    "This is a research project: check the cited page and consult your local "
    "agriculture officer before making crop decisions."
)

with st.sidebar:
    mode = st.radio("Mode", ["Find pages (fast)", "Write an answer (slow, local 3B model)"])
    k = st.slider("Passages", 3, 8, 5)
    api = st.text_input("API URL", DEFAULT_API)
    st.markdown(
        "Page numbers are **PDF pages**. They can differ from the printed page "
        "number (for example PDF page 77 is printed page 65)."
    )
    st.markdown(
        "**Find pages** always returns the closest pages, even for questions "
        "the documents cannot answer. **Write an answer** can reply "
        "\"Answer not found\"."
    )

question = st.text_input("Your question", placeholder="How is blast disease controlled in paddy?")


def render_sources(sources, cited=()):
    cited_keys = {(c["doc"], c["page"]) for c in cited}
    for i, s in enumerate(sources, start=1):
        tag = "cited | " if (s["doc"], s["page"]) in cited_keys else ""
        with st.expander(f"[{i}] {tag}{s['title']} ({s['year']}), PDF page {s['page']}"):
            st.write(s["snippet"] + " ...")


if st.button("Ask", type="primary") and question.strip():
    slow = mode.startswith("Write")
    endpoint = "/ask" if slow else "/search"
    wait = "Reading the documents and writing an answer (about 2 minutes)..." if slow else "Searching..."
    try:
        with st.spinner(wait):
            resp = requests.post(
                api.rstrip("/") + endpoint,
                json={"question": question.strip(), "k": k},
                timeout=900,
            )
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API. Start it with: uvicorn src.api:app --port 8000")
        st.stop()
    except requests.exceptions.HTTPError:
        detail = resp.json().get("detail", resp.text) if resp.content else resp.status_code
        st.error(f"API error: {detail}")
        st.stop()

    if slow:
        if data["refused"]:
            st.warning("Answer not found in the documents.")
        else:
            st.success(data["answer"])
            if not data["cited"]:
                st.info("The model did not cite a passage. Check the sources below.")
        st.caption(f"{data['seconds']} s")
        st.subheader("Sources")
        render_sources(data["sources"], data["cited"])
    else:
        st.caption(f"{data['seconds']} s")
        st.subheader("Most relevant pages (most relevant first)")
        render_sources(data["sources"])