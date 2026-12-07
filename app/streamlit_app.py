import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT = 300

st.set_page_config(page_title="Research Paper Assistant", layout="wide")
st.title("Research Paper Assistant")
st.caption("Answers come only from the indexed papers and always show their sources.")


@st.cache_data(ttl=300)
def load_papers():
    try:
        return requests.get(f"{API_URL}/papers", timeout=10).json()
    except (requests.RequestException, ValueError):
        return []


papers = load_papers()
years = sorted({p["year"] for p in papers if p.get("year")})

with st.sidebar:
    st.header("Filters")
    year_min = year_max = None
    if len(years) > 1:
        low, high = st.slider("Publication year", years[0], years[-1], (years[0], years[-1]))
        year_min = low if low > years[0] else None
        year_max = high if high < years[-1] else None
    titles = {p["title"]: p["id"] for p in papers}
    choice = st.selectbox("Paper", ["All papers"] + sorted(titles))
    paper_id = titles.get(choice)

with st.form("ask_form"):
    question = st.text_area(
        "Your question", height=100, placeholder="e.g. How does L1 regularization select features?"
    )
    submitted = st.form_submit_button("Ask")

if submitted:
    payload = {"question": question, "year_min": year_min, "year_max": year_max, "paper_id": paper_id}
    try:
        with st.spinner("Searching the papers and writing an answer (20-60 s on a CPU)..."):
            response = requests.post(f"{API_URL}/ask", json=payload, timeout=TIMEOUT)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as error:
        st.error(f"Could not get an answer from the API at {API_URL}: {error}")
        st.stop()

    status = result["status"]
    if status == "ok":
        st.markdown(result["text"])
    elif status in ("no_answer", "no_results"):
        st.info(result["text"])
    elif status == "empty_question":
        st.warning(result["text"])
    else:
        st.error(result["text"])

    if result["sources"]:
        st.subheader("Sources")
        for s in result["sources"]:
            label = f"[{s['n']}] {s['title']} (p.{s['page']}, {s['year']})"
            if s["cited"]:
                label += " - cited in the answer"
            with st.expander(label, expanded=s["cited"]):
                st.write(s["snippet"])
    st.caption(f"Answered in {result['latency_s']:.1f} s")