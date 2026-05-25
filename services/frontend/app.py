import os

import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000")
QDRANT_URL = "http://qdrant:6333"

st.set_page_config(page_title="Books RAG", page_icon="📚", layout="wide")
st.title("📚 MLOps Books RAG")

tab_chat, tab_search, tab_status = st.tabs(["💬 Chat", "🔍 Search", "⚙️ Status"])


with tab_chat:
    st.caption("Ask questions about the indexed books. The LLM answers strictly from retrieved excerpts.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    col_l, col_r = st.columns([3, 1])
    with col_r:
        top_k = st.slider("top-k", 1, 10, 5, key="chat_top_k")
        if st.button("🗑️ Clear chat"):
            st.session_state.messages = []
            st.rerun()

    with col_l:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander(f"Sources ({len(msg['sources'])})"):
                        for s in msg["sources"]:
                            st.caption(
                                f"📖 **{s['title']}** by {s['author']} "
                                f"— chunk #{s['chunk_idx']}, score = {s['score']:.3f}"
                            )
                if msg.get("metrics"):
                    m = msg["metrics"]
                    st.caption(
                        f"⏱ retrieval {m['retrieval_ms']:.0f} ms · "
                        f"LLM {m['llm_ms']:.0f} ms · total {m['total_ms']:.0f} ms"
                    )

        if prompt := st.chat_input("e.g. What does Mr Darcy think of Elizabeth at the ball?"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching and generating..."):
                    try:
                        r = httpx.post(
                            f"{BACKEND_URL}/chat",
                            json={"query": prompt, "top_k": top_k},
                            timeout=300.0,
                        )
                        if r.status_code == 200:
                            data = r.json()
                            st.markdown(data["answer"])
                            with st.expander(f"Sources ({len(data['sources'])})"):
                                for s in data["sources"]:
                                    st.caption(
                                        f"📖 **{s['title']}** by {s['author']} "
                                        f"— chunk #{s['chunk_idx']}, score = {s['score']:.3f}"
                                    )
                            m = data["metrics"]
                            st.caption(
                                f"⏱ retrieval {m['retrieval_ms']:.0f} ms · "
                                f"LLM {m['llm_ms']:.0f} ms · total {m['total_ms']:.0f} ms"
                            )
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": data["answer"],
                                "sources": data["sources"],
                                "metrics": m,
                            })
                        else:
                            err = r.json().get("detail", r.text)
                            st.error(f"Backend error {r.status_code}: {err}")
                    except Exception as e:
                        st.error(f"Request failed: {e}")

with tab_search:
    st.caption("Semantic retrieval over the Qdrant index — without the LLM. Useful for inspecting what the retriever finds.")

    q = st.text_input("Query", placeholder="e.g. monster confronts creator")
    top_k_search = st.slider("top-k", 1, 20, 5, key="search_top_k")

    if st.button("Search", type="primary") and q.strip():
        try:
            r = httpx.post(
                f"{BACKEND_URL}/search",
                json={"query": q, "top_k": top_k_search},
                timeout=30.0,
            )
            if r.status_code == 200:
                hits = r.json()["hits"]
                if not hits:
                    st.info("No hits.")
                for h in hits:
                    with st.expander(
                        f"📖 {h['title']} — chunk #{h['chunk_idx']} (score = {h['score']:.3f})"
                    ):
                        st.caption(f"by {h['author']} · book_id={h['book_id']}")
                        st.write(h["text"])
            else:
                st.error(f"Backend error {r.status_code}: {r.text}")
        except Exception as e:
            st.error(f"Request failed: {e}")


with tab_status:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Service status")
        if st.button("🔄 Refresh", key="refresh_status"):
            st.rerun()
        try:
            r = httpx.get(f"{BACKEND_URL}/health/services", timeout=10.0)
            data = r.json()
            overall = data.get("overall", "unknown")
            if overall == "ok":
                st.success("All services OK")
            else:
                st.warning(f"Status: {overall}")
            for svc, info in data.get("services", {}).items():
                icon = "✅" if info.get("status") == "ok" else "❌"
                with st.expander(f"{icon} {svc}", expanded=(info.get("status") != "ok")):
                    st.json(info)
        except Exception as e:
            st.error(f"Backend unreachable: {e}")

    with col2:
        st.subheader("Index status (Qdrant)")
        try:
            r = httpx.get(f"{QDRANT_URL}/collections/book_chunks", timeout=5.0)
            if r.status_code == 200:
                info = r.json()["result"]
                points = info.get("points_count", 0)
                indexed = info.get("indexed_vectors_count", 0)
                status = info.get("status", "unknown")
                c1, c2, c3 = st.columns(3)
                c1.metric("Points", f"{points:,}")
                c2.metric("Indexed", f"{indexed:,}")
                c3.metric("Status", status)
                with st.expander("Raw"):
                    st.json(info)
            elif r.status_code == 404:
                st.info("Collection не создана. Запусти `make ingest-quick`.")
            else:
                st.warning(f"Qdrant returned {r.status_code}")
        except Exception as e:
            st.error(f"Qdrant unreachable: {e}")

    st.divider()
    st.markdown("""
    **Web UIs:**
    - [Backend Swagger](http://localhost:8000/docs)
    - [MinIO Console](http://localhost:9001) (`minioadmin` / `minioadmin`)
    - [Qdrant Dashboard](http://localhost:6333/dashboard)
    - [MLflow](http://localhost:5001)
    """)
