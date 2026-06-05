import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/query"

st.set_page_config(
    page_title="University Regulations QnA",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 University Regulations Assistant")
st.caption("Ask questions about IIT Kharagpur regulations.")

CATEGORIES = ["UG", "PG", "PhD", "M.Tech", "MBA", "Other"]

if "category" not in st.session_state:
    st.session_state.category = None

if "messages" not in st.session_state:
    st.session_state.messages = []

MAX_CHAT_MEMORY = 6

# ─── Category Selection ──────────────────────────────────────────────────────

if st.session_state.category is None:

    st.subheader("Which program are you asking about?")

    cols = st.columns(len(CATEGORIES))

    for i, cat in enumerate(CATEGORIES):

        if cols[i].button(cat, use_container_width=True):

            st.session_state.category = cat
            st.rerun()

    st.stop()

# ─── Header ──────────────────────────────────────────────────────────────────

col1, col2 = st.columns([4, 1])

with col1:

    st.markdown(
        f"**Program:** `{st.session_state.category}`"
    )

with col2:

    if st.button("Switch Program"):

        st.session_state.category = None
        st.session_state.messages = []

        st.rerun()

st.divider()

# ─── Render Chat History ─────────────────────────────────────────────────────

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.markdown(msg["content"])

        if (
            msg["role"] == "assistant"
            and msg.get("sources")
        ):

            with st.expander(
                f"📚 Sources used ({len(msg['sources'])})"
            ):

                for i, src in enumerate(msg["sources"], 1):

                    st.markdown(
                        f"**{i}. {src['collection']}**"
                    )

                    st.caption(
                        src["text"][:300] + "..."
                        if len(src["text"]) > 300
                        else src["text"]
                    )

# ─── Chat Input ──────────────────────────────────────────────────────────────

if question := st.chat_input(
    f"Ask about {st.session_state.category} regulations..."
):

    # Prepare history BEFORE adding current question
    history = st.session_state.messages[-6:]

    # Show user message
    with st.chat_message("user"):
        st.markdown(question)

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner(
            f"Searching {st.session_state.category} regulations..."
        ):

            try:

                response = requests.post(
                    API_URL,
                    json={
                        "degree": st.session_state.category,
                        "question": question,
                        "history": history
                    },
                    timeout=120
                )

                data = response.json()

                if response.status_code != 200:

                    answer = data.get(
                        "detail",
                        "Something went wrong."
                    )

                    sources = []

                else:

                    answer = data["answer"]
                    sources = data["sources"]

            except Exception as e:

                answer = f"Backend connection error: {e}"
                sources = []

        st.markdown(answer)

        if sources:

            with st.expander(
                f"📚 Sources used ({len(sources)})"
            ):

                for i, src in enumerate(sources, 1):

                    st.markdown(
                        f"**{i}. {src['collection']}**"
                    )

                    st.caption(
                        src["text"][:300] + "..."
                        if len(src["text"]) > 300
                        else src["text"]
                    )

    # Store assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

    # Trim memory
    st.session_state.messages = (
        st.session_state.messages[-MAX_CHAT_MEMORY:]
    )


# import streamlit as st
# from graph import ask, find_matching_collections

# st.set_page_config(page_title="University Regulations QnA", page_icon="🎓", layout="centered")

# st.title("🎓 University Regulations Assistant")
# st.caption("Select your program and ask anything about the regulations.")

# # ─── Category selection (persists across turns) ───────────────────────────────

# CATEGORIES = ["UG", "PG", "PhD", "M.Tech", "Other"]

# if "category" not in st.session_state:
#     st.session_state.category = None

# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # Show category picker if not yet selected
# if st.session_state.category is None:
#     st.subheader("Which program are you asking about?")
#     cols = st.columns(len(CATEGORIES))
#     for i, cat in enumerate(CATEGORIES):
#         if cols[i].button(cat, use_container_width=True):
#             # Check if there are any matching collections
#             matched = find_matching_collections(cat)
#             if not matched and cat != "Other":
#                 st.warning(
#                     f"No documents found for **{cat}**. "
#                     "Please ingest the relevant PDFs first using `ingest.py`."
#                 )
#             else:
#                 st.session_state.category = cat
#                 st.rerun()
#     st.stop()

# # ─── Chat interface ───────────────────────────────────────────────────────────

# # Header with active category + option to switch
# col1, col2 = st.columns([4, 1])
# with col1:
#     matched_cols = find_matching_collections(st.session_state.category)
#     st.markdown(
#         f"**Program:** `{st.session_state.category}` &nbsp;|&nbsp; "
#         f"**Sources:** {len(matched_cols)} collection(s) loaded"
#     )
# with col2:
#     if st.button("Switch program"):
#         st.session_state.category = None
#         st.session_state.messages = []
#         st.rerun()

# st.divider()

# # Render chat history
# for msg in st.session_state.messages:
#     with st.chat_message(msg["role"]):
#         st.markdown(msg["content"])
#         # Show sources for assistant messages if present
#         if msg["role"] == "assistant" and msg.get("sources"):
#             with st.expander(f"📚 Sources used ({len(msg['sources'])})"):
#                 for i, src in enumerate(msg["sources"], 1):
#                     st.markdown(
#                         f"**{i}. {src['collection']}** &nbsp; "
#                         f"_(date: {src['date']}, weight: {src['weight']:.2f}, "
#                         f"score: {src['weighted_score']:.3f})_"
#                     )
#                     st.caption(src["text"][:300] + "..." if len(src["text"]) > 300 else src["text"])

# # Chat input
# if question := st.chat_input(f"Ask about {st.session_state.category} regulations..."):
#     # Show user message
#     st.session_state.messages.append({"role": "user", "content": question})
#     with st.chat_message("user"):
#         st.markdown(question)

#     # Get answer
#     with st.chat_message("assistant"):
#         with st.spinner(f"Searching {st.session_state.category} regulations..."):
#             answer, sources = ask(st.session_state.category, question)
#         st.markdown(answer)
#         if sources:
#             with st.expander(f"📚 Sources used ({len(sources)})"):
#                 for i, src in enumerate(sources, 1):
#                     st.markdown(
#                         f"**{i}. {src['collection']}** &nbsp; "
#                         f"_(date: {src['date']}, weight: {src['weight']:.2f}, "
#                         f"score: {src['weighted_score']:.3f})_"
#                     )
#                     st.caption(src["text"][:300] + "..." if len(src["text"]) > 300 else src["text"])

#     st.session_state.messages.append({
#         "role"   : "assistant",
#         "content": answer,
#         "sources": sources,
#     })