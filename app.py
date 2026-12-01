import os
import re
import sys
from pathlib import Path

# Limit numerical library threads to avoid memory issues on Windows
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import streamlit as st
from dotenv import load_dotenv
from google import genai

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.retrieve import SemanticRetriever
from scripts.ask_tutor import (
    FALLBACK_MESSAGE,
    generate_answer,
    has_sufficient_context,
)
from scripts.process_subject import process_subject

from app.storage import ChatStorage
from app.subject_manager import SubjectManager

load_dotenv(PROJECT_ROOT / ".env")
API_KEY = os.getenv("GEMINI_API_KEY")

MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# --------------------------------------------------
# STREAMLIT PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Domain-Specific RAG Chatbot | Course Notes & Textbooks",
    page_icon="📚",
    layout="wide"
)

# --------------------------------------------------
# INITIALIZE RESOURCES
# --------------------------------------------------

@st.cache_resource
def load_retriever():
    return SemanticRetriever()


@st.cache_resource
def load_gemini():
    if not API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing in your .env file."
        )

    return genai.Client(api_key=API_KEY)


@st.cache_resource
def load_storage():
    return ChatStorage()


@st.cache_resource
def load_subject_manager():
    return SubjectManager()


storage = load_storage()
subject_manager = load_subject_manager()

# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------

if "subject_selector" not in st.session_state:
    st.session_state.subject_selector = "Software Engineering"

if "active_subject" not in st.session_state:
    st.session_state.active_subject = st.session_state.subject_selector

if "current_conversation_id" not in st.session_state:
    st.session_state.current_conversation_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "subject_notice" not in st.session_state:
    st.session_state.subject_notice = None

if "subject_to_select" in st.session_state:
    st.session_state.subject_selector = (
        st.session_state.subject_to_select
    )
    del st.session_state.subject_to_select

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def sanitize_filename(filename):
    base_name = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base_name)
    return cleaned or "document.pdf"


def validate_uploaded_pdf(uploaded_file):
    if uploaded_file is None:
        return False, "Please select a PDF file."

    if not uploaded_file.name.lower().endswith(".pdf"):
        return False, "Only PDF (.pdf) files are supported."

    if uploaded_file.size <= 0:
        return False, "The uploaded PDF file is empty."

    if uploaded_file.size > MAX_FILE_SIZE_BYTES:
        return (
            False,
            f"File exceeds the {MAX_FILE_SIZE_MB} MB size limit."
        )

    return True, None


def display_sources(sources):
    if sources:
        with st.expander("📖 View document sources"):
            for source in sources:
                doc_name = source.get(
                    "source",
                    source.get("subject", "Course Document")
                )
                page_num = source.get("page", "N/A")
                st.markdown(f"**{doc_name}** · **Page {page_num}**")
                st.write(source.get("text", ""))


def display_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("content") != FALLBACK_MESSAGE:
            display_sources(message.get("sources", []))


def load_conversation(conversation_id):
    conversation = storage.get_conversation(conversation_id)

    if conversation is None:
        st.warning("This conversation could not be found.")
        return

    st.session_state.current_conversation_id = conversation_id
    st.session_state.messages = storage.get_messages(conversation_id)


def start_new_chat():
    st.session_state.current_conversation_id = None
    st.session_state.messages = []


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("📚 Course Notes RAG Bot")
    st.caption("Domain: Course Notes & Textbooks")

    st.divider()

    # ----------------------------------------------
    # DYNAMIC SUBJECT / COLLECTION SELECTION
    # ----------------------------------------------

    st.subheader("Choose Course / Subject")

    all_subjects = subject_manager.get_subjects()

    ready_subjects = [
        item["name"]
        for item in all_subjects
        if item["status"] == "ready"
    ]

    if ready_subjects:

        if st.session_state.subject_selector not in ready_subjects:
            st.session_state.subject_selector = ready_subjects[0]

        subject = st.selectbox(
            "Select a subject",
            ready_subjects,
            key="subject_selector",
            label_visibility="collapsed"
        )

        if st.session_state.active_subject != subject:
            st.session_state.active_subject = subject
            start_new_chat()

        st.info(
            f"{len(ready_subjects)} processed subject(s) available."
        )

    else:
        subject = None
        st.warning("No processed subjects are available yet.")

    st.divider()

    # ----------------------------------------------
    # MANAGE SUBJECTS & DOCUMENTS
    # ----------------------------------------------

    with st.expander("➕ Manage Subjects & PDFs", expanded=True):

        st.markdown("**1. Register a new subject**")

        with st.form("add_subject_form", clear_on_submit=True):

            new_subject_name = st.text_input(
                "Subject name",
                placeholder="e.g. Operating Systems"
            )

            add_subject_button = st.form_submit_button(
                "Add Subject",
                use_container_width=True
            )

            if add_subject_button:
                try:
                    result = subject_manager.add_subject(new_subject_name)
                    st.session_state.subject_notice = (
                        f"Subject '{result['name']}' added successfully. "
                        "Now upload its PDF below."
                    )
                    st.rerun()
                except (ValueError, Exception) as error:
                    st.error(str(error))

        all_subjects = subject_manager.get_subjects()

        st.divider()

        # ------------------------------------------
        # PDF UPLOAD, PROCESS OR REPLACE
        # ------------------------------------------

        st.markdown("**2. Upload, process, or replace PDF**")

        if all_subjects:

            subject_names = [item["name"] for item in all_subjects]

            selected_target_name = st.selectbox(
                "Choose a subject",
                subject_names,
                key="target_subject_selector"
            )

            selected_target = next(
                item
                for item in all_subjects
                if item["name"] == selected_target_name
            )

            is_ready = selected_target["status"] == "ready"
            replace_existing = False

            if is_ready:
                replace_existing = st.checkbox(
                    "Replace existing processed document",
                    value=False,
                    key=f"replace_{selected_target['slug']}"
                )

            uploaded_pdf = st.file_uploader(
                f"Upload PDF (max {MAX_FILE_SIZE_MB} MB)",
                type=["pdf"],
                key=f"pdf_upload_{selected_target['slug']}"
            )

            if uploaded_pdf is not None:

                size_mb = uploaded_pdf.size / (1024 * 1024)
                st.caption(
                    f"Selected: {uploaded_pdf.name} ({size_mb:.2f} MB)"
                )

                button_label = (
                    "🔄 Replace & Process PDF"
                    if is_ready and replace_existing
                    else "🚀 Process Document"
                )

                if st.button(
                    button_label,
                    use_container_width=True,
                    type="primary",
                    disabled=(is_ready and not replace_existing)
                ):

                    is_valid, validation_msg = validate_uploaded_pdf(
                        uploaded_pdf
                    )

                    if not is_valid:
                        st.error(validation_msg)
                    else:
                        subject_slug = selected_target["slug"]
                        safe_name = sanitize_filename(uploaded_pdf.name)

                        raw_folder = (
                            PROJECT_ROOT
                            / "data"
                            / "raw"
                            / subject_slug
                        )
                        raw_folder.mkdir(parents=True, exist_ok=True)
                        pdf_path = raw_folder / safe_name

                        try:
                            with open(pdf_path, "wb") as file:
                                file.write(uploaded_pdf.getvalue())

                            with st.spinner(
                                "Extracting text, chunking, and indexing..."
                            ):
                                process_subject(
                                    subject_slug,
                                    pdf_path,
                                    replace=replace_existing
                                )

                            retriever_instance = load_retriever()
                            retriever_instance.subject_data.pop(
                                subject_slug,
                                None
                            )

                            st.session_state.subject_to_select = (
                                selected_target["name"]
                            )
                            st.session_state.subject_notice = (
                                f"{selected_target['name']} is ready "
                                f"with '{safe_name}'!"
                            )
                            st.rerun()

                        except Exception as error:
                            st.error(f"Processing failed: {error}")

    if st.session_state.subject_notice:
        st.success(st.session_state.subject_notice)
        st.session_state.subject_notice = None

    st.divider()

    # ----------------------------------------------
    # CHAT HISTORY
    # ----------------------------------------------

    st.subheader("💬 Chat History")

    if st.button("＋ New Chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    if subject:

        all_conversations = storage.get_conversations()

        subject_conversations = [
            conversation
            for conversation in all_conversations
            if conversation["subject"] == subject
        ]

        if not subject_conversations:
            st.caption("No previous conversations yet.")
        else:
            st.caption("Your previous conversations")

            for conversation in subject_conversations:
                conversation_id = conversation["conversation_id"]
                conversation_title = conversation["title"]

                col1, col2 = st.columns([0.78, 0.22])

                with col1:
                    if st.button(
                        f"💬 {conversation_title}",
                        key=f"open_{conversation_id}",
                        use_container_width=True
                    ):
                        load_conversation(conversation_id)
                        st.rerun()

                with col2:
                    if st.button(
                        "🗑️",
                        key=f"delete_{conversation_id}",
                        help="Delete this conversation",
                        use_container_width=True
                    ):
                        storage.delete_conversation(conversation_id)

                        if (
                            st.session_state.current_conversation_id
                            == conversation_id
                        ):
                            start_new_chat()

                        st.rerun()

    st.divider()
    st.caption("Powered by FastEmbed and Google Gemini")

# --------------------------------------------------
# MAIN PAGE
# --------------------------------------------------

st.markdown(
    '<div style="font-size:2.2rem;font-weight:750;'
    'color:#2563EB;">Domain-Specific RAG Chatbot 📖</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div style="color:#64748b;font-size:1rem;">'
    'Question answering grounded strictly in uploaded course notes and textbooks.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

if not subject:

    st.info(
        "Register a subject and upload a PDF from "
        "Manage Subjects & PDFs to get started."
    )

else:

    st.subheader(f"💬 Ask questions on {subject}")

    for message in st.session_state.messages:
        display_message(message)

    question = st.chat_input(
        "Ask a question based on your uploaded course documents..."
    )

    if question:

        try:

            if st.session_state.current_conversation_id is None:
                conversation_title = question.strip()
                if len(conversation_title) > 45:
                    conversation_title = conversation_title[:45] + "..."

                conversation_id = storage.create_conversation(
                    subject=subject,
                    title=conversation_title
                )
                st.session_state.current_conversation_id = conversation_id
            else:
                conversation_id = st.session_state.current_conversation_id

            user_message = {
                "role": "user",
                "content": question,
                "sources": []
            }

            storage.add_message(
                conversation_id=conversation_id,
                role="user",
                content=question
            )
            st.session_state.messages.append(user_message)

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Retrieving relevant passages and generating answer..."
                ):
                    retriever = load_retriever()
                    client = load_gemini()

                    passages = retriever.search(
                        question,
                        subject=subject,
                        top_k=8
                    )
                    st.write(
                        "Debug:",
                        len(passages),
                        [round(float(p.get("similarity", 0.0)), 4) for p in passages],
                        [(p.get("source"), p.get("page")) for p in passages],
                    )
                    if not has_sufficient_context(passages):
                        answer = FALLBACK_MESSAGE
                        saved_sources = []
                    else:
                        answer = generate_answer(
                            question,
                            passages,
                            client
                        )
                        saved_sources = (
                            [] if answer == FALLBACK_MESSAGE else passages
                        )

                st.markdown(answer)

                if saved_sources:
                    display_sources(saved_sources)

                assistant_message = {
                    "role": "assistant",
                    "content": answer,
                    "sources": saved_sources
                }

                storage.add_message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=answer,
                    sources=saved_sources
                )
                st.session_state.messages.append(assistant_message)

            st.rerun()

        except Exception as error:
            st.error(f"Something went wrong: {error}")
            st.info(
                "Check your API key, uploaded PDFs, and configuration."
            )

st.divider()
st.caption(
    "Note: Answers are generated only from uploaded documents and may "
    "not cover every detail—verify high-stakes academic information "
    "against your official course materials."
)