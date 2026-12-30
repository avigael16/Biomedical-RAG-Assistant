import streamlit as st

from config import FAISS_PATH, CHUNKS_PATH

from src.vector_store import load_vector_store
from src.storage import load_chunks

from src.pdf_loader import load_single_pdf
from src.image_loader import load_single_image

from src.upload_manager import (
    save_uploaded_pdf,
    saved_uploaded_image
)
from evaluation.eval_logger import log_evaluation_candidate

from src.knowledge_base import build_knowledge_base_from_pdfs

from src.image_analyzer import analyze_image

from src.rag_pipeline import (
    ask_rag,
    ask_multimodal_rag
)
from evaluation.evaluate_retrieval import evaluate_retrieval


st.title("🧬Biomedical RAG Assistant ")

st.subheader("📄 Upload your documents")

uploaded_pdfs = st.file_uploader(
    "Choose one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_pdfs:

    pdf_paths = []

    st.write(
        f"{len(uploaded_pdfs)} document(s) selected."
    )

    for uploaded_pdf in uploaded_pdfs:

        pdf_path = save_uploaded_pdf(
            uploaded_pdf
        )

        pdf_paths.append(
            pdf_path
        )

        documents = load_single_pdf(
            pdf_path
        )

        st.write(
            f"📄 {uploaded_pdf.name} — {len(documents)} pages"
        )

    if st.button("Build Knowledge Base"):

        with st.spinner(
            "Creating chunks, embeddings and FAISS database..."
        ):

            index, chunks = build_knowledge_base_from_pdfs(
                pdf_paths
            )

        st.success(
            f"Knowledge base created from "
            f"{len(pdf_paths)} documents "
            f"with {len(chunks)} chunks."
        )

        st.session_state.messages = []

        st.session_state.indexed_documents = [
            uploaded_pdf.name
            for uploaded_pdf in uploaded_pdfs
        ]

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_image_path" not in st.session_state:
    st.session_state.current_image_path = None

if "indexed_documents" not in st.session_state:
    st.session_state.indexed_documents = []

if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = None

for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
   

if st.session_state.indexed_documents:

    st.write("### 📚 Current Knowledge Base")

    for document_name in st.session_state.indexed_documents:
        st.write(
            f"✓ {document_name}"
        )


# UPLOAD MEDICAL IMAGE
st.subheader("🩻 Upload a medical image")

uploaded_image = st.file_uploader(
    "Choose a medical image",
    type=["png", "jpg", "jpeg"],
    key="medical_image_uploader"
)

if uploaded_image:

    image_path = saved_uploaded_image(
        uploaded_image
    )

    st.session_state.current_image_path = image_path

    image_data = load_single_image(
        image_path
    )

    st.success(
        f"Image saved successfully: {image_path}"
    )

    st.image(
        image_data["image"],
        caption=image_data["filename"],
        use_container_width=True
    )

    if st.button("Analyze Medical Image"):

        with st.spinner(
            "Analyzing image..."
        ):

            image_analysis = analyze_image(
                image_path
            )

        st.subheader("Image Analysis")

        st.write(
            image_analysis
        )


# Load database

index=load_vector_store(FAISS_PATH)

chunks = load_chunks(CHUNKS_PATH)

# ---------------------------------------------------
# CHAT
# ---------------------------------------------------

st.write( 
    "Ask question about your biomedical documents."
)

question = st.chat_input(
     "Enter your biomedical question"
)

if question:

    # Save user question
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    # Display user question
    with st.chat_message("user"):
        st.markdown(question)

    # Previous conversation
    history = st.session_state.messages[:-1]

    # Generate answer
    with st.spinner(
        "Searching documents and generating answer..."
    ):

        if st.session_state.current_image_path:

            answer, sources, image_analysis = ask_multimodal_rag(
                question,
                index,
                chunks,
                image_path=st.session_state.current_image_path,
                history=history
            )

        else:

            answer, sources = ask_rag(
                question,
                index,
                chunks,
                history=history
            )

            image_analysis = None

    # Save assistant answer
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    # Display assistant answer
    with st.chat_message("assistant"):
        st.markdown(answer)

    # Display sources
    st.subheader("Sources")

    for i, doc in enumerate(sources):

        st.write(
            f"Source {i + 1}:",
            doc.metadata
        )

    # Log evaluation candidate
    log_evaluation_candidate(
    question,
    sources
)

# ---------------------------------------------------
# RAG EVALUATION
# ---------------------------------------------------

st.divider()

st.subheader("📊 RAG Evaluation")

st.write(
    "Evaluate how well FAISS retrieves the expected "
    "biomedical passages."
)

if st.button("Run RAG Evaluation"):

    try:

        with st.spinner(
            "Evaluating retrieval performance..."
        ):

            results = evaluate_retrieval()

            st.session_state.evaluation_results = results

        st.success(
            "Evaluation completed successfully."
        )

    except Exception as error:

        st.error(
            f"Evaluation failed: {error}"
        )

if st.session_state.evaluation_results:

    results = st.session_state.evaluation_results

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Hit@1",
            f"{results['hit_at_1']:.1%}"
        )

    with col2:

        st.metric(
            "Hit@3",
            f"{results['hit_at_3']:.1%}"
        )

    with col3:

        st.metric(
            "Hit@5",
            f"{results['hit_at_5']:.1%}"
        )

    with col4:

        st.metric(
            "MRR",
            f"{results['mrr']:.3f}"
        )

    st.write(
        f"Evaluation dataset: "
        f"{results['questions']} questions"
    )