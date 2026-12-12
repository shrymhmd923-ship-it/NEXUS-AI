
import streamlit as st
import tempfile
import os

from rag_engine import (
    ingest_document,
    ask_documents,
    get_database_info,
    delete_document
)


def render_document_qa():

    st.title("NEXUS AI - Document Intelligence")

    st.caption(
        "Upload documents and ask questions using RAG."
    )

    # =====================================
    # DATABASE STATUS
    # =====================================

    info = get_database_info()

    col1, col2 = st.columns(2)

    col1.metric(
        "Indexed Chunks",
        info["total_chunks"]
    )

    col2.metric(
        "Vector Database",
        "Connected"
    )

    st.divider()

    # =====================================
    # DOCUMENT UPLOAD
    # =====================================

    st.subheader("Upload Documents")

    uploaded_file = st.file_uploader(
        "Choose PDF, DOCX or TXT",
        type=["pdf", "docx", "txt"]
    )

    if uploaded_file is not None:

        if st.button("Process Document"):

            suffix = os.path.splitext(
                uploaded_file.name
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getvalue()
                )

                temp_path = temp_file.name

            try:

                with st.spinner(
                    "Processing document..."
                ):

                    result = ingest_document(
                        temp_path
                    )

                if result["success"]:

                    st.success(
                        result["message"]
                    )

                    st.write(
                        "Document:",
                        result["source"]
                    )

                    st.write(
                        "Chunks:",
                        result["chunks"]
                    )

                else:

                    st.error(result["message"])

            except Exception as error:

                st.error(str(error))

            finally:

                if os.path.exists(temp_path):
                    os.remove(temp_path)

    st.divider()

    # =====================================
    # DOCUMENT QUESTION ANSWERING
    # =====================================

    st.subheader("Ask Your Documents")

    question = st.text_area(
        "Enter your question",
        placeholder="Ask anything about your documents..."
    )

    if st.button("Ask NEXUS AI"):

        if not question.strip():

            st.warning("Please enter a question.")

        elif info["total_chunks"] == 0:

            st.warning("Upload a document first.")

        else:

            try:

                with st.spinner(
                    "NEXUS is analyzing your documents..."
                ):

                    result = ask_documents(question)

                st.subheader("Answer")

                st.markdown(result["answer"])

                st.divider()

                st.subheader("Sources")

                for index, source in enumerate(
                    result["sources"],
                    start=1
                ):

                    page = source["page"]

                    location = (
                        f"Page {page}"
                        if page != -1
                        else "Page unavailable"
                    )

                    with st.expander(
                        f"Source {index}: {source['source']}"
                    ):

                        st.write(location)

                        st.write(
                            "Similarity:",
                            round(source["similarity"], 4)
                        )

                        st.write(source["text"])

            except Exception as error:

                st.error(
                    f"RAG Error: {error}"
                )

    st.divider()

    # =====================================
    # DATABASE MANAGEMENT
    # =====================================

    st.subheader("Knowledge Base Management")

    filename = st.text_input(
        "Filename to delete"
    )

    if st.button("Delete Document"):

        if filename.strip():

            try:

                delete_document(filename.strip())

                st.success(
                    "Document deleted successfully."
                )

                st.rerun()

            except Exception as error:

                st.error(str(error))

    st.caption(
        "NEXUS AI V3 - RAG Knowledge Base"
    )
