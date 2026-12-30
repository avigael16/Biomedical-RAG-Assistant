from src.embedding import create_query_embedding
from src.retriever import search_faiss
from src.llm import generate_answer
from src.llm import generate_answer,rewrite_question_with_history
from src.image_analyzer import analyze_image

def ask_rag(
        question,
        index,
        chunks,
        history=None
):
    if history is None:
        history = []


    # 1. Rewrite question with history
    standalone_question = rewrite_question_with_history(
        question,
        history
    )

    
    # 2. Create question embedding


    query_embedding = create_query_embedding(
        standalone_question
    )



    # 3. Retrieve relevant chunks

    results = search_faiss(
        query_embedding,
        index,
        chunks,
        k=3
    )

    # 4. Build document context
    context_parts = []

    for doc in results:

        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page", "Unknown page")

        context_parts.append(
            f"""
    Source: {source}
    Page: {page}

    {doc.page_content}
     """
        )

    document_context = "\n\n".join(context_parts)

    # 5. Build recent conversation history
    conversation_context = ""

    for message in history[-6:]:
        conversation_context += (
            f'{message["role"]}: {message["content"]}\n'
        )

     # 8. Combine image + PDF + conversation
    final_context = f"""
RECENT CONVERSATION:

{conversation_context}


RETRIEVED BIOMEDICAL DOCUMENTS:

{document_context}
"""

    # 9. Generate final answer
    answer = generate_answer(
        question,
        final_context
    )

    return answer, results


# ---------------------------------------------------
# MULTIMODAL RAG
# ---------------------------------------------------

def ask_multimodal_rag(
    question,
    index,
    chunks,
    image_path,
    history=None
):

    if history is None:
        history = []

    # 1. Analyze medical image
    image_analysis = analyze_image(
        image_path,
        question
    )

    # 2. Rewrite question using conversation history
    standalone_question = rewrite_question_with_history(
        question,
        history
    )

    # 3. Combine question + image observations
    # for retrieval
    retrieval_query = f"""
User question:
{standalone_question}

Image observations:
{image_analysis}
"""

    # 4. Create embedding from BOTH
    # question and image analysis
    query_embedding = create_query_embedding(
        retrieval_query
    )

    # 5. Search FAISS
    results = search_faiss(
        query_embedding,
        index,
        chunks,
        k=3
    )

    # 6. Build document context
    context_parts = []

    for doc in results:

        source = doc.metadata.get(
            "source",
            "Unknown source"
        )

        page = doc.metadata.get(
            "page",
            "Unknown page"
        )

        context_parts.append(
            f"""
Source: {source}
Page: {page}

{doc.page_content}
"""
        )

    document_context = "\n\n".join(
        context_parts
    )

    # 7. Conversation context
    conversation_context = ""

    for message in history[-6:]:

        conversation_context += (
            f'{message["role"]}: '
            f'{message["content"]}\n'
        )

    # 8. Combine all information
    final_context = f"""
RECENT CONVERSATION:

{conversation_context}

IMAGE ANALYSIS:

{image_analysis}

RETRIEVED BIOMEDICAL DOCUMENTS:

{document_context}
"""

    # 9. Generate final answer
    answer = generate_answer(
        question,
        final_context
    )

    return answer, results, image_analysis