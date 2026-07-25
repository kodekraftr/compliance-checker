from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.retrievers import BaseRetriever


def get_default_embeddings():
    """
    Helper function to select an HuggingFace embedding model.
    """
    
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    except ImportError as e:
        raise ImportError(
            "Failed to import `HuggingFaceEmbeddings` from `langchain_huggingface`. "
            "Please ensure `langchain-huggingface` and `sentence-transformers` are installed."
        ) from e 


def setup_policy_vector_store(
    policies: List[Dict[str, Any]], 
    embeddings: Optional[Any] = None
) -> InMemoryVectorStore:
    """
    Populates an in-memory vector store with the provided policy documents.

    Args:
        policies: List of policy dictionaries containing 'id', 'section', and 'text'.
        embeddings: Optional custom embedding model instance.

    Returns:
        InMemoryVectorStore instance containing the indexed policies.
    """
    if embeddings is None:
        embeddings = get_default_embeddings()

    documents = []
    for p in policies:
        doc = Document(
            page_content=p["text"],
            metadata={
                "policy_id": p["id"],
                "section": p.get("section", "General")
            }
        )
        documents.append(doc)

    vector_store = InMemoryVectorStore(embedding=embeddings)
    vector_store.add_documents(documents=documents)
    
    return vector_store


def get_policy_retriever(
    vector_store: InMemoryVectorStore, 
    k: int = 3
) -> BaseRetriever:
    """
    Creates a retriever from the vector store.

    Args:
        vector_store: The populated InMemoryVectorStore.
        k: Number of relevant policy chunks to retrieve.

    Returns:
        BaseRetriever configured for similarity search.
    """
    return vector_store.as_retriever(search_kwargs={"k": k})