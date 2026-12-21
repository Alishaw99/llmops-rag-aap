
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_core.output_parsers import StrOutputParser
from hashlib import sha256
import json
from pathlib import Path
from dotenv import load_dotenv
from langfuse import get_client
from src.config.config import params_config

# load the application parameters
app_params = params_config.rag_app

# load the api keys
load_dotenv()

# langfuse client
langfuse = get_client()

# load system prompt
system_prompt = langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label=app_params.prompt_label
)


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "processed"


def index_directory(root, params):
    settings = {
        key: getattr(params, key)
        for key in ("collection_name", "embedding_model", "embedding_dimensions",
                    "tokenizer_encoding", "chunk_size", "chunk_overlap")
    }
    digest = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return root / digest[:24]


VECTOR_STORE_DIR = index_directory(REPO_ROOT / "saved-embeddings", app_params)

# create the llm and embedding model
llm = ChatOpenAI(model=app_params.llm)

embedder = OpenAIEmbeddings(model=app_params.embedding_model,
                            dimensions=app_params.embedding_dimensions) # 1536


chunk_size = app_params.chunk_size
chunk_overlap = app_params.chunk_overlap

# load and update knowledge base
def upsert_documents(chunk_size: int, chunk_overlap: int):
    # load the docs from source
    loader = DirectoryLoader(path=PROCESSED_TRANSCRIPTS_DIR.as_posix(),
                         loader_cls=TextLoader,
                         loader_kwargs={"encoding": "utf-8-sig"},
                         show_progress=True)
    
    # load the docs
    docs = loader.load()

    # chunk the text, sized in tokens (o200k_base matches the gpt-5 model family)
    # to mirror DeepEval's ContextConstructionConfig chunk sizing
    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=app_params.tokenizer_encoding,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap)

    chunks = chunker.split_documents(docs)


    # vector store
    vs = Chroma(collection_name=app_params.collection_name,
            embedding_function=embedder,
            persist_directory=VECTOR_STORE_DIR.as_posix())

    if not chunks:
        raise ValueError(f"No text chunks found in {PROCESSED_TRANSCRIPTS_DIR}")
    # Stable IDs let a retry overwrite chunks after an interrupted build.
    vs.add_documents(chunks, ids=[str(i) for i in range(len(chunks))])

    return vs


def load_knowledge_base():
    # vector store
    vs = Chroma(collection_name=app_params.collection_name,
            embedding_function=embedder,
            persist_directory=VECTOR_STORE_DIR.as_posix())


    return vs


def get_vector_store():
    ready = VECTOR_STORE_DIR / "index.ready"
    if ready.is_file() and (VECTOR_STORE_DIR / "chroma.sqlite3").is_file():
        store = load_knowledge_base()
        if store.get(limit=1, include=[])["ids"]:
            return store

    store = upsert_documents(chunk_size, chunk_overlap)
    ready.touch()
    return store


vs = get_vector_store()

class RAGState(TypedDict):
    
    query: str 
    retrieved_docs: list[Document]
    context: str 
    prompt: ChatPromptTemplate
    response: str



def get_retriever():
    # create the retriever
    retriever = vs.as_retriever(
        search_type=app_params.search_type,
        search_kwargs={"k": app_params.k}
    )

    if app_params.contextual_compression:

        # compressor
        compression_llm = ChatOpenAI(
            model=app_params.compression_llm
        )

        compressor = LLMChainExtractor.from_llm(
            compression_llm
        )

        # compression retriever
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=retriever
        )

        return compression_retriever

    return retriever


# create the retriever after its factory is defined
retriever = get_retriever()



def retrieve(state: RAGState) -> dict:
    query = state["query"]
    retrieved_docs = retriever.invoke(query)

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    return {
        "retrieved_docs": retrieved_docs,
        "context": context
    }


def augmentation(state: RAGState) -> dict:

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt.prompt),
        ("human", "context: {context}\n\nquery: {query}")
    ])
    
    return {"prompt": prompt}



def generation(state: RAGState) -> dict:
    
    query = state["query"]
    context = state["context"]
    prompt = state["prompt"]
    
    rag_chain = prompt | llm | StrOutputParser()
    response = rag_chain.invoke({"context":context, "query":query})
    
    return {"response":response}



# create the graph
graph_builder = StateGraph(RAGState)

graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("augmentation", augmentation)
graph_builder.add_node("generation", generation)

graph_builder.add_edge(START,"retrieve")
graph_builder.add_edge("retrieve","augmentation")
graph_builder.add_edge("augmentation","generation")
graph_builder.add_edge("generation",END)

graph = graph_builder.compile()
