from dotenv import load_dotenv
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.embedders import SentenceTransformersDocumentEmbedder
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack import Document
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack_integrations.components.generators.google_genai import GoogleGenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack import Pipeline
from typing import List
import os
import json
import streamlit as st


def structured_qa_data_to_text_chunks(input_file: str) -> List[str]:
    """Convert structured QA data from a JSON file into text chunks suitable for embedding and indexing.
    Concatenate each question and answer to increase semantic similarity matching with user input query."""
    with open(input_file, 'r') as f:
        data = json.load(f)
    chunks = []
    for item in data:
        for question in item['questions']:
            chunk = f"Q: {question}\tA: {item['answer']}"
            chunks.append(chunk)
    return chunks

def chunks_to_indexed_embeddings(chunks: list, document_embedder: SentenceTransformersDocumentEmbedder, document_store: InMemoryDocumentStore):
    """Convert text chunks to Document objects, embed them, and index them in the document store."""
    docs = [Document(content=chunk) for chunk in chunks]
    documents_with_embeddings = document_embedder.run(docs)
    document_store.write_documents(documents_with_embeddings["documents"])

def create_pipeline_components(text_embedder: SentenceTransformersTextEmbedder, retriever: InMemoryEmbeddingRetriever, prompt_builder: ChatPromptBuilder, generator: OpenAIChatGenerator) -> Pipeline:
    """Create a RAG pipeline with the specified consequent components."""
    pipeline = Pipeline()
    # embed user query
    pipeline.add_component("query_embedder", text_embedder)
    # retrieve relevant documents
    pipeline.add_component("retriever", retriever)
    # build prompt for the answer generator
    pipeline.add_component("prompt_builder", prompt_builder)
    # generate final answer
    pipeline.add_component("generator", generator)    
    # connect components
    pipeline.connect("query_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "prompt_builder.documents")
    pipeline.connect("prompt_builder", "generator")
    return pipeline

def validate_generation_output(response: dict):
    """Validate the output of the RAG pipeline to ensure it meets expected criteria."""
    if "generator" not in response or "replies" not in response["generator"]:
        raise ValueError("Invalid response structure from generator.")
    if not response["generator"]["replies"]:
        raise ValueError("No replies generated.")
    if not isinstance(response["generator"]["replies"][0].text, str):
        raise ValueError("Generated reply is not a string.")
    if "NONE" in response['generator']['replies'][0].text:
        raise TypeError("Generated reply does not contain an answer to the user query.")

@st.cache_resource
def build_rag_pipeline() -> Pipeline:
    """Build a RAG pipeline with embedding-based retrieval and a chat-based answer generator."""

    # Initialiaze embedding model
    embedding_model = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")    
    document_embedder = SentenceTransformersDocumentEmbedder(model=embedding_model)
    document_embedder.warm_up()
    query_embedder = SentenceTransformersTextEmbedder(model=embedding_model)

    # Load prompt template
    with open(os.environ.get("PROMPT_TEMPLATE_FILE", "./prompt_template.txt"), "r") as f:
        prompt_template_str = f.read()
    prompt_template = [ChatMessage.from_user(prompt_template_str)]

    # Create or load document database
    if os.path.exists("document_store.db"):
        print("Loading existing document store from disk... (Delete document_store.db to re-index documents)")
        document_store = InMemoryDocumentStore.load_from_disk("document_store.db")
        print(f"Loaded {document_store.count_documents()} documents.")

    else:
        print("Creating new document store and indexing documents...")
        document_store = InMemoryDocumentStore(embedding_similarity_function="cosine")

        # Create chunks, chunk embeddings and index embeddings in document store
        chunks = structured_qa_data_to_text_chunks(input_file="faq.json")
        chunks_to_indexed_embeddings(chunks=chunks, document_embedder=document_embedder, document_store=document_store)
        print(f"Embeded and indexed {document_store.count_documents()} documents.")
        document_store.save_to_disk("document_store.db")   

    # Build RAG pipeline
    retriever = InMemoryEmbeddingRetriever(document_store, top_k=int(os.environ.get("TOP_K_DOCS", 5)))
    prompt_builder = ChatPromptBuilder(template=prompt_template, required_variables=["documents", "question"])
    chat_generator = GoogleGenAIChatGenerator() 

    rag_pipeline = create_pipeline_components(text_embedder=query_embedder, retriever=retriever, prompt_builder=prompt_builder, generator=chat_generator)
    rag_pipeline.draw(path="pipeline.png")

    return rag_pipeline

def run_toy_example(rag_pipeline: Pipeline, question: str):
    """Run a toy example question through the RAG pipeline and print verbose results in the command line."""
    print("Running toy example for question: ", question)
    try:
        response = rag_pipeline.run({"query_embedder": {"text": question}, "prompt_builder": {"question": question}}, include_outputs_from=["retriever", "prompt_builder"])
        validate_generation_output(response)
        print(f"Response:\n{response}")
        for i in range(0, min(2, len(response['retriever']['documents']))):
            doc = response['retriever']['documents'][i]
            print(f"Retrieved document (score: {doc.score:.4f}): {doc.content}")
        print(f"Question: {question}\nAnswer: {response['generator']['replies'][0].text}")
    except ValueError as e:
        print(f"There is an error in the language model response for this question ({question}). (Original error: {e})")
    except TypeError as e:
        print(f"Question: {question}\nAnswer: Sorry, I donʼt have information on that. Please try a different question. (Original error: {e})")


def run_streamlit_app(rag_pipeline: Pipeline):
    """Run the QA chatbot as a Streamlit app in the browser."""

    st.title(os.environ.get("APP_TITLE", "FAQ chatbot."))
    st.header(os.environ.get("APP_HEADER", "Ask a question about the FAQ file. The assistant will answer your question if the answer is known, otherwise it should let you know that it doesn't know the answer."))
    
    query = st.text_input("Ask a question:")
    if query:
        with st.spinner("Retrieving information and generating answer..."):
            try:
                print("\nPosing query: ", query)
                response = rag_pipeline.run({"query_embedder": {"text": query}, "prompt_builder": {"question": query}}, include_outputs_from=["retriever"])
                print("Received response: ", response)
                validate_generation_output(response)
                answer = response['generator']['replies'][0].text
                st.subheader("Answer")
                st.info(answer)
                examples = []
                for i in range(0, min(2, len(response['retriever']['documents']))):
                    doc = response['retriever']['documents'][i]
                    examples.append({"content": doc.content, "score": round(doc.score, 4)})
                st.subheader("Supporting Documents")
                st.table(examples)
            except ValueError as e:
                print(e)
                st.error(f"There is an error in the language model response. Please try again.")
            except TypeError as e:
                print(e)
                st.warning(f"Sorry, I donʼt have information on that. Please try a different question.")


if __name__ == "__main__":

    load_dotenv()

    rag_pipeline = build_rag_pipeline()

    # Toy example: Ask an example question and return results of the RAG pipeline in the command line
    toy_question = os.environ.get("INPUT_QUESTION", "")
    if toy_question and toy_question not in st.session_state:
        run_toy_example(rag_pipeline=rag_pipeline, question=toy_question)

    # Interactive demo: Start Streamlit app in the browser
    run_streamlit_app(rag_pipeline=rag_pipeline)