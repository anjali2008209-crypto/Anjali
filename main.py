import os
from urllib.parse import quote_plus
from typing import TypedDict

import fitz
from openai import OpenAI

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from langgraph.graph import StateGraph, START, END


# =========================================
# CONFIGURATION
# =========================================

def get_client(api_key):
    return OpenAI(api_key=api_key)


# =========================================
# 1. MEDICAL PDF RAG
# =========================================

def build_medical_rag(files, api_key):

    documents = []

    for file in files:

        pdf = fitz.open(
            stream=file.getvalue(),
            filetype="pdf"
        )

        for page_number, page in enumerate(pdf):

            text = page.get_text()

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file.name,
                            "page": page_number + 1
                        }
                    )
                )

        pdf.close()

    if not documents:
        raise ValueError(
            "No readable PDF text found. "
            "Scanned PDFs require OCR."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key
    )

    return FAISS.from_documents(
        chunks,
        embedding_model
    )


def medical_rag_search(question, vectorstore):

    if vectorstore is None:
        return "", []

    results = vectorstore.similarity_search(
        question,
        k=4
    )

    context = "\n\n".join(
        f"Source: {doc.metadata['source']}, "
        f"Page: {doc.metadata['page']}\n"
        f"{doc.page_content}"
        for doc in results
    )

    sources = [
        f"{doc.metadata['source']} "
        f"(Page {doc.metadata['page']})"
        for doc in results
    ]

    return context, sources


# =========================================
# OPENAI RESPONSE HELPER
# =========================================

def ask_ai(client, model, system_prompt, question):

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ]
    )

    return response.choices[0].message.content


# =========================================
# 2. SYMPTOM GUIDANCE AGENT
# =========================================

def symptom_guidance(question, client, model):

    return ask_ai(
        client,
        model,
        """
        You are a general healthcare symptom guidance assistant.

        Help collect relevant information:
        - Symptoms
        - Duration
        - Severity
        - Age group, if relevant
        - Other relevant context

        Give general educational guidance only.

        Do not diagnose diseases.
        Do not prescribe medicines.
        Do not suggest that serious symptoms can safely
        be managed at home.

        Explain when professional medical assessment
        is appropriate.
        """,
        question
    )


# =========================================
# 3. MEDICINE INFORMATION AGENT
# =========================================

def medicine_info(
    question, client, model, vectorstore
):

    context, sources = medical_rag_search(
        question,
        vectorstore
    )

    if not context:
        return (
            "I do not currently have a verified medicine "
            "reference document to answer this question. "
            "Please consult a pharmacist or qualified clinician "
            "and check the official medicine leaflet. "
            "I cannot recommend a personal dose."
        ), []

    answer = ask_ai(
        client,
        model,
        f"""
        You provide general medicine education.

        Use the retrieved reference material below.

        REFERENCE:
        {context}

        Explain medicine names, general uses, warnings,
        and common information only when supported by
        the reference.

        Never recommend an individual dose, start/stop
        a medicine, or change a prescription.

        Clearly state when information is unavailable.
        """,
        question
    )

    return answer, sources


# =========================================
# 4. EMERGENCY WARNING AGENT
# =========================================

def emergency_check(question):

    warning_terms = [
        "chest pain",
        "severe chest pressure",
        "difficulty breathing",
        "cannot breathe",
        "can't breathe",
        "unconscious",
        "not responding",
        "severe bleeding",
        "stroke",
        "face drooping",
        "sudden weakness",
        "overdose",
        "suicidal",
        "severe allergic reaction"
    ]

    text = question.lower()

    if any(term in text for term in warning_terms):

        return True

    return False


def emergency_response():

    return (
        "Your message mentions a possible emergency warning sign. "
        "Please contact your local emergency services or go to "
        "the nearest emergency department immediately. Do not "
        "wait for an AI assessment. This chatbot cannot determine "
        "whether you are safe."
    )


# =========================================
# 5. HEALTHCARE FACILITY SEARCH AGENT
# =========================================

def healthcare_search(location, facility="hospital"):

    if not location.strip():
        return None

    query = quote_plus(
        f"{facility} near {location}"
    )

    return (
        "https://www.google.com/maps/search/?api=1&query="
        + query
    )


# =========================================
# 6. VOICE RESPONSE AGENT
# =========================================

def voice_response(text, client):

    speech = client.audio.speech.create(
        model="tts-1",
        voice="alloy",
        input=text[:4000]
    )

    return speech.content


# =========================================
# SPEECH TO TEXT
# =========================================

def speech_to_text(audio, client):

    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=(
            "voice.wav",
            audio.getvalue(),
            "audio/wav"
        )
    )

    return transcript.text


# =========================================
# AGENT ORCHESTRATOR - LANGGRAPH
# =========================================

class AgentState(TypedDict):
    question: str
    route: str
    answer: str
    sources: list


def create_agent_graph():

    def router(state):

        question = state["question"].lower()

        if emergency_check(question):
            route = "emergency"

        elif any(x in question for x in [
            "medicine", "medication", "tablet",
            "drug information", "side effects"
        ]):
            route = "medicine"

        elif any(x in question for x in [
            "hospital", "clinic", "doctor near",
            "healthcare facility"
        ]):
            route = "facility"

        elif any(x in question for x in [
            "symptom", "fever", "headache",
            "cough", "pain", "feeling sick"
        ]):
            route = "symptom"

        else:
            route = "medical_rag"

        return {**state, "route": route}

    def medical_node(state):

        context, sources = medical_rag_search(
            state["question"],
            vectorstore
        )

        if not context:
            answer = ask_ai(
                client,
                model,
                """
                You provide general healthcare information.
                Do not diagnose or prescribe.
                Explain uncertainty and recommend professional care.
                """,
                state["question"]
            )
        else:
            answer = ask_ai(
                client,
                model,
                f"""
                Answer using this medical document context:

                {context}

                Do not invent facts.
                Cite source document and page.
                If the answer is missing, say so.
                Do not diagnose or prescribe.
                """,
                state["question"]
            )

        return {
            "answer": answer,
            "sources": sources
        }

    def symptom_node(state):

        return {
            "answer": symptom_guidance(
                state["question"], client, model
            ),
            "sources": []
        }

    def medicine_node(state):

        answer, sources = medicine_info(
            state["question"],
            client,
            model,
            vectorstore
        )

        return {
            "answer": answer,
            "sources": sources
        }

    def emergency_node(state):

        return {
            "answer": emergency_response(),
            "sources": []
        }

    def facility_node(state):

        answer = (
            "Please enter your city or area in the "
            "Healthcare Facility Search section."
        )

        return {
            "answer": answer,
            "sources": []
        }

    graph = StateGraph(AgentState)

    graph.add_node("router", router)
    graph.add_node("medical_rag", medical_node)
    graph.add_node("symptom", symptom_node)
    graph.add_node("medicine", medicine_node)
    graph.add_node("emergency", emergency_node)
    graph.add_node("facility", facility_node)

    graph.add_edge(START, "router")

    graph.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {
            "medical_rag": "medical_rag",
            "symptom": "symptom",
            "medicine": "medicine",
            "emergency": "emergency",
            "facility": "facility"
        }
    )

    for node in [
        "medical_rag",
        "symptom",
        "medicine",
        "emergency",
        "facility"
    ]:
        graph.add_edge(node, END)

    return graph.compile()


# =========================================
# MAIN RESPONSE FUNCTION
# =========================================

client = None
model = "gpt-4o-mini"
vectorstore = None


def configure(api_key, model_name, rag_database=None):

    global client, model, vectorstore

    client = get_client(api_key)
    model = model_name
    vectorstore = rag_database


def get_chat_response(question):

    graph = create_agent_graph()

    result = graph.invoke({
        "question": question,
        "route": "",
        "answer": "",
        "sources": []
    })

    return result["answer"], result["sources"]


