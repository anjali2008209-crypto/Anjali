
import os
import streamlit as st

from dotenv import load_dotenv

from main import (
    configure,
    build_medical_rag,
    get_chat_response,
    healthcare_search,
    speech_to_text,
    voice_response
)


# =====================================
# CONFIGURATION
# =====================================

load_dotenv()

st.set_page_config(
    page_title="MediAssist AI",
    page_icon="🩺",
    layout="wide"
)

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    try:
        API_KEY = st.secrets["OPENAI_API_KEY"]
    except Exception:
        API_KEY = None

MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-4o-mini"
)

if not API_KEY:
    st.error("Please configure your OpenAI API key.")
    st.stop()

from openai import OpenAI

client = OpenAI(api_key=API_KEY)

configure(API_KEY, MODEL)


# =====================================
# SESSION STATE
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("🩺 MediAssist AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "AI Healthcare Chat",
        "Medical PDF RAG",
        "Symptom Guidance",
        "Medicine Information",
        "Emergency Check",
        "Healthcare Search",
        "AI Voice Assistant"
    ]
)

st.sidebar.caption(
    "AI-powered healthcare information assistant"
)


# =====================================
# 1. HEALTHCARE CHATBOT
# =====================================

if page == "AI Healthcare Chat":

    st.title("💬 MediAssist AI Chatbot")

    st.caption(
        "Ask healthcare questions using AI agents and RAG."
    )

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):
            st.write(msg["content"])

            if msg.get("sources"):
                st.caption(
                    "Sources: " + ", ".join(msg["sources"])
                )

    prompt = st.chat_input(
        "Ask your healthcare question..."
    )

    if prompt:

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.write(prompt)

        try:
            with st.spinner("AI agent processing..."):

                answer, sources = get_chat_response(prompt)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

            with st.chat_message("assistant"):

                st.write(answer)

                if sources:
                    st.caption(
                        "Sources: " + ", ".join(sources)
                    )

        except Exception as e:
            st.error(f"Error: {e}")


# =====================================
# 2. MEDICAL PDF RAG
# =====================================

elif page == "Medical PDF RAG":

    st.title("📚 Medical RAG Knowledge Base")

    st.write(
        "Upload trusted medical PDFs and ask "
        "questions using their contents."
    )

    files = st.file_uploader(
        "Upload Medical PDF Documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Medical PDFs"):

        if files:

            try:
                with st.spinner(
                    "Extracting text and creating embeddings..."
                ):

                    database = build_medical_rag(
                        files,
                        API_KEY
                    )

                    st.session_state.vectorstore = database

                    st.session_state.processed_files = [
                        f.name for f in files
                    ]

                    configure(
                        API_KEY,
                        MODEL,
                        database
                    )

                st.success(
                    "Medical RAG database created successfully!"
                )

            except Exception as e:
                st.error(f"RAG error: {e}")

        else:
            st.warning("Please upload PDF files.")

    if st.session_state.vectorstore is not None:

        st.success("FAISS database is ready.")

        st.write(
            "Processed files:",
            ", ".join(st.session_state.processed_files)
        )

        question = st.text_input(
            "Ask a question about your PDFs"
        )

        if st.button("Search Medical Knowledge"):

            if question:

                configure(
                    API_KEY,
                    MODEL,
                    st.session_state.vectorstore
                )

                answer, sources = get_chat_response(question)

                st.subheader("AI Answer")
                st.write(answer)

                st.subheader("Retrieved PDF Sources")

                for source in sources:
                    st.write("📄", source)


# =====================================
# 3. SYMPTOM GUIDANCE
# =====================================

elif page == "Symptom Guidance":

    st.title("🩺 Symptom Guidance Agent")

    symptoms = st.text_area(
        "Describe your symptoms",
        placeholder="Example: I have a headache and fever..."
    )

    duration = st.selectbox(
        "How long have you experienced them?",
        [
            "Not specified",
            "Less than 24 hours",
            "1-3 days",
            "4-7 days",
            "More than a week"
        ]
    )

    if st.button("Get General Guidance"):

        if symptoms:

            question = (
                f"Symptoms: {symptoms}. "
                f"Duration: {duration}."
            )

            configure(API_KEY, MODEL)

            answer, sources = get_chat_response(question)

            st.subheader("General Guidance")
            st.write(answer)

        else:
            st.warning("Please describe your symptoms.")


# =====================================
# 4. MEDICINE INFORMATION
# =====================================

elif page == "Medicine Information":

    st.title("💊 Medicine Information Agent")

    medicine = st.text_input(
        "Enter medicine name"
    )

    if st.button("Get Medicine Information"):

        if medicine:

            configure(
                API_KEY,
                MODEL,
                st.session_state.vectorstore
            )

            answer, sources = get_chat_response(
                f"Give general information about medicine: {medicine}"
            )

            st.write(answer)

            if sources:
                st.caption("Sources: " + ", ".join(sources))

        else:
            st.warning("Enter a medicine name.")


# =====================================
# 5. EMERGENCY CHECK
# =====================================

elif page == "Emergency Check":

    st.title("🚨 Emergency Warning Check")

    st.warning(
        "This is not an emergency diagnosis tool. "
        "Do not wait for this chatbot if you may be in danger."
    )

    symptoms = st.text_area(
        "Describe the warning signs or symptoms"
    )

    if st.button("Check Warning Signs"):

        from main import emergency_check, emergency_response

        if symptoms:

            if emergency_check(symptoms):
                st.error(emergency_response())

            else:
                st.info(
                    "No configured warning keyword was detected. "
                    "This does NOT rule out an emergency. "
                    "Seek urgent medical help if you are concerned."
                )

        else:
            st.warning("Please enter your symptoms.")


# =====================================
# 6. HEALTHCARE FACILITY SEARCH
# =====================================

elif page == "Healthcare Search":

    st.title("🏥 Healthcare Facility Search")

    location = st.text_input(
        "Enter your city, area or PIN code",
        placeholder="Example: Andheri, Mumbai"
    )

    facility = st.selectbox(
        "Select facility type",
        [
            "Hospital",
            "Clinic",
            "Pharmacy",
            "Diagnostic Centre"
        ]
    )

    if st.button("Find Healthcare Facilities"):

        if location:

            url = healthcare_search(
                location,
                facility
            )

            st.success("Open the map to find nearby facilities.")

            st.markdown(
                f"[Search {facility} near {location}]({url})"
            )

        else:
            st.warning("Please enter your location.")


# =====================================
# 7. AI VOICE ASSISTANT
# =====================================

elif page == "AI Voice Assistant":

    st.title("🎙️ MediAssist Voice Assistant")

    st.write(
        "Speak your healthcare question and hear "
        "the AI-generated response."
    )

    audio = st.audio_input(
        "Record your voice"
    )

    if audio:

        st.audio(audio)

        if st.button("Process Voice"):

            try:
                with st.spinner("Converting speech to text..."):

                    question = speech_to_text(
                        audio,
                        client
                    )

                st.write("**You said:**", question)

                configure(
                    API_KEY,
                    MODEL,
                    st.session_state.vectorstore
                )

                with st.spinner("AI agents are responding..."):

                    answer, sources = get_chat_response(
                        question
                    )

                st.subheader("AI Response")
                st.write(answer)

                if sources:
                    st.caption(
                        "Sources: " + ", ".join(sources)
                    )

                with st.spinner("Generating voice..."):

                    audio_bytes = voice_response(
                        answer,
                        client
                    )

                st.subheader("Listen to the response")

                st.audio(
                    audio_bytes,
                    format="audio/mp3"
                )

            except Exception as e:
                st.error(f"Voice error: {e}")


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "MediAssist AI | Healthcare information, "
    "medical document retrieval and voice assistance. "
    "Not a substitute for professional medical care."
)
