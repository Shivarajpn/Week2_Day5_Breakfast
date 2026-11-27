import os
from dotenv import load_dotenv
from langchain_core.exceptions import LangChainException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import streamlit as st

load_dotenv()


class TechSpecSummary(BaseModel):
    project_name: str = Field(description="Short title for the software or system")
    core_stack: list[str] = Field(description="Key frameworks, languages, or databases")
    key_features: list[str] = Field(description="Essential product features")
    next_steps: list[str] = Field(description="Immediate engineering actions")


def get_llm(temperature: float = 0.3) -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found. Add it to your .env file.")
    return ChatOpenAI(model="gpt-4o-mini", temperature=temperature, api_key=api_key)


def build_chat_chain(llm: ChatOpenAI):
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a concise, helpful technical tutor. Keep answers clear and "
            "refer back to earlier turns when helpful.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{user_input}"),
    ])
    return prompt | llm | StrOutputParser()


def build_spec_chain(llm: ChatOpenAI):
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a practical software architect. Return a concise, accurate "
            "technical specification summary for the user's request.",
        ),
        ("human", "{request}"),
    ])
    return prompt | llm.with_structured_output(TechSpecSummary)


st.set_page_config(page_title="LangChain Study & Spec Studio", page_icon="🤖", layout="centered")
st.title("LangChain Study & Spec Studio")
st.caption("Powered by LangChain + OpenAI + Streamlit")

if not os.getenv("OPENAI_API_KEY"):
    st.error("`OPENAI_API_KEY` not found. Please add it to your `.env` file and restart.")
    st.stop()

# Sidebar controls
with st.sidebar:
    st.header("Mode")
    mode = st.radio("Choose a workflow:", ["Chat Tutor", "Tech Spec Generator"])

    if mode == "Chat Tutor" and st.button("Clear Chat History"):
        st.session_state.messages = []
        st.session_state.lc_history = []
        st.rerun()

if mode == "Chat Tutor":
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "lc_history" not in st.session_state:
        st.session_state.lc_history = []

    # Render previous turns
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask a follow-up question...")
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    chain = build_chat_chain(get_llm(temperature=0.3))
                    reply = chain.invoke({
                        "chat_history": st.session_state.lc_history,
                        "user_input": user_prompt,
                    })
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.session_state.lc_history.append(HumanMessage(content=user_input))
                st.session_state.lc_history.append(AIMessage(content=reply))
            except LangChainException as exc:
                st.error(f"LangChain error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")

else:
    st.subheader("Structured Technical Spec Generator")
    request_text = st.text_area(
        "Describe the software or system you want specs for:",
        placeholder="e.g., Build a task tracker with reminders and team comments",
        height=110,
    )

    if st.button("Generate Tech Spec", type="primary"):
        if not request_text.strip():
            st.warning("Please enter a project description first.")
        else:
            try:
                with st.spinner("Generating structured specification..."):
                    chain = build_spec_chain(get_llm(temperature=0.2))
                    spec: TechSpecSummary = chain.invoke({"request": request_text.strip()})

                st.markdown(f"### Project: {spec.project_name}")

                st.markdown("**Core Stack**")
                for item in spec.core_stack:
                    st.markdown(f"- {item}")

                st.markdown("**Key Features**")
                for feature in spec.key_features:
                    st.markdown(f"- {feature}")

                st.markdown("**Next Steps**")
                for step in spec.next_steps:
                    st.markdown(f"- {step}")

            except LangChainException as exc:
                st.error(f"LangChain error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")