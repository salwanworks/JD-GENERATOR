
import os
import streamlit as st
from dotenv import load_dotenv

from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Get Groq API key

api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key not found.")
    st.stop()



# Initialize Groq LLM
llm = ChatGroq(
    temperature=0.3,
    model_name="openai/gpt-oss-20b",
    groq_api_key=api_key
)

# Define LangGraph state
class AgentState(TypedDict):
    task: str
    jd: str

# Node 1: Receive hiring task
def ask_task(state: AgentState) -> AgentState:
    return state

# Node 2: Generate job description
def generate_jd(state: AgentState) -> AgentState:

    task = state["task"]

    prompt = f"""
    Generate a professional job description
    for the following hiring requirement:

    {task}

    Include:
    1. Job title
    2. Job overview
    3. Responsibilities
    4. Required skills
    5. Qualifications
    6. Experience requirements
    """

    response = llm.invoke(prompt)

    return {
        **state,
        "jd": response.content
    }

# Node 3: Final posting stage
def post_action(state: AgentState) -> AgentState:
    return state

# Build LangGraph workflow
graph = StateGraph(AgentState)

graph.add_node("ask", ask_task)
graph.add_node("generate", generate_jd)
graph.add_node("post", post_action)

graph.set_entry_point("ask")

graph.add_edge("ask", "generate")
graph.add_edge("generate", "post")
graph.add_edge("post", END)

flow = graph.compile()

# Streamlit interface
st.set_page_config(
    page_title="JD Generator",
    layout="centered"
)

st.title("Job AI Agent using LangGraph")

# Initialize session state
if "task" not in st.session_state:
    st.session_state.task = ""

if "jd" not in st.session_state:
    st.session_state.jd = ""

if "step" not in st.session_state:
    st.session_state.step = "ask"

# STEP 1: Enter hiring requirement
if st.session_state.step == "ask":

    task_input = st.text_input(
        "Enter your hiring need:",
        placeholder="I want to hire a Data Analyst"
    )

    if st.button("Generate JD"):

        if not task_input.strip():
            st.warning("Please enter a hiring requirement.")

        else:
            with st.spinner("AI is generating your JD..."):

                result = flow.invoke({
                    "task": task_input
                })

                st.session_state.task = task_input
                st.session_state.jd = result["jd"]
                st.session_state.step = "feedback"

            st.rerun()

# STEP 2: Review generated JD
elif st.session_state.step == "feedback":

    st.subheader("Generated Job Description")

    st.markdown(st.session_state.jd)

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Approve JD"):
            st.session_state.step = "post"
            st.rerun()

    with col2:
        if st.button("Regenerate"):

            with st.spinner("Regenerating JD..."):

                result = flow.invoke({
                    "task": st.session_state.task
                })

                st.session_state.jd = result["jd"]

            st.rerun()

# STEP 3: Posting simulation
elif st.session_state.step == "post":

    st.success("JD Approved!")

    st.markdown(
        "Would you like to post it to **Naukri.com**?"
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Yes"):
            st.info(
                "Posting integration is not implemented yet."
            )

    with col2:
        if st.button("No"):
            st.write("Got it. You're done!")

    st.divider()

    if st.button("Start Over"):

        for key in ["task", "jd", "step"]:
            st.session_state.pop(key, None)

        st.rerun()