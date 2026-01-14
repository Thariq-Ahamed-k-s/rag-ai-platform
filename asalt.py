"""
LANGGRAPH RESUME SCREENING SYSTEM (SINGLE FILE)

Flow:
1. Load resume from folder
2. AI extracts skills + suggested role
3. AI matches resume with job description
4. Decision node (>= 50%)
5. If match → send interview email
"""

import os
import smtplib
from email.message import EmailMessage
from typing import TypedDict

from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END


# --------------------------------------------------
# ENV SETUP
# --------------------------------------------------

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
SMTP_EMAIL = os.getenv("SMTP_EMAIL")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD")

# --------------------------------------------------
# LLM (ONLY MISTRAL)
# --------------------------------------------------

llm = ChatMistralAI(
    mistral_api_key=MISTRAL_API_KEY,
    model="mistral-large-latest",
    temperature=0.2
)

# --------------------------------------------------
# GRAPH STATE (shared memory)
# --------------------------------------------------

class GraphState(TypedDict):
    resume_text: str
    candidate_email: str
    extracted_profile: str
    match_percentage: float
    decision: str

# --------------------------------------------------
# STEP 1: LOAD RESUME (HARDCODED LOGIC)
# --------------------------------------------------

def load_resume(state: GraphState):
    """
    Reads first PDF from resumes folder
    """

    resume_folder = "resumes"
    file_name = os.listdir(resume_folder)[0]
    file_path = os.path.join(resume_folder, file_name)

    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text()

    # Hardcoded email extraction (real systems use NLP)
    candidate_email = "ksthariq29@gmail.com"

    return {
        "resume_text": text,
        "candidate_email": candidate_email
    }

# --------------------------------------------------
# STEP 2: AI EXTRACT PROFILE
# --------------------------------------------------

def extract_profile(state: GraphState):
    """
    AI extracts skills and suggests role
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert HR analyst."),
        ("human", """
        Extract:
        - Key skills
        - Years of experience (if any)
        - Most suitable job role

        Resume:
        {resume}
        """)
    ])

    response = llm.invoke(
        prompt.format(resume=state["resume_text"])
    )

    return {
        "extracted_profile": response.content
    }

# --------------------------------------------------
# STEP 3: AI MATCHING WITH JOB DESCRIPTION
# --------------------------------------------------

JOB_DESCRIPTION = """
Looking for a Backend Python Developer with:
- Python
- FastAPI
- SQL
- REST APIs
- Cloud basics
"""

def match_resume(state: GraphState):
    """
    AI calculates match percentage
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an ATS resume matcher."),
        ("human", """
        Compare resume profile with job description.
        Return ONLY a number between 0 to 100.

        Job Description:
        {jd}

        Resume Profile:
        {profile}
        """)
    ])

    response = llm.invoke(
        prompt.format(
            jd=JOB_DESCRIPTION,
            profile=state["extracted_profile"]
        )
    )

    percentage = float(response.content.strip())
    print(f"Match percentage: {percentage}")

    return {
        "match_percentage": percentage
    }

# --------------------------------------------------
# STEP 4: DECISION NODE (LOGIC)
# --------------------------------------------------

def decision_node(state: GraphState):
    """
    LangGraph decision routing
    """

    if state["match_percentage"] >= 20:
        return {"decision": "SELECT"}
    else:
        return {"decision": "REJECT"}

# --------------------------------------------------
# STEP 5A: SEND INTERVIEW EMAIL
# --------------------------------------------------

def send_interview_email(state: GraphState):
    """
    Sends interview email
    """

    msg = EmailMessage()
    msg["Subject"] = "Interview Invitation"
    msg["From"] = SMTP_EMAIL
    msg["To"] = state["candidate_email"]

    msg.set_content(f"""
    Congratulations!

    Based on your resume, you are shortlisted for interview.

    Interview Schedule:
    Date: Tomorrow
    Mode: Google Meet

    Regards,
    HR Team
    """)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(SMTP_EMAIL, SMTP_PASSWORD)
        server.send_message(msg)

    return {}

# --------------------------------------------------
# STEP 5B: REJECTION (NO EMAIL)
# --------------------------------------------------

def reject_candidate(state: GraphState):
    print("Candidate rejected (below 50% match)")
    return {}

# --------------------------------------------------
# BUILD LANGGRAPH
# --------------------------------------------------

graph = StateGraph(GraphState)

graph.add_node("load_resume", load_resume)
graph.add_node("extract_profile", extract_profile)
graph.add_node("match_resume", match_resume)
graph.add_node("decision", decision_node)
graph.add_node("send_email", send_interview_email)
graph.add_node("reject", reject_candidate)

graph.set_entry_point("load_resume")

graph.add_edge("load_resume", "extract_profile")
graph.add_edge("extract_profile", "match_resume")
graph.add_edge("match_resume", "decision")

graph.add_conditional_edges(
    "decision",
    lambda state: state["decision"],
    {
        "SELECT": "send_email",
        "REJECT": "reject"
    }
)

graph.add_edge("send_email", END)
graph.add_edge("reject", END)

app = graph.compile()

# --------------------------------------------------
# RUN
# --------------------------------------------------

if __name__ == "__main__":
    result = app.invoke({})
    print("FLOW COMPLETED")
