import os
import sqlite3

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()
DB = "progress.db"


def db(query, params=()):
    con = sqlite3.connect(DB)
    with con:
        con.execute("CREATE TABLE IF NOT EXISTS progress (topic TEXT PRIMARY KEY, status TEXT)")
        rows = con.execute(query, params).fetchall()
    con.close()
    return rows


def build_agent(resume, jd):
    llm = ChatGroq(model=os.getenv("GROQ_MODEL"), temperature=0.2)
    profile = f"RESUME:\n{resume[:6000]}\n\nJOB DESCRIPTION:\n{jd[:4000]}"

    def ask(task):
        return llm.invoke(f"{task}\n\n{profile}").content

    @tool
    def skill_gap() -> str:
        """Resume aur job description compare karke missing skills batata hai."""
        return ask("Matching aur missing skills ki chhoti list do. Sirf resume mein likhi baaton par bharosa karo.")

    @tool
    def interview_questions(topic: str) -> str:
        """Kisi topic par is job ke hisaab se interview questions banata hai."""
        return ask(f"Topic '{topic}' par 5 interview questions aur chhote jawab hints do.")

    @tool
    def study_plan(days: int) -> str:
        """Diye gaye dinon ka study plan banata hai."""
        return ask(f"Missing skills ke liye {days} din ka simple study plan do.")

    @tool
    def save_progress(topic: str, status: str) -> str:
        """Kisi topic ki progress save karta hai, jaise status 'done' ya 'pending'."""
        db("INSERT OR REPLACE INTO progress VALUES (?, ?)", (topic.lower(), status))
        return f"Saved: {topic} = {status}"

    @tool
    def get_progress() -> str:
        """Ab tak ki saved progress dikhata hai."""
        rows = db("SELECT topic, status FROM progress")
        return "\n".join(f"{t}: {s}" for t, s in rows) or "Abhi kuch save nahi hai."

    tools = [skill_gap, interview_questions, study_plan, save_progress, get_progress]
    llm_with_tools = llm.bind_tools(tools)

    def think(state: MessagesState):
        system = SystemMessage(
            "Tum placement prep assistant ho. Zarurat ke hisaab se tools use karo. "
            "User ki bhasha mein jawab do. Tool ka poora kaam ka result user ko dikhao."
        )
        return {"messages": [llm_with_tools.invoke([system] + state["messages"])]}

    # Graph: agent sochta hai -> tool chalata hai -> wapas sochta hai
    graph = StateGraph(MessagesState)
    graph.add_node("agent", think)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


def run_agent(agent, history, question):
    messages = history + [HumanMessage(question)]
    result = agent.invoke({"messages": messages}, {"recursion_limit": 12})["messages"]
    used = [c["name"] for m in result[len(messages):] for c in getattr(m, "tool_calls", [])]
    return result, used
