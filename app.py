import streamlit as st
from pypdf import PdfReader

from agent import build_agent, run_agent

st.set_page_config(page_title="Placement Prep Agent")
st.title("Placement Prep Agent")

pdf = st.file_uploader("Resume (PDF)", type="pdf")
jd = st.text_area("Job description paste karo")

if not (pdf and jd.strip()):
    st.info("Resume aur job description dono do.")
    st.stop()

resume = "\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
if not resume.strip():
    st.error("Resume mein text nahi mila (shayad scanned PDF hai).")
    st.stop()

st.session_state.setdefault("history", [])
st.session_state.setdefault("chat", [])

for role, text in st.session_state.chat:
    st.chat_message(role).write(text)

question = st.chat_input("Jaise: mujhme kaunsi skills missing hain?")
if question:
    st.chat_message("user").write(question)
    try:
        with st.spinner("Agent kaam kar raha hai..."):
            messages, used = run_agent(build_agent(resume, jd), st.session_state.history, question)
    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()
    answer = messages[-1].content
    if used:
        answer = f"*Tools chale: {', '.join(used)}*\n\n{answer}"
    st.chat_message("assistant").write(answer)
    st.session_state.history = messages
    st.session_state.chat += [("user", question), ("assistant", answer)]
