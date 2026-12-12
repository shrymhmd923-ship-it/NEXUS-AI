
import streamlit as st

st.set_page_config(
    page_title="NEXUS TEST",
    page_icon="🤖"
)

st.title("NEXUS AI 🚀")

st.success("The interface is working!")

name = st.text_input("What is your name?")

if name:
    st.write(f"Welcome {name}!")
