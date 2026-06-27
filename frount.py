import streamlit as st
st.set_page_config(page_title="Flash 2.5 rag ",page_icon="💬",layout="centered")
st.title("RAG MODEL")
from rag2 import get_rag_response,process_uploaded_pdf

st.header("document setting")
uploaded_file=st.file_uploader("upload your file",type=["pdf", "txt", "pptx", "docx"])
if uploaded_file:
    st.success("uploading successful")
    with st.spinner("Processing document and generating vector index... 🧠"):
        retriever = process_uploaded_pdf(uploaded_file)
    user_query=st.text_input("kya info chiye bolo bus mai or tum 😘")
    if st.button("Send"):
        if user_query.strip:
            with st.spinner("Searching document... 🔍"):
                response=get_rag_response(retriever,user_query)
                
            st.write("AI hu")
            st.info(response)
    else:
        st.warning("kuch toh bol")

else:
    st.info("documnent de na")
    