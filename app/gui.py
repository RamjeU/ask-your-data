import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Ask Your Data", page_icon="🧠", layout="wide")

st.title("🧠 Ask Your Data (RAG)")

# --- SIDEBAR: File Upload ---
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
    
    if uploaded_file is not None:
        if st.button("Process PDF"):
            with st.spinner("Ingesting Data... (This may take a moment)"):
                # Send file to backend
                files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
                response = requests.post(f"{API_URL}/upload", files=files)
                
                if response.status_code == 200:
                    st.success("✅ Knowledge Base Updated!")
                    st.session_state.messages = [] # Reset chat on new file
                else:
                    st.error(f"Failed: {response.text}")

    st.divider()
    st.markdown("Powered by **Llama 3.2** & **PGVector**")

# --- CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input
if prompt := st.chat_input("Ask a question about your PDF..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Prepare Context (Simple history string)
    history_str = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages[-4:]])

    try:
        with st.spinner("Thinking..."):
            payload = {"question": prompt, "history": history_str}
            response = requests.post(f"{API_URL}/chat", json=payload)
            
            if response.status_code == 200:
                data = response.json()
                answer = data.get("answer", "")
                sources = data.get("sources", [])
                
                with st.chat_message("assistant"):
                    st.markdown(answer)
                    if sources:
                        with st.expander("📚 Sources"):
                            for s in sources:
                                st.caption(f"Page {s['page']}: {s['snippet']}...")
                
                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                st.error("Error from API")
    except Exception as e:
        st.error(f"Connection Error: {e}")