import streamlit as st
import requests
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="BMSCE Assistant",
    page_icon="🤖",
    layout="centered",  # 'centered' or 'wide'
    initial_sidebar_state="auto",
)

# --- Backend API URL ---
API_URL = "http://127.0.0.1:8000/ask"

# --- App Title and Description ---
st.title("🤖 BMSCE College Assistant")
st.caption("Your friendly AI guide to BMS College, powered by local models.")

# --- Chat History Management ---
if "messages" not in st.session_state:
    # Initialize with a welcome message
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I'm your BMSCE assistant. How can I help you today?"}
    ]

# --- Chat Interface ---

# Create a container for the chat history
# This makes it scrollable within a fixed height
chat_container = st.container(height=400)

# Display all messages from history inside the container
with chat_container:
    for message in st.session_state.messages:
        # Use st.chat_message to create chat bubbles
        with st.chat_message(message["role"], avatar="🧑‍💻" if message["role"] == "user" else "🤖"):
            st.markdown(message["content"])

# --- User Input Handling ---
if prompt := st.chat_input("What would you like to know?"):
    
    # 1. Add user message to history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with chat_container:
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(prompt)

    # 2. Get AI response and display it
    with chat_container:
        # Create a new chat message for the assistant
        with st.chat_message("assistant", avatar="🤖"):
            
            # Use an "empty" placeholder for the spinner and response
            # This is the key to making the spinner appear *in* the bubble
            response_placeholder = st.empty()
            
            # Show the spinner in the placeholder
            with response_placeholder.status("Thinking...", expanded=True):
                try:
                    # Define the JSON payload
                    payload = {"question": prompt}
                    
                    # Send the POST request
                    response = requests.post(API_URL, json=payload, timeout=60)
                    response.raise_for_status() # Raise an error for bad status codes
                    
                    answer = response.json().get("answer", "Sorry, I got an empty answer.")

                except requests.exceptions.HTTPError as err:
                    answer = f"Error from server: {err}"
                except requests.exceptions.ConnectionError:
                    answer = "Error: Could not connect to the backend API. Is the server running?"
                except Exception as e:
                    answer = f"An unexpected error occurred: {e}"

            # Once we have the answer, replace the spinner with the actual text
            response_placeholder.markdown(answer)
    
    # 3. Add AI's answer to the session state
    st.session_state.messages.append({"role": "assistant", "content": answer})