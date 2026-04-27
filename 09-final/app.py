import streamlit as st
import uuid
from langchain_core.messages import HumanMessage

# --- IMPORT YOUR COMPILED GRAPH ---
from main import master_app 

# 1. Page Configuration
st.set_page_config(
    page_title="Sustainable Chef AI", 
    page_icon="🌱", 
    layout="centered"
)

# 2. Minimal Sidebar for Resets
with st.sidebar:
    st.header("🌱 Sustainable Chef")
    st.markdown("Ask for a recipe, and our AI agents will automatically pivot unsustainable ingredients (like beef or heavy dairy) to eco-friendly alternatives.")
    st.markdown("---")
    
    # Simple App-Level Reset
    if st.button("🔄 Start Fresh", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4()) # Gives LangGraph a blank slate
        st.rerun()

st.title("🌱 Sustainable Chef AI")

# 3. Initialize Session State (Memory)
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# 4. Display Previous Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 5. Handle User Input
if prompt := st.chat_input("E.g., I want to make a hearty beef and cheese casserole."):
    
    # Display the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 6. Run the AI Agents
    with st.chat_message("assistant"):
        
        # The expanding status box is perfect for showing off the multi-agent flow!
        with st.status("🧠 Orchestrator analyzing intent...", expanded=True) as status:
            
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            inputs = {
                "standalone_query": prompt, 
                "messages": [HumanMessage(content=prompt)]
            }
            
            final_answer = ""
            
            # Stream the graph execution step-by-step
            for event in master_app.stream(inputs, config):
                for node_name, node_data in event.items():
                    
                    if node_name == "orchestrator_node":
                        st.write("✔️ Orchestrator routed the request.")
                        status.update(label="⚙️ Executing Agent Pipeline...")
                        
                    elif node_name == "call_rag_node":
                        st.write("✔️ RAG Agent evaluated sustainability policies.")
                        
                    elif node_name == "call_chef_node":
                        st.write("✔️ Chef Agent fetched the base recipe.")
                        
                    elif node_name == "call_eco_node":
                        status.update(label="🌱 Eco-Analyst mutating recipe & fetching brands...")
                        st.write("✔️ Eco-Analyst sourced Open Food Facts data.")
                        
                    elif node_name == "call_modifier_node":
                        status.update(label="🌶️ Sous-Chef tweaking the recipe...")
                        st.write("✔️ Modifier applied your requested changes.")
                    elif node_name == "call_web_scraper_node":
                        status.update(label="🕸️ Web Scraper gathering additional context...")
                        st.write("✔️ Web Scraper found extra insights from the web.")
                    elif node_name == "synthesizer_node":
                        status.update(label="✍️ Synthesizing final response...")
                        st.write("✔️ Final formatting complete.")
                        final_answer = node_data.get("final_answer", "")
            
            status.update(label="✅ Complete!", state="complete", expanded=False)
        
        # 7. Display the Final Recipe/Answer
        if not final_answer:
            # Fallback just in case the stream missed the final key
            final_state = master_app.get_state(config).values
            final_answer = final_state.get("final_answer", "Sorry, I encountered an error.")
            
        st.markdown(final_answer)
        
    # 8. Save the AI's response to the UI session state
    st.session_state.messages.append({"role": "assistant", "content": final_answer})