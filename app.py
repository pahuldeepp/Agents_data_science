import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMMathChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
from langchain.agents import initialize_agent, AgentType
from langchain.callbacks import StreamlitCallbackHandler

### set up the Streamlit app
st.set_page_config(page_title="Text to Math Solver and Data Search Assistant", page_icon="🤖")

st.title("Text to Math Solver and Data Search Assistant (Groq Gemma2)")

# Sidebar API key
groq_api_key = st.sidebar.text_input("Groq API Key", type="password")
if not groq_api_key:
    st.info("Please add your Groq API Key to the sidebar")
    st.stop()

# LLM model
llm = ChatGroq(model_name="llama-3.1-8b-instant", api_key=groq_api_key)

# Wikipedia tool
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    func=wikipedia_wrapper.run,
    name="Wikipedia",
    description="Useful for when you need to answer questions about general or current knowledge."
)

# Math tool
math_chain = LLMMathChain.from_llm(llm=llm)
calculator = Tool(
    func=math_chain.run,
    name="Calculator",
    description="A tool for solving math problems. Only use this when a calculation is needed."
)

# Prompt for reasoning tool
prompt = """
You are a helpful assistant that can answer questions about current events and calculate math problems. 
Think step by step logically before answering.

Question: {question}
Answer:
"""

prompt_template = PromptTemplate(
    input_variables=["question"],
    template=prompt
)

# Reasoning tool
chain = LLMChain(llm=llm, prompt=prompt_template)
reasoning_tool = Tool(
    func=chain.run,
    name="Reasoning",
    description="A tool for answering logical and reasoning questions."
)

# Initialize the agent
assistant_agent = initialize_agent(
    tools=[wikipedia_tool, calculator, reasoning_tool],
    llm=llm,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    max_iterations=3,
    early_stopping_method="generate",
    handle_parsing_errors=True
)

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "How can I help you today?"}
    ]

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Function to generate response
def generate_response(user_question):
    response = assistant_agent.run(user_question)
    return response

# User input
user_question = st.text_area("Ask a question about current events or math")
if st.button("Find my answer"):
    if user_question:
        with st.spinner("Thinking..."):
            st.session_state.messages.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.write(user_question)

            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            response = assistant_agent.run(user_question, callbacks=[st_cb])

            st.session_state.messages.append({"role": "assistant", "content": response})
            st.write("### Response ###")
            st.write(response)
    else:
        st.warning("Please enter a question")
