import asyncio
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

load_dotenv()

client = MultiServerMCPClient(
    {
        "math": {
            "command": "python",
            "args": ["src/mcp/math_server.py"],
            "transport": "stdio",
        },
        "weather": {
            "command": "python",
            "args": ["src/mcp/weather.py"],
            "transport": "stdio",
        },
    }
)

async def get_tools():
    return await client.get_tools()

def render_messages(messages):
    for msg in messages:
        if isinstance(msg, HumanMessage):
            st.chat_message("user").write(msg.content)

        elif isinstance(msg, ToolMessage):
            st.chat_message("tool").write(f"**{msg.name} →** {msg.content}")

        elif isinstance(msg, AIMessage):
            if msg.content.strip():
                st.chat_message("assistant").write(msg.content)
            if "tool_calls" in msg.additional_kwargs:
                st.json(msg.additional_kwargs["tool_calls"])

async def main():
    tools = await get_tools()
    llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))
    agent = create_react_agent(llm, tools)

    st.title("⚡ Using MCP Tools")

    user_choice = st.selectbox("Choose a tool:", ["Math tool query", "Weather query"])

    if user_choice == "Math tool query":
        st.write("Try this: `what's (3 + 5) x 12?`")
        user_input = st.chat_input("Enter your query for Math tool")
        if user_input:
            result = await agent.ainvoke({"messages": [HumanMessage(content=user_input)]})
            render_messages(result["messages"])

    elif user_choice == "Weather query":
        st.write("Try this: `what is the weather in NYC?`")
        user_input = st.chat_input("Enter your query for Weather tool")
        if user_input:
            result = await agent.ainvoke({"messages": [HumanMessage(content=user_input)]})
            render_messages(result["messages"])

if __name__ == "__main__":
    asyncio.run(main())
