import asyncio

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from mcp_use import MCPAgent, MCPClient
import os

async def run_memory_chat():
    """run a chat using mcp agent built in conversation memory"""
    load_dotenv()
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

    config_file = "server/weather.json"

    print("initializing mcp agent")

    client = MCPClient.from_config_file(config_file)
    llm = ChatGroq(model="qwen/qwen3-32b")

    agent = MCPAgent(
        llm=llm,
        client=client,
        max_steps=15,
        memory_enabled=True,
    )

    print("\n===== Interactive MCP Chat =====")
    print("Type 'exit' or 'quit' to end the conversation")
    print("Type 'clear' to clear conversation history")
    print("==================================\n")


    try:
        while True:
            user_input = input("\nYou: ")

            if user_input.lower() in ["exit", "quit"]:
                print("Exiting...")
                break
            elif user_input.lower() == "clear":
                agent.clear_conversation_history()
                print("Conversation history cleared")

             # Get response from agent
            print("\nAssistant: ", end="", flush=True)


            try:
                response = await agent.run(user_input)
                print(f"\nAssistant: {response}")

            except Exception as e:
                print(f"\nError: {e}")
    finally:
        if client and client.sessions:
            await client.close_all_sessions()    


if __name__ == "__main__":
    asyncio.run(run_memory_chat())