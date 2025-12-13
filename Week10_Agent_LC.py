# Week10_Integrated_Agent.py
# Simple, reliable integration – no agents, no ReAct

import os
from langchain_groq import ChatGroq
from RAG_tool_module import rag_query_tool
from Weather_tool import get_current_weather

# LLM (used only when RAG does not know)
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0
)

def unified_agent(user_query: str):
    q = user_query.lower()

    # 1. Weather routing
    if "weather" in q or "temperature" in q or "humidity" in q:
        return get_current_weather(user_query)

    # 2. Try RAG for PDF questions
    rag_answer = rag_query_tool(user_query)

    if rag_answer != "I Don't Know. The information is not available in the provided documents.":
        return rag_answer

    # 3. If not found in PDF → use LLM general answer
    llm_output = llm.invoke(user_query)
    return llm_output.content


def main():
    print("\n======= WEEK 10 INTEGRATED AGENT READY =======\n")
    print("Ask anything about your PDFs or weather.\n")

    while True:
        user = input("USER: ").strip()
        if user.lower() in ("exit", "quit", "bye"):
            break

        answer = unified_agent(user)
        print("\nAGENT:", answer, "\n")


if __name__ == "__main__":
    main()


# # Week10_Agent_LC.py — FINAL WORKING VERSION
# import os
# from langchain_groq import ChatGroq
# from langchain.agents import AgentExecutor
# from langchain.agents.react.agent import create_react_agent
# from langchain.prompts import PromptTemplate

# from RAG_tool_module import rag_tool
# from Weather_tool import weather_tool


# # ------------------------------------------------------------
# # Tools
# # ------------------------------------------------------------
# tools = [rag_tool, weather_tool]
# tool_names = ", ".join([t.name for t in tools])  # comma-separated list


# # ------------------------------------------------------------
# # Key checks
# # ------------------------------------------------------------
# if not os.getenv("GROQ_API_KEY"):
#     raise RuntimeError("ERROR: GROQ_API_KEY missing!")

# if not os.getenv("WEATHER_API_KEY"):
#     print("WARNING: WEATHER_API_KEY missing — weather tool may not work.")


# # ------------------------------------------------------------
# # LLM
# # ------------------------------------------------------------
# llm = ChatGroq(
#     groq_api_key=os.getenv("GROQ_API_KEY"),
#     model="llama-3.1-8b-instant",
#     temperature=0
# )


# # ------------------------------------------------------------
# # Correct ReAct Prompt
# # MUST include: input, agent_scratchpad, tools, tool_names
# # ------------------------------------------------------------
# react_prompt = PromptTemplate(
#     input_variables=["input", "agent_scratchpad", "tools", "tool_names"],
#     template="""
# You are a strict ReAct agent.

# ### IMPORTANT RULES
# 1. When you need to use a tool, follow EXACT formatting:

# Thought: I should use a tool.
# Action: <tool_name>
# Action Input: <plain string>

# 2. When a tool returns an answer:
#    - DO NOT think again.
#    - DO NOT generate another Thought.
#    - DO NOT call another tool.
#    - Immediately respond:

# Final Answer: <tool_output>

# 3. If the tool returns:
#    "I Don't Know. The information is not available in the provided documents."
#    then output exactly:

# Final Answer: I Don't Know. The information is not available in the provided documents.

# 4. NEVER continue reasoning after a tool finishes.

# ---

# AVAILABLE TOOLS:
# {tools}

# TOOL NAMES:
# {tool_names}

# User question: {input}

# {agent_scratchpad}

# Final Answer:
# """
# )



# # ------------------------------------------------------------
# # Create Agent
# # ------------------------------------------------------------
# agent = create_react_agent(
#     llm=llm,
#     tools=tools,
#     prompt=react_prompt
# )

# agent_executor = AgentExecutor(
#     agent=agent,
#     tools=tools,
#     verbose=True,
#     handle_parsing_errors=True,
#     max_iterations=6
# )


# # ------------------------------------------------------------
# # MAIN LOOP
# # ------------------------------------------------------------
# def main():
#     print("\n======== AGENT READY ========\n")

#     tools_text = "\n".join([f"- {t.name}: {t.description}" for t in tools])

#     while True:
#         q = input("USER: ").strip()

#         if q.lower() in ["exit", "quit", "bye"]:
#             print("Goodbye!")
#             break

#         try:
#             # MUST supply all PromptTemplate variables
#             result = agent_executor.invoke({
#                 "input": q,
#                 "agent_scratchpad": "",
#                 "tools": tools_text,
#                 "tool_names": tool_names
#             })

#             print("\nAGENT:", result.get("output") or result, "\n")

#         except Exception as e:
#             print("ERROR:", e)
#             print()


# if __name__ == "__main__":
#     main()
