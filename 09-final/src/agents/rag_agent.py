#!/usr/bin/env python
# coding: utf-8

import os
from qdrant_client import QdrantClient, models

from pydantic import BaseModel, Field

from typing import Annotated, Sequence, TypedDict, Optional
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_mistralai import ChatMistralAI
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END

load_dotenv()

COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "sustainable-eating-kb2")

def orchestrated_rrf_search(query: str, doc_types: list[str], limit: int = 5) -> list[models.ScoredPoint]:
    query_filter = None
    qdrant_client = QdrantClient(url=os.environ.get("QDRANT_URL"),
                                 api_key=os.environ.get("QDRANT_API_KEY"),)
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=models.Document(text=query, model="jinaai/jina-embeddings-v2-small-en"),
                using="jina-small",
                filter=query_filter,
                limit=(5 * limit),
            ),
            models.Prefetch(
                query=models.Document(text=query, model="Qdrant/bm25"),
                using="bm25",
                filter=query_filter,
                limit=(5 * limit),
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        with_payload=True,
        limit=limit
    )
    return results.points

@tool
def qdrant_retriever_tool(query: str) -> str:
    """
    This tool searches the local vector database for sustainable food guidelines,
    carbon footprint data, and cookbook information.
    """
    chunks = orchestrated_rrf_search(query=query, doc_types=[], limit=3)
    if not chunks:
        return "No relevant documents found in the local database."
    context_texts = []
    for i,point in enumerate(chunks):
        chunk_text = point.payload.get('chunk', '')
        doc_type = point.payload.get('doc_type', 'unknown')
        context_texts.append(f"--- Document {i+1} ({doc_type}) ---\n{chunk_text}\n")
    joined_context = "\n".join(context_texts)
    return joined_context

rag_tools = [qdrant_retriever_tool]
from pydantic import BaseModel, Field

class RagOutput(BaseModel):
    policy_rules: str = Field(description="3 concise bullet points of sustainability rules.")
    ideal_sustainable_dish: str = Field(description="If the user asked for an unsustainable dish (e.g., 'beef casserole'), provide the name of the ideal sustainable alternative to search for (e.g., 'lentil casserole'). Keep it to 1-3 words. If the user's dish is already sustainable, just output their dish name.")
    mutation_mandate: Optional[str] = Field(default="", description="The specific ingredient swaps needed (e.g., 'Swap beef for lentils').")
    sustainability_warning: Optional[str] = Field(default="", description="Explanation of why the dish was changed.")

llm = ChatMistralAI(model="mistral-large-latest", temperature=0.0)
rag_llm_with_tools = llm.bind_tools(rag_tools)
rag_llm_structured = llm.with_structured_output(RagOutput)

class RagAgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

#LLM Node
def rag_agent_node(state: RagAgentState):
    print("🤖 [NODE] RAG Agent: Thinking...")

    # 1. Define the strict RAG persona and rules
    system_prompt = """
    You are the RAG Policy Agent for a Sustainable Food system.
    Your job is to evaluate the user's food request against the `qdrant_retriever_tool` documents.

    CRITICAL RULES:
    1. EVALUATE: Do the documents say the user's requested ingredients (e.g., beef, lamb) are highly unsustainable?
    2. PIVOT: If YES, change the dish to a sustainable alternative found in the documents (e.g., swap beef stew for lentil stew).
    3. APPROVE: If NO, keep the user's requested dish.
    4. NO RECIPES: YOU ARE FORBIDDEN FROM WRITING RECIPES or cooking instructions.
    """

    # 2. Prepend the SystemMessage to the current conversation state
    messages_with_system = [SystemMessage(content=system_prompt)] + state["messages"]

    # 3. Invoke the LLM with the full context + tools
    response = rag_llm_with_tools.invoke(messages_with_system)
    if response.tool_calls:
        return {"messages": [response]}
    # 4. Return the LLM's response to be appended to the state
    print("   -> RAG Agent finished searching. Formatting JSON output...")
    final_result: RagOutput = rag_llm_structured.invoke(messages_with_system)
    json_string = final_result.model_dump_json()

    from langchain_core.messages import AIMessage
    return {"messages": [AIMessage(content=json_string)]}

#Tool Node
rag_tool_node = ToolNode(rag_tools)

def route_rag_agent(state: RagAgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        print("   -> Agent decided to use a tool.")
        return "tools"
    print("   -> Agent is ready to answer.")
    return END

rag_graph = StateGraph(RagAgentState)
rag_graph.add_node("agent", rag_agent_node)
rag_graph.add_node("tools", rag_tool_node)

rag_graph.set_entry_point("agent")

rag_graph.add_conditional_edges(
    "agent",
    route_rag_agent,
    {
        "tools": "tools",
        END: END
    }
)

rag_graph.add_edge("tools", "agent")

rag_app = rag_graph.compile()

# from IPython.display import Image, display
# display(Image(app.get_graph().draw_mermaid_png()))

# from langchain_core.messages import HumanMessage

# inputs = {"messages": [HumanMessage(content="What does the cookbook say about the carbon footprint of meat?")]}

# final_state = rag_app.invoke(inputs)
# final_message = final_state["messages"][-1].content

# print("\nFINAL ANSWER:")
# if isinstance(final_message, list):
#     # Stitch the text and citations together
#     clean_text = ""
#     for block in final_message:
#         if block.get("type") == "text":
#             clean_text += block.get("text", "")
#         elif block.get("type") == "reference":
#             refs = ", ".join(block.get("reference_ids", []))
#             clean_text += f" [{refs}]"
#     print(clean_text)
# else:
#     # If it's just a normal string
#     print(final_message)
