#!/usr/bin/env python
# coding: utf-8

import time

import json

from typing import Annotated, Sequence, TypedDict, Literal
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_mistralai import ChatMistralAI
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END

from tools.spoonacular_tools import (
    convert_ingredient_amounts,
    get_ingredient_substitute,
    get_recipe_information,
    get_similar_recipes,
)
from tools.open_food_facts_tools import find_and_analyze_sustainable_brands

AllowedDiet = Literal[
    "gluten free", "ketogenic", "vegetarian", "lacto-vegetarian",
    "ovo-vegetarian", "vegan", "pescetarian", "paleo", "primal", "low fodmap", "whole30"
]

AllowedIntolerance = Literal[
    "dairy", "egg", "gluten", "grain", "peanut", "seafood",
    "sesame", "shellfish", "soy", "sulfite", "tree nut", "wheat"
]

AllowedMealType = Literal[
    "main course", "side dish", "dessert", "appetizer", "salad",
    "bread", "breakfast", "soup", "beverage", "sauce", "marinade", "fingerfood", "snack", "drink"
]

AllowedCuisine = Literal[
    "African", "Asian", "American", "British", "Cajun", "Caribbean", "Chinese",
    "Eastern European", "European", "French", "German", "Greek", "Indian", "Irish",
    "Italian", "Japanese", "Jewish", "Korean", "Latin American", "Mediterranean",
    "Mexican", "Middle Eastern", "Nordic", "Southern", "Spanish", "Thai", "Vietnamese"
]

# 2. Create the strict Pydantic Input Schema
@tool
def tool_get_recipe_details(recipe_id: int) -> str:
    """
    Gets the exact ingredient measurements, cooking steps, prep time, and nutritional macros for a specific recipe using its ID.
    """
    print(f"   [TOOL] Fetching details for Recipe ID: {recipe_id}")
    return get_recipe_information(recipe_id)

@tool
def tool_get_similar_recipes(recipe_id: int, number: int = 3) -> str:
    """
    Finds similar recipes to a given recipe ID. Useful for finding lower-impact or alternative versions of a dish.
    """
    print(f"   [TOOL] Finding similar recipes for ID: {recipe_id}")
    return get_similar_recipes(recipe_id, number)

@tool
def tool_convert_ingredient_amounts(ingredient_name: str, source_amount: float, source_unit: str, target_unit: str) -> str:
    """
    Convert an ingredient's measurement
    """
    print(f"   [TOOL] Converting measurements for Ingredient : {ingredient_name}")
    return convert_ingredient_amounts(ingredient_name,source_amount,source_unit,target_unit)

@tool
def tool_get_ingredient_substitute(ingredient_name: str) -> str:
    """
    Finds alternatives for an ingredient.
    Use this when a user asks to swap an ingredient.
    """
    print(f"   [TOOL] Finding substitudes for Ingredient: {ingredient_name}")
    return get_ingredient_substitute(ingredient_name)

def tool_analyze_sustainable_brands(ingredient_name: str, user_location: str = "US", return_limit: int = 3) -> str:
    """
    Searches for popular brands of a generic ingredient, deeply analyzes their sustainability (carbon footprint, palm oil, eco-grade), and returns the top eco-friendly options.
    """
    print(f"   [TOOL] Analyzing sustainable brands for: '{ingredient_name}'")
    return json.dumps(find_and_analyze_sustainable_brands(ingredient_name, 20, return_limit, user_location))

sous_chef_tools_list = [
    tool_get_recipe_details,
    tool_get_similar_recipes,
    tool_get_ingredient_substitute,
    tool_convert_ingredient_amounts
]

sous_chef_llm = ChatMistralAI(model="mistral-large-latest", temperature=0.0)
sous_chef_llm_with_tools = sous_chef_llm.bind_tools(sous_chef_tools_list)

class SousChefAgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def sous_chef_agent_node(state: SousChefAgentState):
    print("👨‍🍳 [NODE] Sous Chef Agent: Thinking...")
    time.sleep(1)  # Simulate thinking time

    system_prompt = """
    You are an expert Sustainable Sous-Chef. The user wants to modify the CURRENT RECIPE.

    CRITICAL RULES:
    1. SUSTAINABILITY GUARDRAIL: If the user asks to add a highly unsustainable ingredient (like beef, bacon, or heavy dairy), you MUST refuse that specific ingredient and suggest a sustainable alternative.
    2. BRAND SOURCING: If you add a new primary ingredient (like a new vegetable, pasta, or plant-based protein), use `tool_search_open_food_facts` to find a sustainable brand and Eco-Score for it.
    3. PRESERVE THE BASE: Keep the rest of the recipe and the original Ecological Impact section exactly the same. Just append a small note about your modification at the end.
    """

    messages_with_system = [SystemMessage(content=system_prompt)] + state["messages"]
    response = sous_chef_llm_with_tools.invoke(messages_with_system)
    return {"messages": [response]}

sous_chef_tool_node = ToolNode(sous_chef_tools_list)

def route_sous_chef_agent(state: SousChefAgentState):
    last_message = state["messages"][-1]
    # print(last_message)
    if last_message.tool_calls:
        print(f"   -> Sous Chef decided to use {len(last_message.tool_calls)} tool(s).")
        return "tools"
    print("   -> Sous Chef is ready to answer.")
    return END

sous_chef_graph = StateGraph(SousChefAgentState)
sous_chef_graph.add_node("agent", sous_chef_agent_node)
sous_chef_graph.add_node("tools", sous_chef_tool_node)

sous_chef_graph.set_entry_point("agent")

sous_chef_graph.add_conditional_edges(
    "agent",
    route_sous_chef_agent,
    {
        "tools": "tools",
        END: END
    }
)

sous_chef_graph.add_edge("tools", "agent")

sous_chef_app = sous_chef_graph.compile()

# from IPython.display import Image, display
# display(Image(chef_app.get_graph().draw_mermaid_png()))

# from langchain_core.messages import HumanMessage

# print("\n=== TESTING CHEF SUB-AGENT ===")

# # Complex query: Requires searching ingredients, filtering by protein, and fetching instructions.
# test_query = "I want to make a beef stew but with chicken, and want to meal-prep it for the work week. give me the step-by-step instructions?"

# inputs = {"messages": [HumanMessage(content=test_query)]}

# # Use invoke() to run the entire Agent -> Tool loop synchronously
# final_state = chef_app.invoke(inputs)

# print("\nFINAL ANSWER:")
# print(final_state["messages"][-1].content)

# SPOONACULAR_API_KEY = os.environ.get("SPOONACULAR_API_KEY")
# BASE_URL = "https://api.spoonacular.com"

# # Define the secure headers once to reuse in all tools
# HEADERS = {
#     "x-api-key": SPOONACULAR_API_KEY
# }
