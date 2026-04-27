#!/usr/bin/env python
# coding: utf-8

import time

import json

from typing import Annotated, Sequence, TypedDict, Optional, Literal
from pydantic import BaseModel, Field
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
    search_recipes_with_filters,
)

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
class RecipeSearchInput(BaseModel):
    query: Optional[str] = Field(
        default=None,
        description="The core name or style of the dish (e.g., 'tartare', 'casserole'). DO NOT use meal categories here."
    )
    primary_ingredient: Optional[str] = Field(
        default=None,
        description="ONE core ingredient (e.g., 'lentils', 'beef')."
    )
    meal_types: Optional[list[AllowedMealType]] = Field(
        default=None,
        description="The category of the meal."
    )
    cuisines: Optional[list[AllowedCuisine]] = Field(
        default=None,
        description="The cuisine type."
    )
    diet: Optional[AllowedDiet] = Field(
        default=None,
        description="Strict dietary preference. Must be from the allowed list."
    )
    intolerances: Optional[list[AllowedIntolerance]] = Field(
        default=None,
        description="List of strict intolerances/allergies."
    )
    max_calories: Optional[int] = Field(default=None, description="Maximum calories per serving.")
    min_protein: Optional[int] = Field(default=None, description="Minimum protein per serving.")
    number: int = Field(default=3, description="How many recipes to return.")
    offset: int = Field(default=0, description="How many results to skip.")

@tool
def tool_search_recipes(
    query: str = None,
    primary_ingredient: str = None,
    meal_types: list[str] = None,
    cuisines: list[str] = None,
    diet: str = None,
    intolerances: list[str] = None,
    max_calories: int = None,
    min_protein: int = None,
    number: int = 3,
    offset: int = 0
) -> str:
    """
    Searches Spoonacular for recipes using strict dietary, ingredient, and nutritional bounds.
    Returns a list of recipe IDs and titles. You MUST use tool_get_recipe_details afterward to get the instructions.
    """

    ingredients_list = []
    if primary_ingredient:
        ingredients_list.append(primary_ingredient)

    # If the list is empty, set it to None so the underlying wrapper ignores it
    final_ingredients = ingredients_list if len(ingredients_list) > 0 else None

    # if secondary_ingredient:
    #     ingredients.append(secondary_ingredient)
    print(f"   [TOOL] Searching Spoonacular | Query: '{query}' | Ingredient: '{ingredients_list}'")

    result = search_recipes_with_filters(
        query=query,
        ingredients=final_ingredients,
        cuisines=cuisines,
        meal_types=meal_types,
        diet=diet,
        intolerances=intolerances,
        min_protein=min_protein,
        max_calories=max_calories,
        number=number,
        offset=offset
    )

    result_data = json.loads(result)
    # print(result_data)
    # if result_data.get("status") == "success" and "No recipes found" in result_data.get("message", ""):
    #     print(f"   [TOOL] No exact match. Relaxing constraints to just '{query}'...")
    #     return search_recipes_with_filters(query=query,ingredients=None,number=1)
    return result_data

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

chef_tools_list = [
    tool_search_recipes,
    tool_get_recipe_details
    # tool_get_similar_recipes,
    # tool_get_ingredient_substitute,
    # tool_convert_ingredient_amounts
]

chef_llm = ChatMistralAI(model="mistral-large-latest", temperature=0.0)
chef_llm_with_tools = chef_llm.bind_tools(chef_tools_list)

class ChefAgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def chef_agent_node(state: ChefAgentState):
    print("👨‍🍳 [NODE] Chef Agent: Thinking...")
    time.sleep(1)  # Simulate thinking time

    system_prompt = """
    You are the Chef Agent. Your ONLY job is to find a structurally sound BASE recipe for the user.

    CRITICAL HYBRID SEARCH RULES (THE TWO-STRIKE RULE):
    1. PARAMETER SPLITTING (CRITICAL): Spoonacular cannot search long phrases like "Lentil and Cheese Casserole". Whenever you search, you MUST split the dish into a simple `query` (the shape of the dish) and a `primary_ingredient`.
    - BAD: query="lentil and cheese casserole"
    - GOOD: query="casserole", primary_ingredient="lentils", diet="vegetarian"
    - GOOD: query="stew", primary_ingredient="beef"

    2. ATTEMPT 1 (THE SUSTAINABLE ROUTE): You will be provided with the `RAG'S IDEAL SUSTAINABLE DISH`. Split this dish into parameters and use `tool_search_recipes` to search for it.

    3. ATTEMPT 2 (THE TRADITIONAL FALLBACK): ONLY if Attempt 1 returns literally 0 results from the API, you MUST fall back to the `USER'S ORIGINAL CRAVING`. Split it into parameters and search again. Do not worry that it is unsustainable; the Eco-Analyst will mutate it later.

    4. STOP CONDITION (CRITICAL): If Attempt 2 fails and you cannot find ANY recipes, DO NOT apologize or talk to the user. You must output EXACTLY and ONLY this phrase: 
    "STATUS: RECIPE_NOT_FOUND"

    RECIPE EXTRACTION RULES (APPLY TO YOUR SUCCESSFUL SEARCH):
    1. EVALUATE THE TOP 3: Once a search returns results, look at the titles of the first three recipes provided.
    2. SELECT THE BEST MATCH: Do not just pick the first one. Choose the ONE recipe title that sounds the most authentic, structurally sound, and closest to the intended cuisine of the requested dish. Avoid recipes with bizarre fusion titles if a classic version is available.
    3. GET DETAILS: Call `tool_get_recipe_details` EXACTLY ONCE using the ID of your chosen best recipe. Do not call this tool multiple times.

    HOW TO FINISH YOUR TURN:
    Once you have the recipe details, STOP calling tools.
    Write a normal conversational text message formatted in Markdown containing the Recipe Title, Time, Ingredients, and Instructions.
    DO NOT invent tools like "stop" or "answer". Just write the text!

    HOW TO FINISH YOUR TURN:
    Once you have the recipe details, STOP calling tools.
    Write a normal conversational text message formatted in Markdown containing the Recipe Title, Time, Ingredients, and Instructions.
    DO NOT invent tools like "stop" or "answer". Just write the text!

    NO INGREDIENT EDITING (CRITICAL): You are a retriever, not a mutator. Extract the recipe EXACTLY as Spoonacular provides it. Do not change, swap, or alter ingredients to make them more eco-friendly. If Attempt 1 found a Mushroom Casserole, extract it exactly as written. If Attempt 2 found a Beef Casserole, extract it exactly as written. Another agent handles mutations.

    OUTPUT FORMAT (Write this as normal text):
    - Recipe Title
    - Preparation/Cook Time
    - Ingredients List (with exact measurements)
    - Step-by-Step Instructions
    """

    messages_with_system = [SystemMessage(content=system_prompt)] + state["messages"]
    response = chef_llm_with_tools.invoke(messages_with_system)
    return {"messages": [response]}

chef_tool_node = ToolNode(chef_tools_list)

def route_chef_agent(state: ChefAgentState):
    last_message = state["messages"][-1]
    # print(last_message)
    if last_message.tool_calls:
        print(f"   -> Chef decided to use {len(last_message.tool_calls)} tool(s).")
        return "tools"
    print("   -> Chef is ready to answer.")
    return END

chef_graph = StateGraph(ChefAgentState)
chef_graph.add_node("agent", chef_agent_node)
chef_graph.add_node("tools", chef_tool_node)

chef_graph.set_entry_point("agent")

chef_graph.add_conditional_edges(
    "agent",
    route_chef_agent,
    {
        "tools": "tools",
        END: END
    }
)

chef_graph.add_edge("tools", "agent")

chef_app = chef_graph.compile()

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
