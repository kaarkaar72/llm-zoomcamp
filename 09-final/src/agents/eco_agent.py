#!/usr/bin/env python
# coding: utf-8

import json

from typing import Annotated, List, Sequence, TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from langchain_mistralai import ChatMistralAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END

from tools.spoonacular_tools import search_grocery_products, get_product_information
from tools.open_food_facts_tools import find_and_analyze_sustainable_brands

@tool
def tool_search_grocery_products(query: str, number: int = 3, offset: int = 0) -> str:
    """
    Maps a generic ingredient (e.g., 'oat milk') to specific commercial brand names.
    Returns product IDs and titles. Use this to find a specific product before getting its info.
    """
    print(f"   [TOOL] Searching grocery products for: '{query}'")
    return search_grocery_products(query, number, offset)

@tool
def tool_get_product_information(product_id: int) -> str:
    """
    Gets detailed context (ingredients, dietary badges, and macros) for a specific commercial grocery product using its ID.
    """
    print(f"   [TOOL] Fetching product info for ID: {product_id}")
    return get_product_information(product_id)

@tool
def tool_analyze_sustainable_brands(ingredient_name: str, user_location: str = "US", return_limit: int = 3) -> str:
    """
    Searches for popular brands of a generic ingredient, deeply analyzes their sustainability (carbon footprint, palm oil, eco-grade), and returns the top eco-friendly options.
    """
    print(f"   [TOOL] Analyzing sustainable brands for: '{ingredient_name}'")
    return json.dumps(find_and_analyze_sustainable_brands(ingredient_name, 20, return_limit, user_location))

eco_tools_list = [
    tool_search_grocery_products,
    tool_get_product_information,
    tool_analyze_sustainable_brands
]

class EcoAgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    ingredients_to_swap: List[str]
    api_data: str

eco_llm = ChatMistralAI(model="mistral-large-latest", temperature=0.0)
# eco_llm_with_tools = eco_llm.bind_tools(eco_tools_list)

class IngredientSwap(BaseModel):
    original_text: str = Field(description="The EXACT phrase from the recipe (e.g., 'rotini pasta')")
    api_search_term: str = Field(description="The normalized, 1-word search term (e.g., 'pasta')")
class ExtractionResult(BaseModel):
    swaps: list[IngredientSwap] = Field(description="List of ALL relevant non-staple ingredients to swap or brand-match. Do not limit to 3.")

eco_extractor_llm = eco_llm.with_structured_output(ExtractionResult)

def eco_extract_node(state: EcoAgentState):
    print("\n🌱 [NODE] Eco-Analyst: Identifying ingredients to swap...")

    input_text = state["messages"][-1].content
    # print(input_text)
    prompt = f"""
    You are a strict data extractor and search-term normalizer for the Open Food Facts database.
    Analyze the INPUT TEXT below, which contains a Chef's Recipe and a MUTATION MANDATE.
    Identify ALL relevant non-staple ingredients ACTUALLY LISTED IN THE RECIPE to upgrade to sustainable commercial brands or plant-based alternatives.

    CRITICAL RULES:
    1. CHECK THE RECIPE STATE (SHOPPER vs. MUTATOR):
       - Read the Chef's recipe. If the Chef ALREADY used the sustainable ingredients requested in the mandate, you are in SHOPPER MODE. Extract the main packaged ingredients to find brands for them.
       - If the Chef's recipe contains UNSUSTAINABLE ingredients, you are in MUTATOR MODE and MUST prioritize swapping them.
    2. ZERO TOLERANCE FOR ANIMAL PRODUCTS (CRITICAL): Scan the ENTIRE ingredient list. Regardless of the specific mandate, if the recipe contains ANY beef, lamb, pork, processed meats (e.g., pepperoni, bacon), poultry, eggs, or heavy dairy (like cheese or cream), you MUST extract them and mutate the `api_search_term` to a sustainable plant-based alternative.
    3. THE BLANK CANVAS RULE (NO FLAVOR CLASH): When mutating a base protein (like chicken or beef) into a plant-based alternative, you MUST specify "plain" or "unflavored" in your `api_search_term` (e.g., "plain tofu", "plain chickpeas", "unflavored seitan"). Do not search for pre-marinated items (like curry or BBQ) as they will clash with the recipe's spices.
    4. OBEY THE MUTATION MANDATE: Extract the unsustainable ingredient EXACTLY as written in the recipe, but change the `api_search_term` to the sustainable alternative.
    5. IGNORE KITCHEN STAPLES & RAW PRODUCE: To save processing time, DO NOT extract basic pantry staples (spices, salt, pepper, basic cooking oils, flour) or fresh, unprocessed produce (onions, garlic, fresh herbs) UNLESS you are mutating an unsustainable ingredient into them.
    6. TARGET PACKAGED GOODS: Focus on packaged, processed, or pantry items.
    7. NORMALIZE FOR SEARCH: The Open Food Facts API requires extremely broad, generic search terms. Strip away all adjectives, shapes, and measurements (except for the word "plain" as required by Rule 3).

    SEARCH TERM MAPPING EXAMPLES:
    - Normalizing (Shopper Mode): "rotini pasta" -> "pasta"
    - Mutating (Mandate: Swap beef for tofu): "grass-fed ground beef" -> "plain tofu"
    - Mutating (Hidden Meat Catch): "pepperoni slices" -> "plant-based sausage"
    - Mutating (Hidden Egg Catch): "1 large egg" -> "flax egg" or "aquafaba"
    - Mutating (Hidden Dairy Catch): "shredded cheddar cheese" -> "plant-based cheese"

    INPUT TEXT:
    {input_text}
    """
    result = eco_extractor_llm.invoke(prompt)
    print(f"   -> Ingredients targeted for mutation: {result.swaps}")

    return {"ingredients_to_swap": [swap.api_search_term for swap in result.swaps]}

# 4. Node 2: The API Executor (Pure Python, No LLM)
def eco_api_node(state: EcoAgentState):
    ingredients = state.get("ingredients_to_swap", [])
    print(f"🔍 [NODE] Eco-Analyst: Fetching live Open Food Facts data for {ingredients}...")

    api_results = []
    for item in ingredients:
        # Call your custom heuristic function directly! (Limiting to top 2 to save tokens)
        try:
            data = find_and_analyze_sustainable_brands(item, return_limit=2)
            api_results.append(f"Sustainable alternatives for '{item}':\n{json.dumps(data, indent=2)}")
        except Exception as e:
            api_results.append(f"Failed to fetch data for '{item}': {str(e)}")

    combined_api_data = "\n\n".join(api_results)
    return {"api_data": combined_api_data}

# 5. Node 3: The Rewriter (Final Generation)
def eco_rewrite_node(state: EcoAgentState):
    print("✍️ [NODE] Eco-Analyst: Rewriting recipe with sustainable brands...")

    input_text = state["messages"][-1].content
    api_data = state.get("api_data", "No API data found.")

    prompt = f"""
    You are a strict COPY-PASTE data processor. You are NOT a chef. You do NOT invent recipes. You do NOT add ingredients.

    You are provided with an <ORIGINAL_RECIPE> and a list of <MANDATORY_SWAPS>.

    CRITICAL RULES - READ CAREFULLY:
    1. COPY-PASTE ONLY: You must copy the <ORIGINAL_RECIPE> exactly as it is written.
    2. NO NEW INGREDIENTS: If an ingredient is NOT in the <ORIGINAL_RECIPE>, you are strictly forbidden from adding it. Do not add Beyond Meat, tomatoes, coconut oil, or anything else.
    3. CULINARY ADAPTATION (CRITICAL): If you swap raw meat for a plant-based protein (like lentils or beans), you MUST adjust the specific cooking instruction for that ingredient so the recipe still works.
    - Example: If the original recipe says "sauté raw beef for 5 minutes", and you swap it for lentils, you MUST specify "use canned/pre-cooked lentils and sauté for 5 minutes to heat through."
    - Do NOT tell the user to cook raw lentils for 5 minutes.
    - Only modify the steps directly affecting the swapped ingredient. Keep all other steps identical.
    4. Keep all other non-mutated instructions exactly the same.
    5. If you removed an ingredient from the recipe (like Beef), you MUST remove that word from the Recipe Title as well.
    6. TITLE: Rename the dish to "Sustainable [Original Title]".
    7. FLAVOR SAFETY: If the <MANDATORY_SWAPS> API data returns a heavily flavored product (like "Curry Chickpeas" or "BBQ Tofu"), you MUST ignore the flavor and write it into the recipe as the "plain" version of that brand to avoid clashing with the Chef's spices.

    <ORIGINAL_RECIPE>
    {input_text}
    </ORIGINAL_RECIPE>

    <MANDATORY_SWAPS>
    {api_data}
    </MANDATORY_SWAPS>

    OUTPUT FORMAT:
    # Sustainable [Original Title]
    [Copy the original Prep/Cook time]

    ### Ingredients
    [Copy the exact original ingredients list, applying ONLY the swaps from the API results. Do not add anything else.]

    ### Instructions
    [Copy the exact original instructions word-for-word.]

    ### Ecological Impact
    - [Briefly explain the specific swap made from the API results]
    """

    response = eco_llm.invoke(prompt)
    return {"messages": [response]}

# 6. Build and Compile the Straight-Line Graph
eco_graph = StateGraph(EcoAgentState)

eco_graph.add_node("extract", eco_extract_node)
eco_graph.add_node("api", eco_api_node)
eco_graph.add_node("rewrite", eco_rewrite_node)

# It flows in a perfect, unbreakable sequence
eco_graph.set_entry_point("extract")
eco_graph.add_edge("extract", "api")
eco_graph.add_edge("api", "rewrite")
eco_graph.add_edge("rewrite", END)

eco_app = eco_graph.compile()
