import os
import time
import requests
import json
import asyncio
from dotenv import load_dotenv
load_dotenv()

SPOONACULAR_API_KEY = os.environ.get("SPOONACULAR_API_KEY")
BASE_URL = "https://api.spoonacular.com"

# Define the secure headers once to reuse in all tools
HEADERS = {
    "x-api-key": SPOONACULAR_API_KEY
}



def search_recipes_with_filters(
    query: str = None, 
    cuisines: list[str] = None,
    ingredients: list[str] = None, 
    diet: str = None, 
    intolerances: list[str] = None,
    meal_types: list[str] = None,
    min_calories: int = None,
    max_calories: int = None, 
    min_protein: int = None,
    max_protein: int = None,
    min_carbs: int = None,
    max_carbs: int = None,
    min_fat: int = None,
    max_fat: int = None,
    number: int = 3,
    offset: int = 0
) -> str:
    """Tool 1: Finds recipes using strict dietary, ingredient, and min/max nutritional bounds."""
    url = f"{BASE_URL}/recipes/complexSearch"

    # Base parameters
    params = {
        "number": number,
        "offset": offset,
        "fillIngredients": "true",
        "instructionsRequired": "true"
    }

    # Dynamically add filters if the LLM provided them
    if query: params["query"] = query
    if ingredients: params["includeIngredients"] = ",".join(ingredients)
    if diet: params["diet"] = diet
    if intolerances: params["intolerances"] = ",".join(intolerances)
    if meal_types: params["mealTypes"] = ",".join(meal_types)
    if cuisines: params["cuisine"] = ",".join(cuisines)
    
    # Calories
    if min_calories: params["minCalories"] = min_calories
    if max_calories: params["maxCalories"] = max_calories

    # Protein
    if min_protein: params["minProtein"] = min_protein
    if max_protein: params["maxProtein"] = max_protein

    # Carbs
    if min_carbs: params["minCarbs"] = min_carbs
    if max_carbs: params["maxCarbs"] = max_carbs

    # Fat
    if min_fat: params["minFat"] = min_fat
    if max_fat: params["maxFat"] = max_fat

    try:
        response = requests.get(url, headers=HEADERS, params=params)
        response.raise_for_status()
        raw_data = response.json().get("results", [])

        recipes = []
        for item in raw_data:
            recipes.append({
                "recipe_id": item["id"],
                "title": item["title"],
                "used_ingredients": [ing["name"] for ing in item.get("usedIngredients", [])],
                "missing_ingredients": [ing["name"] for ing in item.get("missedIngredients", [])]
            })

        if not recipes:
            return json.dumps({"status": "success", "message": "No recipes found matching these exact criteria. Try relaxing the filters."})

        return json.dumps({"status": "success", "recipes": recipes})
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


# In[94]:


import re

def get_recipe_information(recipe_id: int) -> str:
    """Tool 2: Gets exact measurements, macros, and instructions for a recipe."""
    url = f"{BASE_URL}/recipes/{recipe_id}/information"
    params = {
        "includeNutrition": "true"
    }

    try:
        response = requests.get(url, headers=HEADERS, params=params)
        response.raise_for_status()
        data = response.json()

        # --- BULLETPROOF INSTRUCTION PARSER ---
        steps = []

        # Location 1: Analyzed Instructions (Can be a list of multiple parts)
        analyzed = data.get("analyzedInstructions", [])
        if isinstance(analyzed, list) and len(analyzed) > 0:
            for instruction_block in analyzed:
                # Sometimes blocks have names like "For the sauce"
                block_name = instruction_block.get("name", "")
                if block_name:
                    steps.append(f"--- {block_name} ---")

                for step in instruction_block.get("steps", []):
                    steps.append(f"Step {step.get('number')}: {step.get('step')}")

        # Location 2: Raw string instructions (Fallback if analyzed is empty)
        if not steps and data.get("instructions"):
            raw_instructions = data.get("instructions")
            # Strip HTML tags
            clean_text = re.sub(r'<[^>]+>', '', raw_instructions)
            # Split by newlines to make it readable
            steps = [s.strip() for s in clean_text.split('\n') if s.strip()]

        # 🚨 THE AGENTIC FALLBACK 🚨
        if not steps:
            # DEBUG: Print the keys to see what Spoonacular actually sent
            print(f"DEBUG - Keys returned by Spoonacular: {list(data.keys())}")
            return json.dumps({
                "status": "error", 
                "message": f"Recipe ID {recipe_id} does not contain cooking instructions. Please call `get_recipe_information` again using a DIFFERENT recipe_id."
            })

        # --- EXTRACT INGREDIENTS ---
        ingredients = []
        for ing in data.get("extendedIngredients", []):
            amount = ing.get('amount', '')
            unit = ing.get('unit', '')
            name = ing.get('name', '')
            ingredients.append(f"{amount} {unit} {name}".strip())

        # --- EXTRACT MACROS ---
        nutrients = data.get("nutrition", {}).get("nutrients", [])
        macros = {
            n["name"]: f"{n['amount']}{n['unit']}" 
            for n in nutrients 
            if n["name"] in ["Calories", "Protein", "Fat", "Carbohydrates"]
        }

        # --- BUILD FINAL PAYLOAD ---
        recipe_details = {
            "title": data.get("title"),
            "ready_in_minutes": data.get("readyInMinutes"),
            "servings": data.get("servings"),
            "macros": macros,
            "ingredients_needed": ingredients,
            "instructions": steps,
            "source_url": data.get("sourceUrl")
        }

        return json.dumps({"status": "success", "recipe_details": recipe_details})

    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


# In[34]:


def get_ingredient_substitute(ingredient_name: str) -> str:
    """Tool 3: Finds alternatives for an ingredient (useful for making recipes vegan/sustainable)."""
    url = f"{BASE_URL}/food/ingredients/substitutes"
    params = {"ingredientName": ingredient_name}

    try:
        response = requests.get(url, headers=HEADERS, params=params)
        response.raise_for_status()
        data = response.json()
        return json.dumps({
            "ingredient": ingredient_name,
            "substitutes": data.get("substitutes", [])
        })
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


# In[63]:


def convert_ingredient_amounts(ingredient_name: str, source_amount: float, source_unit: str, target_unit: str) -> dict:
    """
    Convert an ingredient's measurement (e.g., volume to weight). 
    CRITICAL: Use this to convert recipe volumes (like "cups") into grams ("g") so you can accurately 
    query the Open Food Facts API for carbon footprint data.

    Args:
        ingredient_name (str): The ingredient (e.g., "flour").
        source_amount (float): The amount to convert (e.g., 2.5).
        source_unit (str): The current unit (e.g., "cups", "tbsp").
        target_unit (str): The unit to convert to (e.g., "grams", "g").
    """
    url = f"{BASE_URL}/recipes/convert"
    print(url)
    params = {
        "ingredientName": ingredient_name,
        "sourceAmount": source_amount,
        "sourceUnit": source_unit,
        "targetUnit": target_unit
    }

    try:
        response = requests.get(url, headers=HEADERS, params=params)
        response.raise_for_status()
        data = response.json()
        return json.dumps({
            "target_amount": data.get("targetAmount"),
            "answer": data.get("answer")
        })
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})




# In[119]:


def get_similar_recipes(recipe_id: int, number: int = 3) -> str:
    """Tool 3: Finds similar recipes to offer as alternatives."""
    url = f"{BASE_URL}/recipes/{recipe_id}/similar"
    params = {"number": number}

    try:
        response = requests.get(url, headers=HEADERS, params=params)
        response.raise_for_status()
        data = response.json()

        similar = []
        for item in data:
            similar.append({
                "recipe_id": item["id"],
                "title": item["title"],
                "ready_in_minutes": item["readyInMinutes"]
            })

        return json.dumps({"status": "success", "similar_recipes": similar})
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})

def search_grocery_products(query: str, number: int = 1,offset: int = 0) -> str:
    """Tool 4: Maps a generic ingredient to a specific commercial grocery product."""
    url = "https://api.spoonacular.com/food/products/search"
    params = {"query": query, "number": number,"offset": offset, "addProductInformation": True}

    try:
        response = requests.get(url, headers=HEADERS, params=params)
        response.raise_for_status()
        data = response.json().get("products", [])

        products = []
        for item in data:
            products.append({
                "product_id": item["id"],
                "product_name": item["title"] # e.g., "Silk Pure Almond Unsweetened Vanilla"
            })

        if not products:
            return json.dumps({"status": "error", "message": "No commercial products found."})

        return json.dumps({"status": "success", "products": products})
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


# In[124]:


def get_product_information(product_id: int) -> str:
    """Tool 6: Gets detailed context (ingredients, badges, macros) for a specific grocery product ID."""
    url = f"https://api.spoonacular.com/food/products/{product_id}"

    try:
        response = requests.get(url, headers=HEADERS)
        response.raise_for_status()
        data = response.json()

        # Extract the most useful context for the LLM
        product_details = {
            "title": data.get("title"),
            "price": data.get("price", "Unknown price"),
            "badges": data.get("badges", []), # e.g., ["vegan", "sustainable"]
            "important_badges": data.get("importantBadges", []),
            "ingredients": data.get("ingredientList", "No ingredient list provided."),
            "servings": data.get("servings", {}).get("number", 1)
        }

        # Extract macros if available
        nutrients = data.get("nutrition", {}).get("nutrients", [])
        if nutrients:
            macros = {
                n["name"]: f"{n['amount']}{n['unit']}" 
                for n in nutrients 
                if n["name"] in ["Calories", "Protein", "Fat", "Carbohydrates"]
            }
            product_details["macros"] = macros

        return json.dumps({"status": "success", "product_details": product_details})
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})

