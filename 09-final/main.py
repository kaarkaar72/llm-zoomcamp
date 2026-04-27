#!/usr/bin/env python
# coding: utf-8
from typing import Annotated, Sequence, TypedDict, List
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, ToolMessage, SystemMessage,HumanMessage
from langchain_mistralai import ChatMistralAI
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field, Strict
import time
import json
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage
# --- IMPORT YOUR COMPILED SUB-GRAPHS ---
from src.agents.rag_agent import rag_app
from src.agents.chef_agent import chef_app
from src.agents.eco_agent import eco_app
from src.agents.sous_chef_agent import sous_chef_app



from typing import TypedDict, Annotated, List
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage

class MasterState(TypedDict):
    messages: Annotated[list, add_messages]
    standalone_query: str
    needs_rag: bool
    needs_chef: bool
    needs_eco: bool
    needs_modifier: bool
    reset_context: bool
    dietary_restrictions: str
    out_of_domain_veto: str
    clarifying_question: str

    # Orchestrator controls this for parallel execution
    chef_search_term: str 

    # RAG Agent controls these 3 specific fields:
    rag_policy: str
    rag_ideal_sustainable_dish: str
    rag_mutation_mandate: str 
    rag_sustainability_warning: str

    # Outputs from the other agents
    chef_output: str
    current_recipe_id: int          # Track the ID of the recipe currently shown to the user
    rejected_recipe_ids: list[int]  # List of IDs the user didn't like
    rejected_ingredients: list[str] # List of brands/ingredients the user vetoed

    eco_output: str
    final_answer: str

class OrchestratorOutput(BaseModel):
    clarifying_question: str = Field(description="For vague inputs or chit-chat. Leave blank if the intent is clear.")
    standalone_query: str = Field(description="Rewrite the user's intent based on chat history. Leave blank if chit-chat.")
    needs_rag: bool = Field(description="True if the user is asking about food sustainability concepts or wants a recipe.")
    needs_chef: bool = Field(description="True if the user wants a recipe.")
    needs_eco: bool = Field(description="True if the user wants specific commercial grocery brands.")
    dietary_restrictions: str = Field(description="Strict diets (e.g., 'vegan', 'gluten-free'). Leave blank if none.")
    out_of_domain_veto: str = Field(description="If the query is NOT about food or groceries, write a polite refusal. Otherwise, leave blank.")
    chef_search_term: str = Field(description="Extract ONLY the core culinary dish for the chef to search (e.g., 'pasta', 'beef stew'). Leave blank if not a recipe request.")
    is_rejecting_recipe: bool = Field(default=False, description="True ONLY if the user explicitly rejects the previous recipe and asks for a different one.")
    rejected_ingredients_in_turn: list[str] = Field(default_factory=list, description="Any specific ingredients or brands the user explicitly states they hate, are allergic to, or want to avoid (e.g., 'no mushrooms', 'I hate Banza').")
    needs_modifier: bool = Field(default=False, description="True ONLY if the user wants to tweak the CURRENT recipe (e.g., 'make it spicy', 'swap the carrots', 'double the recipe').")
    reset_context: bool = Field(default=False, description="True if the user says 'start over', 'clear history', or wants to completely wipe previous constraints.")
llm = ChatMistralAI(model="mistral-large-latest", temperature=0.0)
orchestrator_llm = llm.with_structured_output(OrchestratorOutput)



def orchestrator_node(state: MasterState):
    print("\n🧠 [MASTER] Orchestrator: Analyzing multi-domain intent and chat history...")

    system_prompt = """
    You are the Master Router for a Sustainable Recipe system. Read the conversation history.

    RULES:
    1. CLARIFICATION & CHIT-CHAT: If the user's message is too vague, or if they are just making small talk, output a friendly `clarifying_question` and set all routing booleans to False.
    2. CONTEXTUAL REWRITE: If the user refers to past messages, rewrite their intent into a detailed `standalone_query`.
    3. ROUTING: Set the booleans based on the `standalone_query`. If they want a recipe, set `needs_rag`, `needs_chef`, and `needs_eco` to True.

    CRITICAL EDGE CASES TO HANDLE:
    1. OUT-OF-DOMAIN VETO: If the user asks about topics unrelated to food, cooking, or grocery sustainability, set all routing booleans to False and write a polite `out_of_domain_veto`.
    2. EXTRACT DIETS & DISH: Extract strict dietary needs into `dietary_restrictions`. Extract the core culinary dish into `chef_search_term` (e.g., "pasta").
    3. CONCEPTUAL VS. COMMERCIAL: If a user asks a general conceptual question (e.g., "Is beef bad?"), route ONLY to RAG (`needs_rag: True`, `needs_chef: False`, `needs_eco: False`).
    
    🚨 REJECTIONS VS. MODIFICATIONS (CRITICAL): 
    - REJECTION: If the user hates the current recipe and wants a DIFFERENT one, set `is_rejecting_recipe = True`.
    - MODIFICATION: If the user likes the current recipe but wants to TWEAK it (e.g., "make it spicy", "make it for 4 people", "can I use peas instead?"), set `needs_modifier = True`. Do NOT set `needs_chef` or `needs_eco` to True for modifications.
    - BAD INGREDIENTS: Extract hated ingredients into `rejected_ingredients_in_turn`.
    """

    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    result: OrchestratorOutput = orchestrator_llm.invoke(messages)

    # --- STATE MANAGEMENT: Process Rejections ---
    # Safely get current lists from state to avoid NoneType errors
    rejected_ids = state.get("rejected_recipe_ids") or []
    rejected_ings = state.get("rejected_ingredients") or []
    current_id = state.get("current_recipe_id")


    if result.reset_context:
        print("   -> 🧹 [RESET] User requested a clean slate. Clearing blacklists...")
        return {
            "rejected_recipe_ids": [],
            "rejected_ingredients": [],
            "current_recipe_id": None,
            "messages": [], # Clears the chat history
            "clarifying_question": "History cleared! What would you like to cook today?",
            "needs_rag": False, "needs_chef": False, "needs_eco": False
        }

    # If the user rejected the recipe, add the current ID to the blacklist
    if result.is_rejecting_recipe and current_id:
        if current_id not in rejected_ids:
            rejected_ids.append(current_id)
        print(f"   -> 🚫 [REJECT] Added Recipe ID {current_id} to blacklist.")

    # If the user rejected specific ingredients, add them to the blacklist
    if result.rejected_ingredients_in_turn:
        for ing in result.rejected_ingredients_in_turn:
            if ing.lower() not in [r.lower() for r in rejected_ings]:
                rejected_ings.append(ing)
        print(f"   -> 🚫 [REJECT] Added Ingredients to blacklist: {result.rejected_ingredients_in_turn}")
    # ------------------------------------------

    if result.clarifying_question or result.out_of_domain_veto:
        result.needs_rag = result.needs_chef = result.needs_eco = False
        if result.out_of_domain_veto:
            print(f"   -> 🛑 [VETO] Orchestrator intervened: {result.out_of_domain_veto[:50]}...")
        else:
            print(f"   -> ❓ [CLARIFY] Orchestrator asking: {result.clarifying_question[:50]}...")
    elif result.needs_modifier:
        # If modifying, we bypass the main pipeline
        result.needs_rag = result.needs_chef = result.needs_eco = False
        print(f"   -> 🌶️ [MODIFY] Routing to Modifier Node for tweaks...")
    else:
        print(f"   -> RAG: {result.needs_rag} | CHEF: {result.needs_chef} | ECO: {result.needs_eco}")
        if result.needs_chef:
            print(f"   -> 📝 Cleaned Chef Query: '{result.chef_search_term}' | Diet: '{result.dietary_restrictions}'")

    return {
        "clarifying_question": result.clarifying_question,
        "standalone_query": result.standalone_query,
        "needs_rag": result.needs_rag,
        "needs_chef": result.needs_chef,
        "needs_eco": result.needs_eco,
        "needs_modifier": result.needs_modifier, # 🚨 Return the modifier flag
        "chef_search_term": result.chef_search_term,
        "dietary_restrictions": result.dietary_restrictions,
        "out_of_domain_veto": result.out_of_domain_veto,
        # 🚨 Return the updated blacklists to the MasterState
        "rejected_recipe_ids": rejected_ids,
        "rejected_ingredients": rejected_ings
    }



from langchain_core.messages import AIMessage

def synthesizer_node(state: MasterState):
    print("✍️ [MASTER] Synthesizing final response...")

    # 1. Handle Clarifying Questions (Chit-Chat) Immediately
    if state.get("clarifying_question"):
        print("   -> [SYNTHESIZER] Outputting clarifying question...")
        return {
            "final_answer": state["clarifying_question"],
            "messages": [AIMessage(content=state["clarifying_question"])]
        }

    # 2. Handle Out-of-Domain Vetoes Immediately
    if state.get("out_of_domain_veto"):
        print("   -> [SYNTHESIZER] Formatting out-of-domain veto message...")
        prompt = f"Format this system message politely and beautifully for the user: {state['out_of_domain_veto']}"
        response = llm.invoke(prompt)
        return {
            "final_answer": response.content,
            "messages": [AIMessage(content=response.content)]
        }

    # 3. Build Context ONLY for active agents
    context = ""

    # Inject the RAG's Sustainability Warning if it pivoted the recipe!
    if state.get("rag_sustainability_warning"):
        context += f"--- SUSTAINABILITY PIVOT WARNING ---\n{state['rag_sustainability_warning']}\n\n"

    if state.get("rag_policy"): context += f"--- RAG AGENT (Rules) ---\n{state['rag_policy']}\n\n"
    if state.get("chef_output"): context += f"--- CHEF AGENT (Original Recipe) ---\n{state['chef_output']}\n\n"
    if state.get("eco_output"): context += f"--- ECO AGENT (Final Mutated Recipe) ---\n{state['eco_output']}\n\n"

    # 4. 🚨 DYNAMIC RULES 🚨
    if state.get("eco_output"):
        # If the Eco Agent ran, we are doing a recipe.
        rules = """
        1. THE RECIPE: The 'ECO AGENT' report contains the final recipe. Present this EXACT recipe. Do NOT invent your own.
        2. THE CONTEXT: Use the 'RAG AGENT' report to write a brief introduction about the sustainability rules.
        3. THE WARNING: If there is a 'SUSTAINABILITY PIVOT WARNING', put it at the very top of your response to explain why we changed the user's requested ingredients.
        4. FORMATTING: Use Markdown and include the 'Ecological Impact' section.
        """
    else:
        # If the Eco Agent DID NOT run, we forbid recipes.
        rules = """
        1. CONCEPTUAL ANSWER: Use the 'RAG AGENT' report to answer the user's conceptual question.
        2. NO RECIPES ALLOWED: You are strictly FORBIDDEN from writing, formatting, or inventing a recipe.
        3. CITATIONS: Keep the document citations provided by the RAG Agent.
        """

    # 5. Final Prompt Assembly
    active_query = state.get("standalone_query") or state["messages"][-1].content

    prompt = f"""
    You are the Final Presenter for a Sustainable Food AI. 

    CRITICAL RULES:
    {rules}

    USER QUERY: {active_query}

    SUB-AGENT REPORTS:
    {context}
    """

    response = llm.invoke(prompt)

    # Return both the final string AND the AIMessage (for conversational memory)
    return {
        "final_answer": response.content,
        "messages": [AIMessage(content=response.content)]
    }



def extract_clean_text(message_content):
    """Helper function to strip out raw JSON citation blocks."""
    if isinstance(message_content, list):
        return "".join([block.get("text", "") for block in message_content if block.get("type") == "text"])
    return message_content



import json
from langchain_core.messages import HumanMessage

def call_rag_node(state: MasterState):
    if not state.get("needs_rag"): 
        return {
            "rag_policy": "", 
            "rag_mutation_mandate": "", 
            "rag_sustainability_warning": "",
            "rag_ideal_sustainable_dish":""
        }
    
    print("📚 [MASTER] RAG Agent: Evaluating sustainability against Knowledge Base...")
    
    # 🚨 THREAD SAFETY FIX: Create a brand new, isolated dictionary for the sub-graph
    safe_input = {"messages": [HumanMessage(content=str(state["standalone_query"]))]}
    
    result = rag_app.invoke(safe_input)
    final_message = result["messages"][-1].content
    
    try:
        # Clean and parse the JSON output from the RAG Agent
        clean_json = final_message.replace("```json", "").replace("```", "").strip()
        rag_data = json.loads(clean_json)
        
        if rag_data.get("mutation_mandate"):
            print(f"   -> [POLICY] Mutation Mandate Issued: {rag_data['mutation_mandate']}")
            
        return {
            "rag_policy": rag_data.get("policy_rules", ""),
            "rag_ideal_sustainable_dish": rag_data.get("ideal_sustainable_dish", ""),
            "rag_mutation_mandate": rag_data.get("mutation_mandate", ""),
            "rag_sustainability_warning": rag_data.get("sustainability_warning", "")
        }
        
    except Exception as e:
        print(f"   -> [WARNING] RAG JSON parsing failed: {e}")
        return {
            "rag_policy": final_message,
            "rag_ideal_sustainable_dish": "",
            "rag_mutation_mandate": "",
            "rag_sustainability_warning": ""
        }



def call_chef_node(state: MasterState):
    if not state.get("needs_chef"): return {"chef_output": ""}
        
    search_term = state.get('chef_search_term') or state['standalone_query']
    print(f"👨‍🍳 [MASTER] Chef Agent: Fetching recipe for: '{search_term}'")
    rejected_ids = state.get('rejected_recipe_ids') or []
    rejected_ings = state.get('rejected_ingredients') or []
    
    chef_instruction = f"""
    USER'S ORIGINAL CRAVING: {state['standalone_query']}
    RAG'S IDEAL SUSTAINABLE DISH: {state.get('rag_ideal_sustainable_dish', state['standalone_query'])}
    Strict Dietary Restrictions: {state.get('dietary_restrictions', 'None')}

    CRITICAL REJECTION RULES:
    1. The user has explicitly REJECTED these Recipe IDs: {rejected_ids}
    2. The user has explicitly REJECTED these Ingredients: {rejected_ings}
    3. You MUST NOT select any recipe ID on the rejected list. Pick the next available recipe.
    """
    
    # 🚨 THREAD SAFETY FIX: Create brand new, isolated dictionaries for input and config
    safe_input = {"messages": [HumanMessage(content=str(chef_instruction))]}
    safe_config = {"recursion_limit": 15}
    
    result = chef_app.invoke(safe_input, config=safe_config)
    
    chef_text = ""
    last_tool_message = None
    current_recipe_id = None
    
    # Scan the messages backwards
    for msg in reversed(result["messages"]):
        # 1. Get the final AI text (grab the first one we see from the end)
        if msg.type == "ai" and msg.content and not msg.tool_calls and not chef_text:
            chef_text = msg.content
            
        # 2. Catch the AI message that actually CALLED the tool to get the exact ID
        if msg.type == "ai" and getattr(msg, "tool_calls", None) and not current_recipe_id:
            for tool_call in msg.tool_calls:
                if tool_call["name"] == "tool_get_recipe_details":
                    current_recipe_id = tool_call["args"].get("recipe_id") or tool_call["args"].get("id")
                    
        # 3. Get the tool response for the fallback
        if msg.type == "tool" and msg.name == "tool_get_recipe_details" and not last_tool_message:
            last_tool_message = msg.content

    # 🚨 EXPLICIT FAILURE CHECK FOR ROUTER 🚨
    # If the Chef Agent outputted our exact failure phrase, bypass the fallback and return it immediately.
    if "STATUS: RECIPE_NOT_FOUND" in chef_text:
        print("   -> ⚠️ [DEBUG] Chef Agent explicitly signaled RECIPE_NOT_FOUND.")
        return {
            "chef_output": "STATUS: RECIPE_NOT_FOUND",
            "current_recipe_id": None
        }

    # 🚨 THE BULLETPROOF FALLBACK 🚨
    if not chef_text and last_tool_message:
        print("   -> [WARNING] Chef LLM crashed. Using Python Fallback to format recipe...")
        try:
            recipe_data = json.loads(last_tool_message).get("recipe_details", {})
            title = recipe_data.get("title", "Base Recipe")
            ingredients = "\n".join([f"- {ing}" for ing in recipe_data.get("ingredients_needed", [])])
            instructions = "\n".join(recipe_data.get("instructions", []))
            chef_text = f"### {title}\n\n**Ingredients:**\n{ingredients}\n\n**Instructions:**\n{instructions}"
            
            # Fallback ID extraction if the tool_calls check missed it
            if not current_recipe_id:
                current_recipe_id = recipe_data.get("id")
        except Exception as e:
            print(f"   -> [ERROR] Fallback parsing failed: {e}")
            chef_text = last_tool_message 
    
    print(f"   -> [DEBUG] Chef Extracted Recipe Length: {len(chef_text)} characters | ID: {current_recipe_id}")
    
    return {
        "chef_output": chef_text,
        "current_recipe_id": current_recipe_id
    }



def call_eco_node(state: MasterState):
    if not state.get("needs_eco"): return {"eco_output": ""}

    print("🌱 [MASTER] Eco-Analyst: Mutating recipe & sourcing sustainable brands...")

    enhanced_prompt = (
        f"The user originally asked for: '{state['standalone_query']}'\n\n"
        "YOUR TASK: You are a strict text-editor. You must mutate the BASE RECIPE below using the SUSTAINABILITY RULES and MANDATES. "
        "Do not invent a new recipe. Keep the core dish exactly the same.\n"
    )

    # 1. Inject the general rules
    if state.get("rag_policy"):
        enhanced_prompt += f"\n\n### CRITICAL SUSTAINABILITY RULES ###\n{state['rag_policy']}"

    # 2. Inject the specific mutation mandate (CRITICAL for the Extractor)
    if state.get("rag_mutation_mandate"):
        enhanced_prompt += f"\n\n### CRITICAL MUTATION MANDATE (OBEY THIS) ###\n{state['rag_mutation_mandate']}"

    # 3. Inject the Chef's recipe
    if state.get("chef_output"):
        enhanced_prompt += f"\n\n### BASE RECIPE TO MUTATE ###\n{state['chef_output']}"

    result = eco_app.invoke(
        {"messages": [HumanMessage(content=enhanced_prompt)]}, 
        config={"recursion_limit": 10}
    )

    return {"eco_output": result["messages"][-1].content}


def call_modifier_node(state: MasterState):
    print("🌶️ [MASTER] Modifier Agent: Tweaking existing recipe...")
    current_recipe = state.get("final_answer")
    if not current_recipe or "I couldn't generate" in current_recipe:
        return {"final_answer": "I don't have an active recipe to modify right now! What would you like to make?"}
    modifier_instruction = f"""
    The user wants to modify the CURRENT RECIPE provided below with their REQUEST.
    
    USER REQUEST: {state['standalone_query']}
    CURRENT RECIPE: {current_recipe}
    """
    safe_input = {"messages": [HumanMessage(content=str(modifier_instruction))]}
    safe_config = {"recursion_limit": 15}
    
    result = sous_chef_app.invoke(safe_input, config=safe_config)
    # return {"final_answer": result["messages"][-1].content}
    final_text = result["messages"][-1].content
    return {
            "final_answer": final_text,
            "messages": [AIMessage(content=final_text)] # Saves to chat history
        }
from langchain_community.tools import DuckDuckGoSearchRun
import time

def call_web_scraper_node(state: MasterState):
    print(f"🕸️ [MASTER] Web Scraper Agent: Searching the web for '{state.get('rag_ideal_sustainable_dish', state['standalone_query'])}'...")
    
    # 1. Grab the blacklists from the state
    rejected_ings = state.get('rejected_ingredients') or []
    
    # Initialize the search tool
    search_tool = DuckDuckGoSearchRun()
    
    # 2. Append exclusions to the search query (DuckDuckGo supports `-term` to exclude words)
    exclusion_string = " ".join([f"-{ing}" for ing in rejected_ings])
    search_query = f"traditional {state.get('rag_ideal_sustainable_dish', state['standalone_query'])} recipe {exclusion_string}"
    print(f"   -> Executing search: {search_query}")
    
    try:
        raw_search_results = search_tool.invoke(search_query)
    except Exception as e:
        print(f"   -> [ERROR] Web search failed: {e}")
        raw_search_results = "No results found due to search error."

    # 3. Update the LLM to strictly enforce the ingredient blacklist
    scraper_prompt = f"""
    You are a Recipe Extraction AI. I have scraped the web for "{state.get('rag_ideal_sustainable_dish', state['standalone_query'])}".
    Your job is to extract the recipe from the messy web search results below.

    🚨 CRITICAL REJECTION RULES 🚨
    The user has explicitly REJECTED these ingredients: {rejected_ings}
    You MUST NOT include these in your extracted recipe. If the web text includes them, you must logically swap them for a standard culinary alternative (e.g., swap jackfruit for tofu or seitan).

    CRITICAL INSTRUCTIONS:
    1. Extract the Title, Prep/Cook Time, Ingredients (with measurements), and Step-by-step Instructions.
    2. DO NOT make it sustainable. Extract the traditional version exactly as found (minus rejected ingredients).
    3. Ignore all blog text, ads, or irrelevant information.
    4. The final output MUST be a functional recipe. It MUST include exact measurements (cups, tbsp, grams) and specific times. If the scraped web text is vague or missing measurements, you MUST use your parametric culinary knowledge to fill in the gaps and write a complete, standard recipe for the dish.

    OUTPUT FORMAT (Markdown):
    - Recipe Title
    - Preparation/Cook Time
    - Ingredients List
    - Step-by-Step Instructions

    RAW WEB SEARCH RESULTS:
    {raw_search_results}
    """

    # 4. Invoke the LLM
    messages = [HumanMessage(content=scraper_prompt)]
    result = llm.invoke(messages)
    scraped_recipe = result.content
    
    # 5. GENERATE A UNIQUE DYNAMIC ID
    # Using a negative timestamp ensures it is unique and never collides with Spoonacular API IDs
    unique_web_id = -int(time.time())
    
    print(f"   -> ✅ [WEB SCRAPER] Extracted recipe. Assigned Web ID: {unique_web_id}")
    
    return {
        "chef_output": scraped_recipe,
        "current_recipe_id": unique_web_id
    }

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END

def route_after_orchestrator(state: MasterState):
    if state.get("clarifying_question") or state.get("out_of_domain_veto"):
        print("🔀 [ROUTER] Clarification/Veto needed. Bypassing sub-agents...")
        return "synthesizer_node"
    if state.get("needs_modifier"):
        return "call_modifier_node"
    print("🔀 [ROUTER] Intent clear. Proceeding to Sequential Pipeline...")
    return "call_rag_node"


class ChefReviewOutput(BaseModel):
    is_match: bool = Field(description="True if the recipe title matches the core culinary format of the user's request. False if it is a completely different type of dish (e.g., requested fried chicken, got a casserole).")
    reason: str = Field(description="Brief explanation of why it matches or fails.")

def route_after_chef(state: MasterState):
    """LLM-Powered Review Gate: Does the recipe actually match the request?"""
    chef_text = state.get("chef_output", "")
    user_request = state.get("standalone_query", "")
    
    # 1. Catch the hard failure first (API returned 0 results)
    if "STATUS: RECIPE_NOT_FOUND" in chef_text:
        print("   -> 🚨 [REVIEW GATE] Chef API failed. Routing to Web Fallback...")
        return "call_web_scraper_node"
    
    # 2. Catch the semantic failure (Culinary Whiplash)
    print("   -> 🧐 [REVIEW GATE] Orchestrator evaluating Chef's recipe match...")
    
    review_prompt = f"""
    USER REQUESTED: "{user_request}"
    CHEF RETURNED: "{chef_text[:300]}" # Just need the title and intro
    
    Does the Chef's recipe logically satisfy the user's requested dish format? 
    (e.g., If they want a burger, a burger salad is a fail. If they want fried chicken, a chicken casserole is a fail.)
    """
    
    reviewer_llm = llm.with_structured_output(ChefReviewOutput)
    review_result = reviewer_llm.invoke([HumanMessage(content=review_prompt)])
    
    if not review_result.is_match:
        print(f"   -> ❌ [REVIEW GATE] Mismatch detected: {review_result.reason}")
        print("   -> 🔄 Routing to Web Scraper to find the correct dish...")
        return "call_web_scraper_node"
        
    print(f"   -> ✅ [REVIEW GATE] Recipe approved: {review_result.reason}. Routing to Eco Analyst...")
    return "call_eco_node"

def route_after_fallback(state: MasterState):
    """Ensure the fallback data goes to the Eco Analyst for mutation"""
    print("   -> ✅ [REVIEW GATE] Web Scraper finished. Routing to Eco Analyst...")
    return "call_eco_node"


# 1. Build the Master Graph
master_graph = StateGraph(MasterState)

master_graph.add_node("orchestrator_node", orchestrator_node)
master_graph.add_node("call_rag_node", call_rag_node)
master_graph.add_node("call_chef_node", call_chef_node)
# Add your new web scraper node here
master_graph.add_node("call_web_scraper_node", call_web_scraper_node) 
master_graph.add_node("call_eco_node", call_eco_node)
master_graph.add_node("synthesizer_node", synthesizer_node)
master_graph.add_node("call_modifier_node", call_modifier_node)

master_graph.set_entry_point("orchestrator_node")

# 2. The Initial Fan-Out from Orchestrator
master_graph.add_conditional_edges(
    "orchestrator_node",
    route_after_orchestrator,
    {
        "synthesizer_node": "synthesizer_node",
        "call_rag_node": "call_rag_node",
        "call_modifier_node": "call_modifier_node"
    }
)

# 3. RAG passes data to Chef
master_graph.add_edge("call_rag_node", "call_chef_node")

# 4. THE CHEF REVIEW GATE (Hub-and-Spoke Logic) 
master_graph.add_conditional_edges(
    "call_chef_node",
    route_after_chef,
    {
        "call_web_scraper_node": "call_web_scraper_node", # Fallback
        "call_eco_node": "call_eco_node"               # Success
    }
)

# 5. Bring the Fallback back into the main pipeline
master_graph.add_edge("call_web_scraper_node", "call_eco_node")

# 6. Finish the pipeline
master_graph.add_edge("call_eco_node", "synthesizer_node")
master_graph.add_edge("call_modifier_node", END)
master_graph.add_edge("synthesizer_node", END)

# 5. Compile with Memory
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
db_path = "sustainable_chef_memory.db"
conn = sqlite3.connect(db_path, check_same_thread=False)
memory = SqliteSaver(conn)
master_app = master_graph.compile(checkpointer=memory)






