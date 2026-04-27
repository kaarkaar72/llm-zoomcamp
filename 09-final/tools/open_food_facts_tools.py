import openfoodfacts
import requests
import json
import time
import asyncio

# Initialize the API object with a unique User-Agent
api = openfoodfacts.API(user_agent="MyAwesomeApp/1.0")

def find_and_analyze_sustainable_brands(ingredient_name, fetch_limit=20, return_limit=3, user_location="US"):
    """
    Searches for popular brands of an ingredient, deeply analyzes their sustainability 
    and health metrics, and returns the top eco-friendly options in a rich payload.
    """
    # url = f"https://{user_location.lower()}.openfoodfacts.org/api/v2/search"
    url = "https://world.openfoodfacts.org/api/v2/search"

    # Combined fields needed for search and deep analysis
    master_fields = [
        "code", "product_name", "brands", "ecoscore_grade", "ecoscore_data", 
        "nutriscore_grade", "nutriments", "nova_group", "labels_tags", 
        "ingredients_analysis_tags", "origins", "manufacturing_places", "categories_tags"
    ]

    # 1. FETCH BROAD: Get the top 20 most popular items
    params = {
        "categories_tags_en": ingredient_name, 
        "fields": ','.join(master_fields),
        "page_size": fetch_limit, 
        "sort_by": "popularity" 
    }

    headers = {"User-Agent": "SustainableChefApp/1.0 (contact@example.com)"}
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=10)
            response.raise_for_status()
            data = response.json()
            break # Success! Break out of the retry loop

        except requests.exceptions.HTTPError as e:
            if e.response.status_code >= 500 and attempt < max_retries - 1:
                time.sleep(2 ** attempt) # Sleeps for 1s, then 2s, then gives up
                continue
            else:
                return json.dumps({"status": "error", "message": f"Database unavailable after retries: {str(e)}"})
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})

    products = data.get("products", [])
    if not products:
        return {"error": f"No products found for {ingredient_name}."}

    processed_results = []

    # 2. DEEP EXTRACTION & GRADING: Process all items
    for product in products:
        nutriments = product.get('nutriments', {})
        ecoscore_data = product.get('ecoscore_data', {})
        adj = ecoscore_data.get('adjustments', {})

        # Agribalyse Fallback Logic
        agri = ecoscore_data.get('agribalyse', {})
        if not agri or agri.get('warning') == 'missing_agribalyse_match':
            agri = ecoscore_data.get('previous_data', {}).get('agribalyse', {}) or {}

        # Carbon Heuristic
        carbon_total = agri.get('co2_total')
        carbon_rating = "Unknown"
        if carbon_total is not None:
            if carbon_total < 1.5:
                carbon_rating = "Low Impact (Excellent - Recommend highly)" 
            elif carbon_total < 4.0:
                carbon_rating = "Medium Impact (Moderate - Use in moderation)" 
            else:
                carbon_rating = "High Impact (Avoid/Substitute - Find plant-based alternative)" 

        # Clean Labels & Palm Oil Check
        raw_labels = product.get('labels_tags', []) + product.get('ingredients_analysis_tags', [])
        clean_labels = list(set([label.split(':')[-1] for label in raw_labels if ':' in label]))
        has_palm_oil = "palm-oil" in clean_labels

        # Eco-Grade Fallback & Synthetic Calculation for Sorting
        eco_grade = str(product.get('ecoscore_grade', 'UNKNOWN')).upper()
        if eco_grade == 'UNKNOWN':
            eco_grade = str(ecoscore_data.get('previous_data', {}).get('grade', 'UNKNOWN')).upper()

        sort_grade = eco_grade
        if sort_grade == 'UNKNOWN' and carbon_total is not None:
            if carbon_total < 1.5: sort_grade = 'A'
            elif carbon_total < 3.0: sort_grade = 'B'
            elif carbon_total < 5.0: sort_grade = 'C'
            else: sort_grade = 'D'
        elif sort_grade == 'UNKNOWN':
            sort_grade = 'Z' # Push truly unknown items to the bottom

        # Penalize palm oil in sorting
        if has_palm_oil and sort_grade in ['A', 'B', 'C']:
            sort_grade = chr(ord(sort_grade) + 1)

        # 📊 Build the Actionable Chef Insights Block
        insights = {
            "identity": {
                "barcode": product.get('code'),
                "brand": product.get('brands', 'Unknown Brand').split(',')[0],
                "name": product.get('product_name', 'Unknown'),
                "category": product.get('categories_tags', [])[0] if product.get('categories_tags') else "Unknown",
                "dietary_labels": clean_labels
            },
            "sustainability": {
                "eco_grade": eco_grade if eco_grade != 'UNKNOWN' else sort_grade if sort_grade != 'Z' else 'UNKNOWN',
                "carbon_rating": carbon_rating,
                "carbon_100g_total": carbon_total,
                "carbon_100g_agriculture": agri.get('co2_agriculture'),
                "palm_oil": has_palm_oil,
                "packaging_score": adj.get('packaging', {}).get('score'),
                "origin_raw": product.get('origins', 'Unknown'),
                "mfg_place": product.get('manufacturing_places', 'Unknown'),
                "is_local": user_location.lower() in product.get('origins', '').lower() if product.get('origins') else False,
                "transparency_warning": adj.get('origins_of_ingredients', {}).get('warning') == 'origins_are_100_percent_unknown'
            },
            "health_and_cooking": {
                "nutriscore": str(product.get('nutriscore_grade', 'unknown')).upper(),
                "nova_group": product.get('nova_group'),
                "protein_100g": nutriments.get('proteins_100g'),
                "salt_100g": nutriments.get('salt_100g'),
                "sugar_100g": nutriments.get('sugars_100g')
            }
        }

        processed_results.append({
            "sort_grade": sort_grade,
            "carbon_sort": carbon_total if carbon_total is not None else 999,
            "payload": insights
            })

    # 3. SORT & SLICE: Sort by Eco-Grade (A-Z), then by Carbon Footprint (Low-High)
    processed_results.sort(key=lambda x: (x['sort_grade'], x['carbon_sort']))

    # Extract just the rich payload for the top 3 items
    final_results = [item["payload"] for item in processed_results[:return_limit]]

    return json.dumps({
        "status": "success",
        "results": final_results
    })


