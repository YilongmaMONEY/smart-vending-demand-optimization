"""Erzeugung synthetischer Produktdaten fuer Smart-Vending.

Annahmen:
- Es werden exakt 80 Produkte erzeugt (40 Drinks, 40 Snacks).
- Attribute folgen subkategorie-spezifischen Heuristiken fuer Preis,
  Gesundheitsprofil, Zucker/Salz und Koffein.
- Exotische Produkte sind absichtlich vorhanden, aber in moderatem Anteil.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import N_DRINKS, N_PRODUCTS, N_SNACKS, PRODUCT_COLUMNS


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _price_for_subcategory(rng: np.random.Generator, subcategory: str, is_hot_drink: int) -> float:
    if subcategory == "water":
        lo, hi = 1.0, 2.0
    elif subcategory in {"soda", "juice", "tea"}:
        lo, hi = 1.5, 3.0
    elif subcategory == "energy":
        lo, hi = 2.0, 4.0
    elif subcategory == "coffee":
        lo, hi = (1.5, 3.5) if is_hot_drink else (1.8, 3.5)
    elif subcategory == "instant_meal":
        lo, hi = 2.5, 5.0
    else:
        lo, hi = 1.0, 4.5
    return round(float(rng.uniform(lo, hi)), 2)


def generate_products(rng: np.random.Generator) -> pd.DataFrame:
    """Generiert eine Produktliste mit realistischen Segmentattributen."""

    drinks_counts = {
        "water": 8,
        "soda": 8,
        "energy": 6,
        "coffee": 7,
        "tea": 5,
        "juice": 6,
    }
    snacks_counts = {
        "chips": 7,
        "bar": 7,
        "nuts": 6,
        "candy": 7,
        "instant_meal": 6,
        "cookie": 7,
    }

    assert sum(drinks_counts.values()) == N_DRINKS
    assert sum(snacks_counts.values()) == N_SNACKS

    special_names = {
        "soda": [("Ramune Soda", 1), ("Yuzu Soda", 1)],
        "tea": [("Matcha Drink", 1), ("Milk Tea", 1)],
        "juice": [("Lychee Juice", 1)],
        "candy": [("Mochi", 1), ("Pocky-like Sticks", 1)],
        "instant_meal": [("Instant Ramen Cup", 1)],
        "chips": [("Spicy Seaweed", 1), ("Rice Crackers", 1)],
    }

    name_pools = {
        "water": [
            "Still Water",
            "Sparkling Water",
            "Lemon Water",
            "Mineral Water",
            "Aqua Pure",
            "Fresh Spring Water",
            "Hydro Balance",
            "Electro Water",
            "Nordic Water",
            "City Water",
        ],
        "soda": [
            "Cola Classic",
            "Cola Zero",
            "Orange Soda",
            "Lemon Lime Soda",
            "Ginger Soda",
            "Berry Soda",
            "Tonic Soda",
            "Herbal Soda",
            "Citrus Soda",
            "Vanilla Soda",
        ],
        "energy": [
            "Energy Blast",
            "Night Shift Energy",
            "Turbo Energy",
            "Active Power",
            "Pulse Energy",
            "Charge Up",
            "Rapid Energy",
            "Storm Energy",
        ],
        "coffee": [
            "Americano",
            "Cappuccino",
            "Latte",
            "Espresso Shot",
            "Flat White",
            "Mocha",
            "Caramel Coffee",
            "Cold Brew",
            "Iced Coffee",
        ],
        "tea": [
            "Green Tea",
            "Black Tea",
            "Lemon Tea",
            "Peach Tea",
            "Herbal Tea",
            "Jasmine Tea",
        ],
        "juice": [
            "Orange Juice",
            "Apple Juice",
            "Multivitamin Juice",
            "Mango Juice",
            "Berry Juice",
            "Pineapple Juice",
            "Grape Juice",
        ],
        "chips": [
            "Salted Chips",
            "Paprika Chips",
            "BBQ Chips",
            "Sour Cream Chips",
            "Corn Chips",
            "Nacho Chips",
            "Pretzel Mix",
            "Onion Chips",
            "Sea Salt Crisps",
        ],
        "bar": [
            "Chocolate Bar",
            "Protein Bar",
            "Granola Bar",
            "Peanut Bar",
            "Coconut Bar",
            "Caramel Bar",
            "Oat Bar",
            "Fruit Bar",
            "Hazelnut Bar",
        ],
        "nuts": [
            "Almond Mix",
            "Cashew Mix",
            "Peanut Mix",
            "Trail Mix",
            "Roasted Nuts",
            "Salted Almonds",
            "Walnut Mix",
            "Nut Medley",
        ],
        "candy": [
            "Gummy Bears",
            "Fruit Candy",
            "Chocolate Bites",
            "Sour Candy",
            "Caramel Chews",
            "Mint Candy",
            "Jelly Candy",
            "Toffee Mix",
            "Candy Drops",
        ],
        "instant_meal": [
            "Tomato Pasta Cup",
            "Chicken Noodle Cup",
            "Veggie Soup Cup",
            "Curry Noodle Cup",
            "Thai Noodle Cup",
            "Rice Bowl Cup",
            "Pasta Alfredo Cup",
            "Miso Noodle Cup",
        ],
        "cookie": [
            "Butter Cookies",
            "Chocolate Cookies",
            "Oat Cookies",
            "Vanilla Cookies",
            "Double Choc Cookie",
            "Hazelnut Cookie",
            "Cinnamon Cookie",
            "Cocoa Cookie",
            "Shortbread Cookie",
        ],
    }

    def build_product(product_id: int, category: str, subcategory: str, name: str, exotic_flag: int) -> dict:
        if subcategory == "water":
            healthy_score = rng.uniform(0.82, 1.00)
            sugar_level = rng.uniform(0.00, 0.06)
            salt_level = rng.uniform(0.00, 0.04)
            caffeine_flag = 0
            is_hot_drink = 0
        elif subcategory == "soda":
            healthy_score = rng.uniform(0.05, 0.35)
            sugar_level = rng.uniform(0.55, 0.95)
            salt_level = rng.uniform(0.00, 0.08)
            caffeine_flag = int(rng.random() < 0.35)
            is_hot_drink = 0
        elif subcategory == "energy":
            healthy_score = rng.uniform(0.05, 0.25)
            sugar_level = rng.uniform(0.55, 0.90)
            salt_level = rng.uniform(0.00, 0.08)
            caffeine_flag = 1
            is_hot_drink = 0
        elif subcategory == "coffee":
            healthy_score = rng.uniform(0.18, 0.58)
            sugar_level = rng.uniform(0.08, 0.62)
            salt_level = rng.uniform(0.00, 0.06)
            caffeine_flag = 1
            is_hot_drink = int(rng.random() < 0.65)
        elif subcategory == "tea":
            healthy_score = rng.uniform(0.40, 0.90)
            sugar_level = rng.uniform(0.05, 0.55)
            salt_level = rng.uniform(0.00, 0.05)
            caffeine_flag = int(rng.random() < 0.70)
            is_hot_drink = int(rng.random() < 0.45)
        elif subcategory == "juice":
            healthy_score = rng.uniform(0.35, 0.85)
            sugar_level = rng.uniform(0.30, 0.80)
            salt_level = rng.uniform(0.00, 0.05)
            caffeine_flag = 0
            is_hot_drink = 0
        elif subcategory == "chips":
            healthy_score = rng.uniform(0.08, 0.35)
            sugar_level = rng.uniform(0.02, 0.25)
            salt_level = rng.uniform(0.55, 0.95)
            caffeine_flag = 0
            is_hot_drink = 0
        elif subcategory == "bar":
            healthy_score = rng.uniform(0.22, 0.62)
            sugar_level = rng.uniform(0.25, 0.70)
            salt_level = rng.uniform(0.05, 0.40)
            caffeine_flag = 0
            is_hot_drink = 0
        elif subcategory == "nuts":
            healthy_score = rng.uniform(0.55, 0.90)
            sugar_level = rng.uniform(0.02, 0.25)
            salt_level = rng.uniform(0.20, 0.70)
            caffeine_flag = 0
            is_hot_drink = 0
        elif subcategory == "candy":
            healthy_score = rng.uniform(0.05, 0.25)
            sugar_level = rng.uniform(0.70, 1.00)
            salt_level = rng.uniform(0.00, 0.15)
            caffeine_flag = 0
            is_hot_drink = 0
        elif subcategory == "instant_meal":
            healthy_score = rng.uniform(0.18, 0.55)
            sugar_level = rng.uniform(0.02, 0.25)
            salt_level = rng.uniform(0.45, 0.95)
            caffeine_flag = 0
            is_hot_drink = 0
        else:  # cookie
            healthy_score = rng.uniform(0.08, 0.35)
            sugar_level = rng.uniform(0.45, 0.95)
            salt_level = rng.uniform(0.08, 0.35)
            caffeine_flag = 0
            is_hot_drink = 0

        warm_food_flag = int(subcategory == "instant_meal")
        is_water = int(subcategory == "water")
        is_energy = int(subcategory == "energy")
        brand_type = "niche" if (exotic_flag == 1 or rng.random() < 0.25) else "mainstream"

        price = _price_for_subcategory(rng, subcategory, is_hot_drink)

        return {
            "product_id": f"P{product_id:03d}",
            "name": name,
            "category": category,
            "subcategory": subcategory,
            "exotic_flag": int(exotic_flag),
            "healthy_score": round(_clip01(healthy_score), 3),
            "price_eur": price,
            "caffeine_flag": int(caffeine_flag),
            "warm_food_flag": int(warm_food_flag),
            "sugar_level": round(_clip01(sugar_level), 3),
            "brand_type": brand_type,
            "is_hot_drink": int(is_hot_drink),
            "is_water": int(is_water),
            "is_energy": int(is_energy),
            "salt_level": round(_clip01(salt_level), 3),
        }

    rows = []
    pid = 1

    for subcategory, n_items in drinks_counts.items():
        inserted_specials = special_names.get(subcategory, [])
        generic_names = list(name_pools[subcategory])
        for idx in range(n_items):
            if idx < len(inserted_specials):
                name, exotic_flag = inserted_specials[idx]
            else:
                if generic_names:
                    base = generic_names.pop(0)
                else:
                    base = f"{subcategory.title()} Drink {idx + 1}"
                name = base
                exotic_flag = int(rng.random() < 0.08)
            rows.append(build_product(pid, "drink", subcategory, name, exotic_flag))
            pid += 1

    for subcategory, n_items in snacks_counts.items():
        inserted_specials = special_names.get(subcategory, [])
        generic_names = list(name_pools[subcategory])
        for idx in range(n_items):
            if idx < len(inserted_specials):
                name, exotic_flag = inserted_specials[idx]
            else:
                if generic_names:
                    base = generic_names.pop(0)
                else:
                    base = f"{subcategory.title()} Snack {idx + 1}"
                name = base
                exotic_flag = int(rng.random() < 0.10)
            rows.append(build_product(pid, "snack", subcategory, name, exotic_flag))
            pid += 1

    df = pd.DataFrame(rows)
    assert len(df) == N_PRODUCTS

    # Sichere Datenkonsistenz: genau 40 Drinks und 40 Snacks.
    if (df["category"] == "drink").sum() != N_DRINKS:
        raise ValueError("Die Anzahl der Drinks ist ungleich 40.")
    if (df["category"] == "snack").sum() != N_SNACKS:
        raise ValueError("Die Anzahl der Snacks ist ungleich 40.")

    return df[PRODUCT_COLUMNS]
