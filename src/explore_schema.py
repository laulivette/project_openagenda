"""Script d'exploration : affiche les champs du jeu de données et les régions disponibles.

À lancer UNE FOIS avant le pré-processing pour vérifier que les noms de champs
et la valeur de la région correspondent bien à ce que le code attend.

Usage :  python -m src.explore_schema
"""
import requests

from src import config

BASE = f"{config.OPENDATASOFT_DOMAIN}/api/explore/v2.1/catalog/datasets/{config.DATASET_ID}"


def main() -> None:
    """Affiche un enregistrement exemple, puis le nombre d'événements par région."""
    r = requests.get(f"{BASE}/records", params={"limit": 1}, timeout=60)
    r.raise_for_status()
    sample = r.json()["results"][0]
    print("=== Champs d'un enregistrement ===")
    for key, value in sample.items():
        print(f"- {key}: {str(value)[:80]!r}")

    r = requests.get(
        f"{BASE}/records",
        params={"select": "location_region, count(*) as n",
                "group_by": "location_region", "order_by": "n desc", "limit": 30},
        timeout=60,
    )
    r.raise_for_status()
    print("\n=== Événements par région (valeurs exactes à utiliser dans config.REGION) ===")
    for row in r.json()["results"]:
        print(f"- {row['location_region']!r}: {row['n']}")


if __name__ == "__main__":
    main()
