
import requests
import json

url = "https://db.ygoprodeck.com/api/v7/cardinfo.php"

# Télécharger les données
response = requests.get(url, timeout=60)

# Vérifier que la requête a réussi
response.raise_for_status()

# Convertir en JSON
data = response.json()

# Sauvegarder dans un fichier
with open("data/cards.json", "w", encoding="utf-8") as file:
    json.dump(data, file, ensure_ascii=False, indent=2)

print(f"Téléchargement terminé : {len(data['data'])} cartes.")
