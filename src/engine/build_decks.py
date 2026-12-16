import json
from pathlib import Path


def build_decks(decks, output_dir="data/decks"):
    """Build each deck from card IDs and save it as JSON.

    Args:
        decks: Deck name -> list of card IDs, e.g. {"yugi": [...], "kaiba": [...]}.
        output_dir: Folder where deck_<name>.json files are written.

    Returns:
        Deck name -> list of card dicts.
    """

    # We charge the path of the file where the cards are stored.
    with open("data/cards.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    # Index cards by their main ID and by every alternate artwork ID.
    cards_by_id = {}
    for card in data["data"]:
        cards_by_id[int(card["id"])] = card
        for img in card.get("card_images", []):
            cards_by_id.setdefault(int(img["id"]), card)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {}
    for name, card_ids in decks.items():
        deck = [cards_by_id[int(cid)] for cid in card_ids if int(cid) in cards_by_id]
        missing = [cid for cid in card_ids if int(cid) not in cards_by_id]
        if missing:
            print(f"Missing IDs for {name}: {missing}")
        result[name] = deck

        with open(output_dir / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(deck, f, ensure_ascii=False, indent=2)

    return result

if __name__ == "__main__":

    # We define the list of cards for both players. These are the IDs of the cards in the database.
    cards_ids_yugi = [
        "15025844", "87796900", "87796900", "41392891",
        "46986414", "6368038", "28279543", "91152256",
        "13429800", "90357090", "13039848", "66672569",
        "16972957", "23115241", "36304921", "41218256",
        "47060154", "37120512", "91595718", "53129443",
        "84257639", "93221206", "46474915", "66788016",
        "4206964", "83887306", "19159413", "19159413",
        "12607053", "68005187", "72892473", "46461247",
        "50045299", "59197169", "54652250", "77622396",
        "51482758", "44209392", "13945283", "86325596"

    ]

    cards_ids_kaiba = [
        "89631139", "15303296", "6285791", "5053103",
        "67724379", "30113682", "91939608", "1184620",
        "1784619", "31122090", "63308047", "89494469",
        "16226786", "75499502", "97360116", "47060154",
        "45121025", "4614116", "53129443", "24611934",
        "97590747", "26378150", "73481154", "10202894",
        "81057959", "66788016", "4206964", "83887306",
        "19159413", "83764718", "17814387", "24068492",
        "17985575", "43973174", "54098121", "51482758",
        "86318356", "5318639", "42703248", "34627841"
    ]

    decks = build_decks({
        "yugi": cards_ids_yugi,
        "kaiba": cards_ids_kaiba
    })

    deck_yugi, deck_kaiba = decks["yugi"], decks["kaiba"]
    print("Size of Yugi's deck:", len(deck_yugi))
    print("Size of Kaiba's deck:", len(deck_kaiba))