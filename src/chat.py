"""Chatbot en ligne de commande (démo du POC).

Usage :  python -m src.chat
Tapez votre question ; « q » pour quitter. Nécessite l'index et la clé Mistral.
"""
from src.rag_chain import ask, build_chain


def main() -> None:
    """Boucle de conversation : une question, une réponse, les sources utilisées."""
    chain = build_chain()
    print("Assistant Puls-Events (tapez 'q' pour quitter)\n")
    while True:
        question = input("Vous : ").strip()
        if question.lower() in {"q", "quit", "exit"}:
            break
        if not question:
            continue
        result = ask(chain, question)
        print(f"\nAssistant : {result['answer']}\n")
        cited = [s for s in result["sources"] if s["cited"]]
        others = [s for s in result["sources"] if not s["cited"]]
        for label, group in (("Événements cités", cited), ("Autres événements consultés", others)):
            if group:
                print(f"{label} :")
                for s in group:
                    print(f"  - {s['title']} ({str(s['start_date'])[:10]}, {s['city']})")
        print()


if __name__ == "__main__":
    main()
