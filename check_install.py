import faiss, langchain, pandas
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os

load_dotenv()
print("FAISS :", faiss.__version__)
print("LangChain :", langchain.__version__)
print("Clé Mistral chargée :", bool(os.getenv("MISTRAL_API_KEY")))

# Test réel de l'API
emb = MistralAIEmbeddings(model="mistral-embed")
vecteur = emb.embed_query("Concert de jazz à Paris")
print("Taille du vecteur :", len(vecteur))  # attendu : 1024