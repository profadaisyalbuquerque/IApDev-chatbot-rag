# app/services/rag_llm.py

# A classe ChatHuggingFace é a ponte moderna entre o LangChain e a API de Provedores
from langchain_huggingface import ChatHuggingFace
# O InferenceClient é a ferramenta para interagir com a API do Hugging Face e seus parceiros
from huggingface_hub import InferenceClient
from app.core.config import settings

def get_llm():
    """
    Retorna a instância do LLM, configurado para usar um endpoint de Provedor de Inferência.
    """
    # Para esta abordagem, vamos sempre usar o endpoint, ignorando a flag 'use_local_llm'
    # pois o objetivo é obter a máxima qualidade.

    # O InferenceClient usará o token que foi salvo globalmente com 'huggingface-cli login'.
    # Nós só precisamos especificar o provedor que serve o modelo.
    client = InferenceClient(
        provider="fireworks-ai"
    )

    # Criamos a instância do LLM usando a classe ChatHuggingFace
    llm = ChatHuggingFace(
        client=client,
        model="deepseek-ai/DeepSeek-V3-0324",
        model_kwargs={
            "max_tokens": 512,
            "temperature": 0.1,
            "repetition_penalty": 1.1 
        }
    )
    
    return llm