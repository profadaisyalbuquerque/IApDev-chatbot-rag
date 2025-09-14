# app/services/rag_llm.py

# Imports necessários para rodar o modelo localmente
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

def get_llm():
    """
    Carrega e retorna a instância do LLM local (flan-t5-base).
    """
    # Carrega um modelo robusto e compatível para rodar localmente
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            temperature=0.1,
            repetition_penalty=1.1,
            do_sample=True
            )

    return HuggingFacePipeline(pipeline=pipe)