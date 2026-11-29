"""
services
========
EXTERNAL SYSTEMS. Thin clients over things that live outside this codebase.

    config.py         every setting, in one place
    azure_openai.py   Microsoft Foundry - gpt-4.1-mini + text-embedding-3-small
    azure_search.py   Azure AI Search - THE vector store (it-ticket-knowledge)
    blob_storage.py   Azure Blob Storage - source PDFs (kb-documents)

A service knows how to TALK to something. It makes no decisions, holds no
opinions, and has no idea what a support ticket is.

The layering, top to bottom:

    agents/     decide things            (LLM reasoning)
        |
    tools/      do things                (search the KB, ingest documents)
        |
    services/   talk to things           <- YOU ARE HERE
        |
    Microsoft Foundry · Azure AI Search · Azure Blob Storage

THERE IS NO CHROMADB. Azure AI Search is the only vector store; embeddings
live in its content_vector field.
"""
