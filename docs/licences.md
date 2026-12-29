# Data Sources and Licenses

This document tracks all external data sources used in the Residanat RAG project, their licenses, and attribution requirements.

## Wikipedia French Medical Content

**Source**: French Wikipedia (Wikipédia)  
**URL**: https://fr.wikipedia.org/  
**Dump**: https://dumps.wikimedia.org/frwiki/  
**License**: CC BY-SA 4.0 (Creative Commons Attribution-ShareAlike 4.0)  
**Usage**: 296 medical articles listed in `configs/retrieval/corpus_manifest.tsv`

The corpus is read from **FineWiki** (https://huggingface.co/datasets/HuggingFaceFW/finewiki,
CC BY-SA 4.0 / GFDL), an extraction of the August 2025 Wikipedia dumps. The dataset revision is
pinned in `src/ingestion/finewiki.py`, and each chunk keeps the article URL and revision id.

**Attribution**: 
> Content from French Wikipedia is licensed under CC BY-SA 4.0.
> Contributors: https://fr.wikipedia.org/

**Restrictions**:
- Must provide attribution
- Derivative works must be shared under same license
- Commercial use allowed

## Medical Guidelines (PDFs)

### WHO Clinical Guidelines

**Source**: World Health Organization  
**URL**: https://www.who.int/publications/guidelines  
**License**: CC BY-NC-SA 3.0 IGO (varies by document)  
**Usage**: Clinical recommendations for medical education

**Restrictions**:
- Non-commercial use
- Attribution required
- ShareAlike for derivatives

### KDIGO Guidelines 2024

**Source**: Kidney Disease: Improving Global Outcomes  
**URL**: https://kdigo.org/guidelines/  
**License**: CC BY-NC-ND (varies by guideline)  
**Usage**: Nephrology clinical practice guidelines

**Restrictions**:
- Non-commercial use only
- No derivatives
- Attribution required

### ESC Cardiology Guidelines

**Source**: European Society of Cardiology  
**URL**: https://www.escardio.org/Guidelines  
**License**: Proprietary - educational use permitted  
**Usage**: Cardiology clinical guidelines for medical students

**Restrictions**:
- Educational/research use only
- No redistribution
- Copyright © ESC

### ADA Diabetes Guidelines

**Source**: American Diabetes Association  
**URL**: https://diabetesjournals.org/care/issue  
**License**: Standards of Care - educational fair use  
**Usage**: Diabetes management guidelines

**Restrictions**:
- Educational use only
- Citation required
- Copyright © American Diabetes Association

## MediQAl Dataset

**Source**: MediQAl Challenge  
**URL**: https://huggingface.co/datasets/mediqal  
**License**: CC BY 4.0  
**Usage**: Arabic medical question answering evaluation

**Attribution**:
> MediQAl dataset by [authors]. Licensed under CC BY 4.0.

## Models

### Sentence Transformers (Embeddings)

**Model**: intfloat/multilingual-e5-small  
**Source**: Hugging Face / intfloat  
**License**: MIT  
**Usage**: Multilingual dense retrieval

### Cross-Encoder Reranker

**Model**: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1  
**Source**: Hugging Face / cross-encoder  
**License**: Apache 2.0  
**Usage**: Re-ranking retrieved passages

### LLM (Ollama)

**Model**: llama3.1 / mistral  
**Source**: Ollama local deployment  
**License**: Apache 2.0 (Llama 3.1) / Apache 2.0 (Mistral)  
**Usage**: Answer generation

## Research Use Statement

This project is a **research prototype** for the Tunisian medical residency exam (résidanat). It is intended for:
- Academic research
- Educational purposes
- Technical demonstration

**NOT for**:
- Clinical decision-making
- Medical diagnosis
- Production medical systems

## Compliance Notes

1. **No patient data**: This system uses only publicly available medical knowledge
2. **Educational fair use**: Guidelines are used for education, not commercial purposes
3. **Attribution**: All sources are properly cited in generated answers
4. **No redistribution**: Large files (dumps, PDFs) are kept outside Git repository
5. **Derivative works**: This codebase is MIT licensed, but data retains original licenses

## Data Sharing

Large files are shared via:
- **Google Drive** (private link, team access only)
- **Hugging Face Datasets** (private dataset for processed chunks)

Access link: [To be added by team]

## Questions?

For licensing questions, contact:
- Dr. Nizar Omheni (supervisor)
- Rihem Ben Tekaya (data/retrieval)
- Hiba Ibraham (generation/cross-lingual)

---
Last updated: 2026-11-25
