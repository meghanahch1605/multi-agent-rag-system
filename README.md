# DESIGN AND IMPLEMENTATION OF A MULTI-AGENT RAG SYSTEM FOR COLLEGE-LEVEL KNOWLEDGE PROCESSING

An AI-powered academic knowledge processing system that leverages **Multi-Agent Retrieval-Augmented Generation (RAG)** to provide accurate, context-aware, and source-grounded answers from college-level textbooks. The system combines semantic search, vector databases, Large Language Models (LLMs), and a multi-agent architecture to improve the reliability and explainability of academic question answering.

---

## 📖 Project Overview

This project presents the design and implementation of a **Multi-Agent Retrieval-Augmented Generation (RAG)** system developed for academic knowledge processing. The system addresses the limitations of traditional keyword-based search and generic AI chatbots by integrating specialized AI agents for query understanding, semantic retrieval, answer generation, and response verification.

Academic documents are processed through a structured pipeline involving text extraction, preprocessing, chunking, embedding generation, and vector indexing using **Qdrant**. User queries are semantically matched against the indexed knowledge base using **BAAI/bge-large-en-v1.5** embeddings, while responses are generated using the **Gemma 2 9B** Large Language Model. A **Streamlit** web interface enables students to ask questions naturally and receive answers accompanied by confidence scores and source citations.

The proposed architecture improves retrieval accuracy, minimizes hallucinations, and delivers reliable, explainable responses for educational applications.

---

## 🎯 Objectives

- Develop an intelligent academic question-answering system using Retrieval-Augmented Generation (RAG).
- Improve information retrieval through semantic search instead of keyword matching.
- Design a modular multi-agent architecture for efficient query processing.
- Reduce hallucinations by generating answers grounded in retrieved academic content.
- Provide confidence scores and source citations to improve response reliability.
- Enable students to interact with academic textbooks using natural language queries.
