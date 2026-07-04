# 📚 DESIGN AND IMPLEMENTATION OF A MULTI-AGENT RAG SYSTEM FOR COLLEGE-LEVEL KNOWLEDGE PROCESSING

An AI-powered academic knowledge processing system that leverages **Multi-Agent Retrieval-Augmented Generation (RAG)** to deliver accurate, context-aware, and source-grounded answers from college-level academic resources. The system combines semantic search, vector databases, Large Language Models (LLMs), and a modular multi-agent architecture to improve the reliability and explainability of educational question answering.

---

## 📖 Abstract

Engineering students often spend significant time searching through lengthy textbooks to find relevant concepts and explanations. Traditional keyword-based search methods fail to capture semantic meaning, while general-purpose AI assistants may generate inaccurate or hallucinated responses without reliable references.

This project presents a **Multi-Agent Retrieval-Augmented Generation (RAG)** system that addresses these challenges through a structured pipeline consisting of document preprocessing, semantic retrieval, answer generation, and response verification. Academic PDF documents are processed into vector embeddings and indexed in a **Qdrant Vector Database**. User queries are analyzed using multiple AI agents, relevant content is retrieved through semantic search, and responses are generated using the **Gemma 2 9B Large Language Model**, accompanied by confidence scores and source citations.

The system provides a scalable, modular, and explainable solution for academic knowledge processing and educational AI applications.

---

# 🎯 Objectives

- Develop an intelligent academic question-answering system using Retrieval-Augmented Generation (RAG).
- Improve academic information retrieval through semantic search.
- Design a modular multi-agent architecture for efficient query processing.
- Reduce hallucinations by grounding responses in retrieved textbook content.
- Generate confidence scores for response reliability.
- Enable students to interact with academic resources using natural language queries.

---

# ✨ Features

- 🤖 Multi-Agent AI Architecture
- 📚 Academic Question Answering
- 🔍 Semantic Search
- 📄 Automatic PDF Processing
- 🧠 Retrieval-Augmented Generation (RAG)
- ☁️ Qdrant Cloud Vector Database
- 💬 Streamlit Web Interface
- 📈 Confidence Score Generation
- 📑 Source Citation Support
- 📂 Dynamic PDF Upload
- ⚡ Fast Vector Retrieval
- 🎓 Subject-aware Question Understanding

---

# 🏗️ System Architecture

```
                      User

                        │

                        ▼

                Streamlit Interface

                        │

                        ▼

                  Orchestrator

       ┌────────────┬────────────┬────────────┬────────────┐

       ▼            ▼            ▼            ▼

 Query          Retrieval      Answer      Verification
Understanding     Agent      Generation        Agent
    Agent                       Agent

                        │

                        ▼

              Qdrant Vector Database

                        │

                        ▼

         BAAI/bge-large-en-v1.5 Embeddings

                        │

                        ▼

                 Gemma 2 9B LLM
```

---

# 🔄 Multi-Agent Workflow

## 1. Query Understanding Agent

- Detects the academic subject.
- Understands user intent.
- Refines the input query.
- Improves retrieval accuracy.

---

## 2. Retrieval Agent

- Converts the query into embeddings.
- Performs semantic similarity search.
- Retrieves the most relevant textbook chunks.
- Applies subject-based filtering.

---

## 3. Answer Generation Agent

- Uses the Gemma 2 9B Language Model.
- Generates answers only from retrieved context.
- Produces source-grounded responses.
- Minimizes hallucinations.

---

## 4. Verification Agent

- Evaluates answer quality.
- Calculates retrieval similarity.
- Measures lexical overlap.
- Assigns confidence levels:

- HIGH
- MEDIUM
- LOW
- NOT_FOUND

---

# 📂 Data Processing Pipeline

```
Academic PDFs

        │

        ▼

Text Extraction (PyMuPDF)

        │

        ▼

Text Cleaning

        │

        ▼

Chunking

        │

        ▼

Embedding Generation

        │

        ▼

Qdrant Vector Database

        │

        ▼

Semantic Retrieval

        │

        ▼

Gemma 2 9B

        │

        ▼

Verified Answer
```

---

# 🛠️ Technology Stack

## Programming Language

- Python

## AI Frameworks

- LangGraph
- LangChain
- Hugging Face Transformers

## Large Language Model

- Gemma 2 9B

## Embedding Model

- BAAI/bge-large-en-v1.5

## Vector Database

- Qdrant Cloud

## Web Framework

- Streamlit

## Document Processing

- PyMuPDF
- pdfplumber

## NLP Libraries

- NLTK
- Sentence Transformers

## Additional Libraries

- PyTorch
- dotenv

---

# 📁 Project Structure

```
multi-agent-rag-system/

│── app.py
│── agents.py
│── orchestrator.py
│── main.py
│── extract_text.py
│── chunk_text.py
│── embed_and_index.py
│── subject_utils.py
│── download_assets.py
│── requirements.txt
│── README.md

├── Textbooks/
├── data/
├── nltk_data/
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/meghanahch1605/multi-agent-rag-system.git
```

Move into the project

```bash
cd multi-agent-rag-system
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment

### Windows

```bash
venv\Scripts\activate
```

### Linux/macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file.

```env
HF_TOKEN=your_huggingface_token

QDRANT_URL=your_qdrant_url

QDRANT_API_KEY=your_qdrant_api_key

QDRANT_COLLECTION=multi_agent_rag
```

---

# ▶️ Running the Project

Start the application using Streamlit.

```bash
streamlit run app.py
```

---

# 📚 Supported Subjects

- Database Management Systems
- Machine Learning
- Operating Systems

---

# 💬 Sample Questions

```
Explain Normalization.

What is Deadlock?

Difference between Process and Thread.

Explain Supervised Learning.

What are ACID Properties?

Explain Gradient Descent.
```

---

# 📊 Performance Evaluation

| Metric | Performance |
|----------|------------:|
| Subject Detection Accuracy | 90% |
| Retrieval Precision | 84% |
| Answer Accuracy | 80% |
| Confidence Accuracy | 87% |
| Average Response Time | ~18 Seconds |

---

# 📈 Results

The proposed Multi-Agent RAG system demonstrates reliable academic question answering through semantic retrieval and response verification.

The system provides:

- Accurate context-aware responses
- Semantic document retrieval
- Confidence score generation
- Source-grounded answers
- Subject classification
- Citation-based verification
- Reduced hallucinations

---

# 🔬 Research Contributions

- Multi-Agent RAG architecture for educational AI
- Semantic academic knowledge retrieval
- Context-grounded answer generation
- Confidence-based response verification
- Explainable AI for academic learning
- Scalable vector search using Qdrant

---

# 🚀 Future Enhancements

- Voice-based interaction
- OCR support for scanned documents
- Multi-language support
- Mobile application
- Chat history
- Student authentication
- Cloud deployment
- Additional academic subjects
- Adaptive learning recommendations

---

# 📄 Research Paper

**Design and Implementation of a Multi-Agent RAG System for College-Level Knowledge Processing**

This project was developed as a B.Tech Final Year Major Project and demonstrates the integration of Retrieval-Augmented Generation, semantic search, vector databases, and multi-agent AI architectures for educational knowledge processing.

---

# 👥 Authors

### Students

- **Chelluri Saiteja**
- **Chollangi Meghana Harini**
- **Chukka Koteswara Rao**

### Project Guide

**Mr. Galla Venkataswamy**  
Assistant Professor  
Department of Computer Science and Engineering (Data Science)  
Raghu Institute of Technology  
Visakhapatnam, Andhra Pradesh, India

---

# 🎓 Academic Information

**Department:** Computer Science and Engineering (Data Science)

**Institution:** Raghu Institute of Technology, Visakhapatnam

**Project Type:** B.Tech Final Year Major Project

**Domain:** Artificial Intelligence • Generative AI • Retrieval-Augmented Generation • Educational Technology

---

# 📚 Keywords

- Multi-Agent Systems
- Retrieval-Augmented Generation (RAG)
- Semantic Search
- Large Language Models
- LangGraph
- LangChain
- Streamlit
- Qdrant
- Hugging Face
- Gemma 2
- Educational AI
- Vector Database
- Academic Question Answering

---

# 📜 License

This project is developed for educational and research purposes. You are welcome to use, modify, and extend this work with proper attribution.

---

## ⭐ Support

If you found this project useful, please consider giving it a **Star ⭐** on GitHub.
