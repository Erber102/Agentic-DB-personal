# Agentic-DB-Personal
Hybrid Router: RAG + NL2SQL Agent

> **An intelligent query routing system that automatically selects between Retrieval-Augmented Generation (RAG) and Text-to-SQL approaches, featuring a novel hybrid scoring mechanism for optimal routing decisions and an interactive web interface.**

**🎯 Multiple Interfaces Available:**
- **V1.0**: Agent-based routing (fast, simple)
- **V2.0**: Hybrid scoring router (accurate, transparent) ✨ **NEW!**
- **Web Interface**: Interactive Streamlit UI for easy usage 🚀

---

## 📖 Project Evolution Story

This project explores intelligent query routing in hybrid RAG+SQL systems through two progressive implementations:

### **V1.0: Agent-Based Routing** → Foundation
The initial implementation uses LangChain's OpenAI Tools Agent to route queries:
- **Approach**: Semantic tool selection via LLM agent
- **Mechanism**: Tool docstrings guide routing decisions
- **Output**: Single tool execution (RAG OR SQL)
- **Strengths**: Fast, simple, low API cost

### **V2.0: Hybrid Scoring Router** → Innovation ✨
An advanced routing system combining multiple signals for better decisions:
- **Approach**: Dual-scoring mechanism (Vector Similarity + LLM Confidence)
- **Mechanism**: Weighted fusion with configurable parameters
- **Output**: 0, 1, or 2 tools based on confidence threshold
- **Strengths**: Transparent, configurable, handles multi-tool queries

**Key Innovation**: V2.0 implements a **hybrid scoring function** that fuses objective vector similarity with subjective LLM confidence through Monte Carlo sampling, enabling more accurate and explainable routing decisions.

---

## 🚀 Innovation Highlights

### 1. **Dual-Scoring Mechanism** (V2.0)
Combines two complementary signals:
- **Vector Similarity (S)**: Objective semantic matching against document/schema embeddings
- **LLM Confidence (C)**: Subjective intent understanding via high-temperature sampling

**Formula**: `Final_score = α × S + (1-α) × C`

This approach addresses the limitations of single-signal routing:
- Pure vector search misses semantic nuances
- Pure LLM decision lacks grounding in actual content

### 2. **SQL Schema Vectorization** (V2.0)
Novel approach to understanding database structure:
- Automatically extracts table/column schemas from SQLite
- Generates semantic descriptions for better matching
- Stores in dedicated vector collection
- Enables similarity search against database structure

### 3. **Monte Carlo Confidence Estimation** (V2.0)
High-temperature LLM sampling for uncertainty quantification:
- Sample LLM multiple times (default: 5x) with temperature=1.0
- Count frequency of YES/NO decisions
- Calculate confidence as proportion of votes
- More robust than single-shot classification

### 4. **Multi-Tool Execution** (V2.0)
Unlike binary routers, V2.0 can:
- Execute **both** RAG and SQL for complex queries
- Execute **one** tool for clear queries
- Execute **neither** for low-confidence queries (fallback)
- Prioritize execution order by confidence scores

### 5. **Cost-Optimized Multi-Model Architecture**
- **Router LLM**: GPT-4o-mini for routing decisions
- **Confidence LLM**: High-temperature GPT-4o-mini for sampling
- **Tool LLMs**: DeepSeek/Gemini/Custom for cost-efficient execution

---

## 📐 System Architecture

### V1.0: Agent-Based Routing

```
                    User Query
                        │
                        ▼
            ┌───────────────────────┐
            │   LangChain Agent     │
            │   (GPT-4o-mini)       │
            │   Semantic Selection  │
            └───────────┬───────────┘
                        │
            ┌───────────┴───────────┐
            │                       │
            ▼                       ▼
    ┌──────────────┐        ┌──────────────┐
    │  RAG Expert  │   OR   │  SQL Expert  │
    │              │        │              │
    │  ChromaDB    │        │  SQLite DB   │
    │  Documents   │        │  Tables      │
    └──────────────┘        └──────────────┘
            │                       │
            └───────────┬───────────┘
                        │
                    Response
```

**Key Characteristics:**
- ✅ Fast routing (~1-2s)
- ✅ Simple implementation
- ✅ Binary decision (one tool)
- ❌ Black-box routing
- ❌ No multi-tool support

---

### V2.0: Hybrid Scoring Router ✨

```
                        User Query
                            │
                            ▼
            ┌───────────────────────────────┐
            │   Hybrid Scoring Router       │
            └───────────────┬───────────────┘
                            │
            ┌───────────────┴───────────────┐
            │                               │
            ▼                               ▼
    ┌────────────────┐              ┌────────────────┐
    │  RAG Scoring   │              │  SQL Scoring   │
    │                │              │                │
    │  ① Vector      │              │  ① Vector      │
    │     Similarity │              │     Similarity │
    │     (S_rag)    │              │     (S_sql)    │
    │                │              │                │
    │     Search in  │              │     Search in  │
    │     RAG docs   │              │     SQL schemas│
    │                │              │                │
    │  ② LLM         │              │  ② LLM         │
    │     Confidence │              │     Confidence │
    │     (C_rag)    │              │     (C_sql)    │
    │                │              │                │
    │     Monte Carlo│              │     Monte Carlo│
    │     Sampling 5x│              │     Sampling 5x│
    └────────────────┘              └────────────────┘
            │                               │
            └───────────────┬───────────────┘
                            ▼
            ┌───────────────────────────────┐
            │  Weighted Calculation         │
            │                               │
            │  Final_rag = α·S_rag +        │
            │              (1-α)·C_rag      │
            │                               │
            │  Final_sql = α·S_sql +        │
            │              (1-α)·C_sql      │
            │                               │
            │  (default α = 0.6)            │
            └───────────────┬───────────────┘
                            ▼
            ┌───────────────────────────────┐
            │  Threshold Decision           │
            │  (default threshold = 75%)    │
            │                               │
            │  • Both ≥75% → Execute both   │
            │  • One ≥75%  → Execute one    │
            │  • None ≥75% → Fallback       │
            └───────────────┬───────────────┘
                            ▼
            ┌───────────────────────────────┐
            │  Sequential Tool Execution    │
            │  (Higher confidence first)    │
            └───────────────┬───────────────┘
                            │
            ┌───────────────┴───────────────┐
            │                               │
            ▼                               ▼
    ┌──────────────┐              ┌──────────────┐
    │  RAG Expert  │              │  SQL Expert  │
    │              │              │              │
    │  ChromaDB    │              │  SQLite DB   │
    │  Documents   │              │  Tables      │
    └──────────────┘              └──────────────┘
            │                               │
            └───────────────┬───────────────┘
                            │
                    Combined Response
```

**Key Characteristics:**
- ✅ Transparent scoring (see all numbers)
- ✅ Multi-tool support (0/1/2 tools)
- ✅ Configurable (α, threshold, iterations)
- ✅ SQL schema understanding
- ⚠️ Slower (~3-5s due to sampling)
- ⚠️ Higher API cost (more LLM calls)

---

## 🔄 Workflow Comparison

### V1.0 Workflow

```
1. User enters query
2. LangChain agent analyzes query + tool docstrings
3. Agent selects ONE tool (RAG or SQL)
4. Execute selected tool
5. Return response
```

**Example:**
```
Query: "Who is Pieter Abbeel?"
→ Agent thinks: "This is about a professor"
→ Selects: SQL tool
→ Executes: SQL agent queries database
→ Response: "Pieter Abbeel is a professor working on AI Agents and Robotics"
```

---

### V2.0 Workflow ✨

```
1. User enters query
2. Embed query with text-embedding-3-large
3. PARALLEL scoring:
   3a. Vector Similarity:
       - Search RAG documents → S_rag
       - Search SQL schemas → S_sql
   3b. LLM Confidence:
       - Sample LLM 5x for RAG → C_rag
       - Sample LLM 5x for SQL → C_sql
4. Calculate weighted scores:
   - Final_rag = 0.6 × S_rag + 0.4 × C_rag
   - Final_sql = 0.6 × S_sql + 0.4 × C_sql
5. Threshold decision (75%):
   - If both ≥75%: Execute both (higher first)
   - If one ≥75%: Execute that one
   - If none ≥75%: Return "low confidence" message
6. Execute selected tool(s)
7. Return response(s)
```

**Example 1: Single Tool**
```
Query: "Who is Pieter Abbeel?"
→ Scoring:
   RAG: S=0.45, C=0.20 → Final=0.35 (35%) ✗
   SQL: S=0.89, C=0.80 → Final=0.85 (85%) ✓
→ Decision: Execute SQL only (above 75%)
→ Response: "Pieter Abbeel is a professor working on AI Agents and Robotics"
```

**Example 2: Multi-Tool**
```
Query: "What professors published papers about RAG?"
→ Scoring:
   RAG: S=0.92, C=0.90 → Final=0.91 (91%) ✓
   SQL: S=0.85, C=0.70 → Final=0.79 (79%) ✓
→ Decision: Execute both (RAG first, then SQL)
→ Response:
   [RAG]: "Papers discuss RAG concepts, cost efficiency..."
   [SQL]: "Dan Klein published papers on NLP..."
```

---

## 📊 V1.0 vs V2.0 Comparison

| Aspect | V1.0 (agent.py) | V2.0 (agent_v2.py) |
|--------|-----------------|-------------------|
| **Routing Method** | Agent-based | Hybrid scoring (Vector + LLM) |
| **Scoring** | ❌ Implicit | ✅ Explicit (shows numbers) |
| **Multi-Tool** | ❌ No (1 tool only) | ✅ Yes (0/1/2 tools) |
| **Schema Understanding** | ❌ Via docstrings only | ✅ Vectorized schemas |
| **Confidence** | ❌ No quantification | ✅ Monte Carlo sampling |
| **Tunable** | ❌ Limited | ✅ α, threshold, iterations |
| **Fallback** | ❌ Always picks tool | ✅ Can reject query |
| **API Calls/Query** | ~1-3 | ~7-12 |
| **Response Time** | ~1-2s (fast) | ~3-5s (slower) |
| **Best For** | Simple queries | Complex/ambiguous queries |

### When to Use Each Version

**Use V1.0 when:**
- Speed is critical
- Queries are clearly RAG or SQL
- You need minimal API cost
- Simple routing is sufficient

**Use V2.0 when:**
- Accuracy is more important than speed
- Queries are ambiguous or complex
- You need multi-source answers
- You want transparent routing decisions
- You need to debug routing behavior

---

## 🛠️ Quick Start

### Prerequisites

- Python 3.8+
- OpenAI API key (required)
- DeepSeek/Gemini API keys (optional, for cost optimization)

### Installation

**Step 1: Clone and Install**
```bash
git clone <your-repo-url>
cd Agentic-Database
pip install -r requirements.txt
```

**Step 2: Configure Environment**

Create `.env` file:
```env
# Required
OPENAI_API_KEY=your_openai_api_key_here

# Tool Model Selection (1=DeepSeek, 2=GPT-4o-mini, 3=Gemini, 4=Custom)
CHOOSEN_MODEL=1

# Optional: Model API Keys
DEEPSEEK_API_KEY=your_deepseek_key
GOOGLE_API_KEY=your_google_key

# V2.0 Configuration (optional - has defaults)
ROUTER_ALPHA=0.6                    # Vector weight (0-1)
ROUTER_THRESHOLD=0.75               # Execution threshold (0-1)
CONFIDENCE_NUM_ITERATIONS=5         # LLM samples
CONFIDENCE_TEMPERATURE=1.0          # Sampling temperature
ROUTER_VERBOSE=true                 # Show scoring details
```

**Step 3: Setup Data**
```bash
# Initialize database
python create_db.py

# Ingest PDFs and vectorize schemas
# (Place your PDFs in ./data/ first)
python ingest_data.py
```

**Step 4: Run Router**

**Option A: V1.0 (Fast, Simple)**
```bash
python agent.py
```

**Option B: V2.0 (Accurate, Transparent)**
```bash
python agent_v2.py
```

**Option C: Web Interface (Interactive)**
```bash
# Using launcher script (recommended)
python run_app.py

# Or directly with Streamlit
streamlit run app.py
```
The web interface will open automatically at `http://localhost:8501`.

---

## 🌐 Web Interface Features

### Interactive Chat Interface
- **Natural Language Q&A**: Ask questions in plain English
- **Real-time Responses**: Instant answers with source citations
- **Document Inspection**: View retrieved documents with source attribution
- **Chat History**: Maintains conversation context

### Configuration Panel
- **LLM Model Selection**: Choose between GPT-4o-mini, GPT-4o, or GPT-3.5-turbo
- **Similarity Threshold**: Control semantic search strictness (0.0-1.0)
- **Result Count**: Adjust number of retrieved documents (1-10)
- **System Status**: Monitor vector database and LLM availability

### Multi-Source Search
Search across all integrated data sources:
- **📚 Academic Papers**: Research on LLM routing and SQL generation
- **🎓 AI-Tutor Material**: Deep learning course content with mathematical foundations
- **💾 Database Schemas**: SQL table structures and relationships

### Usage Tips
1. **Start Simple**: Begin with straightforward questions about professors or research topics
2. **Adjust Settings**: Lower similarity thresholds for broader search, higher for precision
3. **Inspect Sources**: Expand "Retrieved Documents" to understand the information sources
4. **Experiment**: Try different query phrasings to see how the system responds

### Quick Launch
```bash
# One-click startup with dependency checks
python run_app.py

# Or directly with Streamlit
streamlit run app.py
```

The interface automatically opens at `http://localhost:8501` and provides a user-friendly way to explore the full capabilities of the Agentic Database system.

---

## 💡 Example Usage

### V1.0 Session Example

```
$ python agent.py

🤖 Hybrid Router Agent initialized!
Type 'quit' to exit

You: Who is Pieter Abbeel?

[Agent Reasoning...]
AI: Pieter Abbeel is a professor working on AI Agents and Robotics.

You: What is RAG?

[Agent Reasoning...]
AI: Retrieval-Augmented Generation is a technique that combines...
```

---

### V2.0 Session Example

```
$ python agent_v2.py

