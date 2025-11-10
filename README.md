# Agentic-DB-Personal
Hybrid Router: RAG + NL2SQL Agent

> **An intelligent query routing system that automatically selects between Retrieval-Augmented Generation (RAG) and Text-to-SQL approaches, featuring a novel hybrid scoring mechanism for optimal routing decisions and an interactive web interface.**

**🎯 Multiple Interfaces Available:**
- **V1.0**: Agent-based routing (fast, simple)
- **V2.0**: Hybrid scoring router (accurate, transparent) ✨ **NEW!**
- **Intent Normalization Layer**: Advanced query processing and context management ✨ **NEW!**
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

### **Intent Normalization Layer** → Advanced Query Processing ✨
A sophisticated preprocessing layer that enhances query understanding and routing accuracy:
- **Approach**: Intent recognition, query enhancement, and context management
- **Mechanism**: Multi-stage processing pipeline with entity tracking
- **Output**: Enhanced queries with pronoun resolution and context integration
- **Strengths**: Better query understanding, multi-turn conversation support, improved routing accuracy

**Key Innovation**: The Intent Normalization Layer automatically processes user inputs to distinguish between background information and questions, performs deep query enhancement, and maintains conversation context for improved multi-turn interactions.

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

### 6. **Intent Normalization Layer** ✨
Advanced query preprocessing for improved understanding:
- **Intent Recognition**: Medium-grain classification (academic_query, data_query, concept_explanation, mixed_query, general_question)
- **Query Enhancement**: Deep query rewriting with pronoun replacement and context integration
- **Context Management**: Independent background storage with entity tracking
- **Multi-turn Support**: Conversation history and context-aware processing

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

### Intent Normalization Layer ✨

```
                        User Input
                            │
                            ▼
            ┌───────────────────────────────┐
            │   Intent Normalization Layer  │
            └───────────────┬───────────────┘
                            │
            ┌───────────────┴───────────────┐
            │                               │
            ▼                               ▼
    ┌────────────────┐              ┌────────────────┐
    │  Intent        │              │  Context       │
    │  Recognition   │              │  Manager       │
    │                │              │                │
    │  • Classify    │              │  • Store       │
    │    intent      │              │    background  │
    │  • Extract     │              │  • Track       │
    │    entities    │              │    entities    │
    │  • Separate    │              │  • Maintain    │
    │    background  │              │    history     │
    └────────────────┘              └────────────────┘
            │                               │
            └───────────────┬───────────────┘
                            ▼
            ┌───────────────────────────────┐
            │   Query Enhancement          │
            │                               │
            │  • Pronoun replacement        │
            │  • Context integration        │
            │  • Deep query rewriting       │
            │  • Term expansion             │
            └───────────────┬───────────────┘
                            ▼
                    Enhanced Query
                            │
                            ▼
                    Hybrid Router
```

**Key Characteristics:**
- ✅ Better query understanding through intent classification
- ✅ Multi-turn conversation support with context management
- ✅ Improved routing accuracy via enhanced queries
- ✅ Pronoun resolution and entity tracking
- ⚠️ Additional processing time (~1-2s)
- ⚠️ Additional LLM calls for intent recognition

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

### Intent Normalization Layer Workflow ✨

```
1. User enters query
2. Intent Recognition:
   - Classify intent (academic_query, data_query, etc.)
   - Extract entities and background information
   - Separate questions from context
3. Context Management:
   - Store background information
   - Track entities for pronoun resolution
   - Maintain conversation history
4. Query Enhancement:
   - Replace pronouns with specific entities
   - Integrate relevant context
   - Deep rewrite for better retrieval
5. Enhanced query → Hybrid Router → Tools → Response
```

**Example 1: Multi-turn Conversation**
```
User: "Pieter Abbeel is a professor at UC Berkeley"
→ Intent: data_query, Background: "Pieter Abbeel is a professor at UC Berkeley"
→ Context: Added to conversation history
→ Enhanced: "Pieter Abbeel is a professor at UC Berkeley"

User: "What is his research focus?"
→ Intent: data_query, Query: "What is his research focus?"
→ Context: Found "Pieter Abbeel" in history
→ Enhanced: "What is Pieter Abbeel's research focus?"
→ Router: SQL tool (high confidence)
→ Response: "Pieter Abbeel focuses on reinforcement learning and robotics"
```

**Example 2: Query Enhancement**
```
User: "Tell me about RAG"
→ Intent: concept_explanation
→ Enhanced: "What is Retrieval-Augmented Generation (RAG)? Please explain the definition,
   working principles, application scenarios, and comparisons with other generation models
   like GPT and BERT. Also provide advantages and challenges in NLP field."
→ Router: RAG tool (high confidence)
→ Response: Detailed explanation of RAG technology
```

---

## 📊 V1.0 vs V2.0 vs Intent Normalization Comparison

| Aspect | V1.0 (agent.py) | V2.0 (agent_v2.py) | Intent Normalization Layer |
|--------|-----------------|-------------------|---------------------------|
| **Routing Method** | Agent-based | Hybrid scoring (Vector + LLM) | Preprocessing + Hybrid routing |
| **Scoring** | ❌ Implicit | ✅ Explicit (shows numbers) | ✅ Enhanced query understanding |
| **Multi-Tool** | ❌ No (1 tool only) | ✅ Yes (0/1/2 tools) | ✅ Yes (0/1/2 tools) |
| **Schema Understanding** | ❌ Via docstrings only | ✅ Vectorized schemas | ✅ Vectorized schemas |
| **Confidence** | ❌ No quantification | ✅ Monte Carlo sampling | ✅ Monte Carlo sampling |
| **Tunable** | ❌ Limited | ✅ α, threshold, iterations | ✅ Context management, enhancement |
| **Fallback** | ❌ Always picks tool | ✅ Can reject query | ✅ Can reject query |
| **Multi-turn Support** | ❌ No | ❌ Limited | ✅ Full conversation context |
| **Query Enhancement** | ❌ No | ❌ No | ✅ Deep rewriting & pronoun resolution |
| **API Calls/Query** | ~1-3 | ~7-12 | ~8-13 |
| **Response Time** | ~1-2s (fast) | ~3-5s (slower) | ~4-6s (slowest) |
| **Best For** | Simple queries | Complex/ambiguous queries | Multi-turn conversations & complex queries |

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

**Use Intent Normalization Layer when:**
- You need multi-turn conversation support
- Queries contain pronouns or require context
- You want improved query understanding
- Complex queries need enhancement for better retrieval
- You're working with conversational interfaces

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

# Intent Normalization Layer (optional - has defaults)
ENABLE_INTENT_NORMALIZATION=true    # Enable/disable normalization layer
INTENT_NORMALIZATION_VERBOSE=true   # Show normalization details
MAX_CONTEXT_ENTRIES=10              # Maximum context entries to keep
MAX_ENTITIES=50                     # Maximum entities to track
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

**Option C: V2.0 with Intent Normalization (Advanced)**
```bash
python agent_v2.py  # Now includes Intent Normalization Layer by default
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

============================================================
V2.0 Hybrid Router Configuration
============================================================
Alpha (vector weight):     0.6
Threshold:                 0.75
Num iterations:            5
============================================================

You: Who is Pieter Abbeel?

================================================================================
[Hybrid Router V2.0] Query: 'Who is Pieter Abbeel?'
================================================================================

[Step 1: Vector Similarity Scoring]
  RAG Vector: distance=0.8234, similarity=0.3521
  SQL Vector: distance=0.2156, similarity=0.8225

[LLM Confidence Scoring]
Temperature: 1.0
Iterations: 5

Sampling RAG tool:
  Sample 1/5: NO -> False
  Sample 2/5: NO -> False
  Sample 3/5: YES -> True
  Sample 4/5: NO -> False
  Sample 5/5: NO -> False
  → Confidence for RAG: 20% (1/5 votes)

Sampling SQL tool:
  Sample 1/5: YES -> True
  Sample 2/5: YES -> True
  Sample 3/5: YES -> True
  Sample 4/5: YES -> True
  Sample 5/5: YES -> True
  → Confidence for SQL: 100% (5/5 votes)

[Step 2: Weighted Score Calculation]
Alpha (vector weight): 0.6
Formula: Final = 0.6 * S + 0.4 * C

RAG: 0.6*0.352 + 0.4*0.200 = 0.291
SQL: 0.6*0.823 + 0.4*1.000 = 0.894

[Step 3: Threshold Decision]
Threshold: 75.00%
RAG: 29.13% ✗ FAIL
SQL: 89.38% ✓ PASS

[Decision] Execute SQL only
================================================================================

🗄️ [Executing SQL Expert] (score: 89.38%)

AI: Pieter Abbeel is a professor working on AI Agents and Robotics.

--------------------------------------------------------------------------------
```

---

### Intent Normalization Layer Session Example ✨

```
$ python agent_v2.py

============================================================
V2.0 Hybrid Router Configuration
============================================================
Alpha (vector weight):     0.6
Threshold:                 0.75
Num iterations:            5
------------------------------------------------------------
Intent Normalization Layer:
  Enabled:                 True
  Verbose:                 True
  Max context entries:     10
  Max entities:            50
============================================================

You: Pieter Abbeel is a professor at UC Berkeley

🔍 [Intent Normalizer] Processing input: 'Pieter Abbeel is a professor at UC Berkeley'
📝 [Context Manager] Adding context: 'Pieter Abbeel is a professor at UC Berkeley...' (topic: general)
🎯 [Intent] Type: data_query, Confidence: 0.90
📝 [Query] Original: 'Pieter Abbeel is a professor at UC Berkeley'
✨ [Enhanced] Enhanced: 'Pieter Abbeel is a professor at UC Berkeley'

You: What is his research focus?

🔍 [Intent Normalizer] Processing input: 'What is his research focus?'
📝 [Context Manager] Adding context: 'What is his research focus?...' (topic: general)
🎯 [Intent] Type: data_query, Confidence: 0.90
📝 [Query] Original: 'What is his research focus?'
✨ [Enhanced] Enhanced: 'What is Pieter Abbeel's research focus?'

🗄️ [Executing SQL Expert] (score: 85.42%)

AI: Pieter Abbeel focuses on reinforcement learning and robotics.

You: Tell me about RAG

🔍 [Intent Normalizer] Processing input: 'Tell me about RAG'
📝 [Context Manager] Adding context: 'Tell me about RAG...' (topic: general)
🎯 [Intent] Type: concept_explanation, Confidence: 0.95
📝 [Query] Original: 'Tell me about RAG'
✨ [Enhanced] Enhanced: 'What is Retrieval-Augmented Generation (RAG)? Please explain the definition, working principles, application scenarios, and comparisons with other generation models like GPT and BERT.'

📚 [Executing RAG Expert] (score: 91.25%)

AI: Retrieval-Augmented Generation (RAG) is a technique that combines...
```

---

## 🔧 V2.0 Configuration Guide

### Tuning α (Vector Weight)

Controls the balance between vector similarity and LLM confidence:

```bash
ROUTER_ALPHA=0.7  # Favor objective vector similarity
ROUTER_ALPHA=0.5  # Balanced approach
ROUTER_ALPHA=0.3  # Favor LLM semantic understanding
```

**Guidelines:**
- **α = 0.6-0.7**: Best for well-structured, domain-specific queries
- **α = 0.5**: Good default for mixed queries
- **α = 0.3-0.4**: Better for ambiguous, natural language queries

---

### Tuning Threshold

Controls how confident the router must be to execute tools:

```bash
ROUTER_THRESHOLD=0.80  # Conservative (high precision)
ROUTER_THRESHOLD=0.75  # Balanced (default)
ROUTER_THRESHOLD=0.65  # Aggressive (high recall)
```

**Trade-offs:**
- **High threshold (0.8)**: Fewer false positives, more "cannot answer"
- **Low threshold (0.6)**: Fewer rejections, more false positives

---

### Tuning Confidence Sampling

Controls LLM confidence estimation:

```bash
# Fast but less stable
CONFIDENCE_NUM_ITERATIONS=3
CONFIDENCE_TEMPERATURE=0.8

# Balanced (default)
CONFIDENCE_NUM_ITERATIONS=5
CONFIDENCE_TEMPERATURE=1.0

# Slow but very stable
CONFIDENCE_NUM_ITERATIONS=10
CONFIDENCE_TEMPERATURE=1.5
```

**Guidelines:**
- More iterations = More stable confidence, slower, higher cost
- Higher temperature = More diversity in samples, better uncertainty estimation

---

## 📂 Project Structure

```
Agentic-Database/
│
├── 🎯 Entry Points
│   ├── agent.py                  # V1.0: Agent-based routing
│   ├── agent_v2.py               # V2.0: Hybrid scoring router
│   ├── app.py                    # Web interface (Streamlit)
│   └── run_app.py                # Web app launcher
│
├── 🔧 Core Components
│   ├── tools.py                  # RAG & SQL expert tools
│   ├── llm_provider.py           # Multi-provider LLM setup
│   ├── create_db.py              # Database initialization
│   └── ingest_data.py            # PDF + schema ingestion
│
├── ✨ V2.0 Components
│   ├── router_v2.py              # Hybrid scoring router
│   ├── confidence_scorer.py      # Monte Carlo confidence
│   ├── schema_vectorizer.py      # SQL schema embedding
│   └── config.py                 # Configuration management
│
├── 🎯 Intent Normalization Layer ✨
│   ├── intent_normalizer.py      # Intent recognition & query enhancement
│   ├── context_manager.py        # Context & entity management
│   └── query_processor.py        # Query processing pipeline
│
├── 📊 Evaluation
│   ├── evaluate.py               # V1 vs V2 comparison
│   └── evaluation_report.txt     # Generated evaluation report
│
├── 💾 Data & Storage
│   ├── my_lab.db                 # SQLite database
│   ├── chroma_db/
│   │   ├── example_collection/   # RAG document vectors
│   │   └── sql_schemas/          # SQL schema vectors (V2.0)
│   ├── data/                     # PDF documents
│   │   ├── ICLR-2024-hybrid-llm-*.pdf
│   │   ├── 2024.findings-emnlp-203.pdf
│   │   └── towards-optimizing-sql-generation-tlr24.pdf
│   └── ai-tutor/                 # AI-tutor course material
│       ├── chapter1.json - chapter8.json
│       └── book/
│
└── 📝 Configuration
    ├── requirements.txt          # Python dependencies
    ├── .env                      # Environment variables
    └── README.md                 # This file
```

---

## 🔬 Technical Details

### RAG Pipeline
- **Data Sources**:
  - Academic PDFs (UnstructuredPDFLoader)
  - AI-tutor course material (JSON parser)
  - SQL database schemas (SchemaVectorizer)
- **Splitter**: RecursiveCharacterTextSplitter (chunk=1000, overlap=200)
- **Embeddings**: OpenAI text-embedding-3-large (1536-dim)
- **Vector Store**: ChromaDB (persistent)
- **Retrieval**: LangChain retrieval chain

### SQL Pipeline
- **Database**: SQLite3 (professors ↔ publications)
- **Agent**: OpenAI Tools Agent with SQL toolkit
- **Error Handling**: Automatic parsing recovery
- **Execution**: Safe query execution with validation

### V1.0 Routing
- **Framework**: LangChain OpenAI Tools Agent
- **Model**: GPT-4o-mini (temperature=0)
- **Selection**: Semantic tool docstring matching
- **Iterations**: Max 3 (prevents loops)

### V2.0 Routing
- **Vector Scoring**: L2 distance → similarity normalization
- **LLM Confidence**: Bernoulli sampling with aggregation
- **Fusion**: Linear weighted combination
- **Decision**: Threshold-based multi-tool selection

### Intent Normalization Layer ✨
- **Intent Recognition**: Medium-grain classification with confidence scoring
- **Entity Extraction**: Named entity recognition and tracking
- **Context Management**: Independent background storage with relevance scoring
- **Query Enhancement**: Deep rewriting with pronoun resolution and term expansion
- **Multi-turn Support**: Conversation history and entity continuity

---

## 📊 Evaluation

### Run Comparison Benchmark

```bash
python evaluate.py
```

This compares V1.0 and V2.0 on 23 test queries:
- 6 SQL-only queries
- 6 RAG-only queries
- 4 multi-tool queries
- 3 out-of-scope queries

**Metrics:**
- Overall routing accuracy
- Per-category accuracy
- Average response time
- Detailed scoring breakdown

**Output:** Console display + `evaluation_report.txt`

---

## 🎯 Future Enhancements

### Completed ✅
- ✅ V1.0: Agent-based routing
- ✅ V2.0: Hybrid scoring router
- ✅ SQL schema vectorization
- ✅ Multi-tool execution
- ✅ Evaluation suite

### Completed ✅
- ✅ **Web Interface**: Streamlit UI for interactive usage
- ✅ **Intent Normalization Layer**: Advanced query processing and context management

### Planned 📋
- [ ] **Adaptive Thresholds**: Dynamic threshold based on query complexity
- [ ] **Cache Layer**: Reduce API calls for repeated queries
- [ ] **Logging & Analytics**: Track routing decisions over time
- [ ] **Multi-modal Support**: Image and document understanding
- [ ] **Performance Optimization**: Reduce processing time for real-time applications

---

## 📚 References

This project is inspired by research in:
- **Hybrid LLM Query Routing** (ICLR 2024)
- **Cost-Efficient RAG Systems**
- **Text-to-SQL Optimization**
- **Query Intent Classification**
- **Monte Carlo Methods for Uncertainty Quantification**

Research papers are included in `./data/` directory.

---

## 🤝 Contributing

Contributions welcome! Please feel free to:
- Report issues
- Suggest improvements
- Submit pull requests
- Share evaluation results

---

## 📄 License

MIT License

---

## 👤 Author

**Peng Yicheng** / HKUDS

---

## 🙏 Acknowledgments

Built with:
- [LangChain](https://www.langchain.com/) - Agent framework
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [OpenAI](https://openai.com/) - Embeddings and LLMs
- [DeepSeek](https://www.deepseek.com/) - Cost-efficient execution
- [NumPy](https://numpy.org/) - Numerical computing
- [Pydantic](https://pydantic.dev/) - Data validation

---
