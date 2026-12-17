# Prompt Configuration & Template Usage Guide

This guide explains how to use [prompt_config.py](file:///c:/llm/RAG/app/prompt_config.py) to manage **separate registries for system prompts and user prompts**, reference templates by name, supply custom variables, pre-bind partial contexts, and integrate with LangChain or RAG agent nodes.

---

## 1. Quick Start

`app.prompt_config` exposes `PromptTemplate`, `PromptConfig`, `RenderedPromptPair`, and the default `prompt_config` singleton (mirroring `settings` in [config.py](file:///c:/llm/RAG/app/config.py)).

System prompts and user prompts are stored and called separately (`render_system_prompt()` vs. `render_user_prompt()`), or rendered together via `render_pair()`.

```python
from app.prompt_config import prompt_config

print("System prompts:", prompt_config.system_names)
print("User prompts:", prompt_config.user_names)

system_msg = prompt_config.render_system_prompt(
    "rag_system",
    tone="warm and evidence-based",
)
user_msg = prompt_config.render_user_prompt(
    "rag_answer",
    question="What sensory-friendly process art activities help a 4-year-old?",
    context="Open-ended clay and finger-paint trays support graded tactile exploration.",
    audience="Educator",
)
print("SYSTEM:\n", system_msg, sep="")
print("\nUSER:\n", user_msg, sep="")
```

**Sample Output:**

```text
System prompts: ['rag_system', 'entry_router_system', 'query_router_system', 'query_rewrite_system', 'context_grader_system', 'hallucination_check_system', 'summarization_system', 'metadata_extraction_system', 'structured_answer_system']
User prompts: ['entry_router', 'query_router', 'query_rewrite', 'rag_answer', 'context_grader', 'hallucination_check', 'summarization', 'metadata_extraction', 'structured_answer']
SYSTEM:
You are an expert assistant specializing in neurodivergent education and developmental neuroscience.
Respond in a warm and evidence-based tone.
Ground every claim in verified retrieved evidence, clearly distinguish educational or pedagogical strategies from medical diagnosis or treatment, and never fabricate citations, statistics, or clinical recommendations.

USER:
Target Audience: Educator
Additional Instructions: Cite source files or evidence sources where available.

Use ONLY the retrieved context below to answer the question. If the context does not contain enough information, state what is missing explicitly.

Retrieved Context:
"""
Open-ended clay and finger-paint trays support graded tactile exploration.
"""

Question:
What sensory-friendly process art activities help a 4-year-old?

Answer:
```

---

## 2. Built-In System & User Prompt Templates

### Built-In System Prompts (`system_names`)

| System Prompt Name | Purpose | Required Variables | Optional Variables (with Defaults) |
|---|---|---|---|
| `rag_system` | Core assistant persona & non-diagnostic clinical guardrails | *(none)* | `domain`, `tone` |
| `entry_router_system` | Deterministic intent routing instructions for the agent entry node | *(none)* | `allowed_routes` |
| `query_router_system` | Instructions for splitting queries into Layer 2 filters + semantic query | *(none)* | *(none)* |
| `query_rewrite_system` | Instructions for rewriting follow-up queries without answering | *(none)* | *(none)* |
| `context_grader_system` | Strict retrieval relevance grading instructions (JSON only) | *(none)* | *(none)* |
| `hallucination_check_system` | Claim-level faithfulness auditing instructions (JSON only) | *(none)* | *(none)* |
| `summarization_system` | Evidence-preserving scientific summarization persona | *(none)* | `audience` |
| `metadata_extraction_system` | 3-layer chunk metadata extraction engine instructions | *(none)* | *(none)* |
| `structured_answer_system` | Enforces JSON output matching a target class structure & custom params | *(none)* | `domain`, `output_schema` |

### Built-In User Prompts (`user_names`)

| User Prompt Name | Purpose | Required Variables | Optional Variables (with Defaults) |
|---|---|---|---|
| `entry_router` | Agent entry-node user prompt with history and incoming query | `query` | `conversation_history=""` |
| `query_router` | Splits a user question into Layer 2 filters and `semantic_query` | `query` | `age_bands`, `audiences` |
| `query_rewrite` | Rewrites a follow-up question into a standalone query | `query` | `conversation_history=""` |
| `rag_answer` | Synthesizes a grounded answer from retrieved context | `context`, `question` | `audience`, `instructions` |
| `context_grader` | Evaluates whether retrieved context is relevant & sufficient | `question`, `context` | *(none)* |
| `hallucination_check` | Checks whether a draft answer is grounded in context | `context`, `answer` | *(none)* |
| `summarization` | Summarizes content in 2–4 sentences | `content` | `focus` |
| `metadata_extraction` | Extracts 3-layer chunk metadata signals | `chunk_text` | `document_title=""`, `section_breadcrumbs=""` |
| `structured_answer` | Answers a query using custom query params and a target class structure | `output_schema`, `query` | `query_params="{}"`, `context=""`, `instructions` |

---

## 3. Referencing System vs. User Prompts by Name

Use the dedicated methods to look up, check existence, and inspect variables separately for system prompts and user prompts:

```python
from app.prompt_config import prompt_config

print("Has system entry_router_system?", prompt_config.has_system_prompt("entry_router_system"))
print("Has user entry_router?", prompt_config.has_user_prompt("entry_router"))

sys_tpl = prompt_config.get_system_prompt("entry_router_system")
usr_tpl = prompt_config.get_user_prompt("entry_router")

print("System role:", sys_tpl.role, "| variables:", sys_tpl.variables)
print("User role:", usr_tpl.role, "| required:", usr_tpl.required_variables)
print("System variables lookup:", prompt_config.get_system_variables("rag_system"))
print("User variables lookup:", prompt_config.get_user_variables("rag_answer"))
```

**Sample Output:**

```text
Has system entry_router_system? True
Has user entry_router? True
System role: system | variables: ('allowed_routes',)
User role: user | required: ('query',)
System variables lookup: ('domain', 'tone')
User variables lookup: ('audience', 'instructions', 'context', 'question')
```

> [!NOTE]
> `get_system_prompt(name)` only searches system prompts and `get_user_prompt(name)` only searches user prompts—calling `get_system_prompt("rag_answer")` raises `KeyError`. You can also copy each registry independently via `list_system_prompts()` and `list_user_prompts()`.

---

## 4. Feeding Custom Variables

Both `render_system_prompt()` / `format_system_prompt()` and `render_user_prompt()` / `format_user_prompt()` accept custom variables via keyword arguments, a mapping dictionary, or both combined (precedence: `defaults` < `variables` mapping < `**kwargs`).

### Calling System & User Prompts Separately

```python
# System prompt with custom variable
sys_msg = prompt_config.render_system_prompt(
    "summarization_system",
    audience="Pediatric Occupational Therapists",
)

# User prompt with mapping + keyword override
base_vars = {
    "context": "Visual schedules reduce transition unpredictability (NAEYC).",
    "question": "How do visual schedules support transitions?",
    "audience": "Caregiver",
}
usr_msg = prompt_config.render_user_prompt("rag_answer", base_vars, audience="Clinician")

print("SYSTEM:\n", sys_msg, sep="")
print("\nUSER:\n", usr_msg, sep="")
```

**Sample Output:**

```text
SYSTEM:
You are a scientific summarization specialist writing for Pediatric Occupational Therapists.
Preserve empirical findings, target age ranges, neurodevelopmental terminology, and cited authorities without adding unsupported claims.

USER:
Target Audience: Clinician
Additional Instructions: Cite source files or evidence sources where available.

Use ONLY the retrieved context below to answer the question. If the context does not contain enough information, state what is missing explicitly.

Retrieved Context:
"""
Visual schedules reduce transition unpredictability (NAEYC).
"""

Question:
How do visual schedules support transitions?

Answer:
```

### Rendering a `(system, user)` Pair Together with `render_pair()`

When an agent node needs both prompts in one call, `render_pair()` renders each from its own registry and returns a `RenderedPromptPair(system=..., user=...)` named tuple (which supports both `.system` / `.user` attributes and tuple unpacking):

```python
pair = prompt_config.render_pair(
    "entry_router_system",
    "entry_router",
    system_variables={"allowed_routes": "'rag_retrieval', 'clarify'"},
    user_variables={
        "query": "Can you suggest tactile play ideas?",
        "conversation_history": "",
    },
)

print("pair.system:\n", pair.system, sep="")
print("\npair.user:\n", pair.user, sep="")
```

**Sample Output:**

```text
pair.system:
You are an intent classification and routing engine for a neurodivergent education and developmental neuroscience assistant.
Classify each incoming message into exactly one route from: 'rag_retrieval', 'clarify'.
Return valid JSON only with no surrounding prose.

pair.user:
Analyze the incoming user message and classify the request intent.
Available routes: 'rag_retrieval', 'clarify', 'direct_response', 'out_of_scope'.
Return JSON with keys: 'route', 'reason', and 'needs_retrieval' (boolean).

Conversation History:


User Message:
Can you suggest tactile play ideas?
```

### Strict Validation & Error Handling

- **Missing required variables** raise `KeyError`.
- **Extra unused variables** are ignored by default, or raise `ValueError` when `strict=True`:

```python
try:
    prompt_config.render_user_prompt("rag_answer", question="How does scaffolding work?")
except KeyError as err:
    print(err)

try:
    prompt_config.render_user_prompt(
        "summarization",
        content="Short text.",
        unused_key="extra",
        strict=True,
    )
except ValueError as err:
    print(err)
```

**Sample Output:**

```text
"Missing required variable(s) ['context'] for prompt template 'rag_answer'."
Unexpected variable(s) ['unused_key'] for prompt template 'summarization'. Expected variables: ['focus', 'content'].
```

---

## 5. Pre-Binding Variables with `partial_system_prompt()` & `partial_user_prompt()`

Use `partial_system_prompt()` and `partial_user_prompt()` to create pre-bound `PromptTemplate` copies without mutating the registry:

```python
clinical_sys_tpl = prompt_config.partial_system_prompt(
    "rag_system",
    domain="sensory modulation and executive function",
)
educator_usr_tpl = prompt_config.partial_user_prompt(
    "rag_answer",
    audience="Educator",
    instructions="Include classroom accommodations and cite evidence_source.",
)

print(clinical_sys_tpl.render())
print("---")
print(educator_usr_tpl.required_variables)
print(
    educator_usr_tpl.render(
        context="Chunked visual timers help pace multi-step activities.",
        question="How can timers support executive function?",
    )
)
```

**Sample Output:**

```text
You are an expert assistant specializing in sensory modulation and executive function.
Respond in a supportive, evidence-based, and neurodiversity-affirming tone.
Ground every claim in verified retrieved evidence, clearly distinguish educational or pedagogical strategies from medical diagnosis or treatment, and never fabricate citations, statistics, or clinical recommendations.
---
('context', 'question')
Target Audience: Educator
Additional Instructions: Include classroom accommodations and cite evidence_source.

Use ONLY the retrieved context below to answer the question. If the context does not contain enough information, state what is missing explicitly.

Retrieved Context:
"""
Chunked visual timers help pace multi-step activities.
"""

Question:
How can timers support executive function?

Answer:
```

---

## 6. Registering Custom System & User Prompts (Same-Name Isolation)

Because system and user prompts live in separate registries, you can even reuse the same logical node name (e.g., `"entry"`) in both registries without collision:

```python
from app.prompt_config import PromptConfig, PromptTemplate

cfg = PromptConfig(include_defaults=False)

cfg.register_system_prompt(
    "entry",
    "You are a {mode} router for {domain}.",
    defaults={"mode": "strict JSON"},
)
cfg.register_user_prompt(
    "entry",
    "Route this {domain} query: {query}",
)

# Shared variables passed to render_pair() feed both prompts
system_msg, user_msg = cfg.render_pair(
    "entry",
    "entry",
    domain="NeuroRAG",
    query="Explain working memory",
)
print(system_msg)
print(user_msg)
```

**Sample Output:**

```text
You are a strict JSON router for NeuroRAG.
Route this NeuroRAG query: Explain working memory
```

- Pass `overwrite=False` to `register_system_prompt(...)` / `register_user_prompt(...)` to raise `ValueError` on duplicate names.
- Call `unregister_system_prompt(name)` or `unregister_user_prompt(name)` to remove a prompt.
- Escape literal JSON braces as `{{` and `}}` inside templates that also use `{variable}` placeholders.

---

## 7. Class-Structured Answers & Custom Query Parameters

Use the `structured_answer_system` / `structured_answer` templates (or `render_structured_prompt()`) when you want the model to accept arbitrary custom query parameters and produce JSON conforming to a specific Python class structure (`BaseModel`, `@dataclass`, `TypedDict`, annotated class, JSON schema `dict`, or string).

```python
from typing import List, Optional
from pydantic import BaseModel, Field
from app.prompt_config import prompt_config


class StrategyAnswer(BaseModel):
    summary: str = Field(description="Concise evidence-backed summary")
    strategies: List[str]
    age_band: Optional[str] = None


pair = prompt_config.render_structured_prompt(
    query="What sensory-friendly process art activities help a 4-year-old?",
    output_structure=StrategyAnswer,
    context="Open-ended clay and finger-paint trays support graded tactile exploration.",
    query_params={"age_band": "4-8", "audience": "Educator"},
    neurotype="Autism",
    max_strategies=3,
)
print("SYSTEM:\n", pair.system, sep="")
print("\nUSER:\n", pair.user, sep="")
```

**Sample Output:**

```text
SYSTEM:
You are a precision structured-output assistant specializing in neurodivergent education and developmental neuroscience.
Tailor your answer to all supplied custom query parameters and retrieved context.
Return ONLY valid JSON conforming strictly to the target class structure:
Class: StrategyAnswer
JSON Schema:
{
  "properties": {
    "summary": {
      "description": "Concise evidence-backed summary",
      "title": "Summary",
      "type": "string"
    },
    "strategies": {
      "items": {
        "type": "string"
      },
      "title": "Strategies",
      "type": "array"
    },
    "age_band": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Age Band"
    }
  },
  "required": [
    "summary",
    "strategies"
  ],
  "title": "StrategyAnswer",
  "type": "object"
}

Do not include markdown code fences, commentary, or fields outside the class structure.

USER:
Answer the query below according to the target class structure and custom query parameters.

Target Class Structure:
Class: StrategyAnswer
JSON Schema:
{
  "properties": {
    "summary": {
      "description": "Concise evidence-backed summary",
      "title": "Summary",
      "type": "string"
    },
    "strategies": {
      "items": {
        "type": "string"
      },
      "title": "Strategies",
      "type": "array"
    },
    "age_band": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Age Band"
    }
  },
  "required": [
    "summary",
    "strategies"
  ],
  "title": "StrategyAnswer",
  "type": "object"
}

Custom Query Parameters:
{
  "age_band": "4-8",
  "audience": "Educator",
  "neurotype": "Autism",
  "max_strategies": 3
}

Additional Instructions: Populate every required field accurately based on the context and parameters.

Context:
"""
Open-ended clay and finger-paint trays support graded tactile exploration.
"""

Query:
What sensory-friendly process art activities help a 4-year-old?

Structured JSON Answer:
```

You can also pass a class directly to `render_user_prompt("structured_answer", ...)` without calling `render_structured_prompt()`:

```python
from dataclasses import dataclass

@dataclass
class QuickTip:
    title: str
    steps: list[str]
    caution: str = "Non-diagnostic"

user_msg = prompt_config.render_user_prompt(
    "structured_answer",
    query="How do visual timers help?",
    output_schema=QuickTip,
    query_params={"age_band": "6-12", "setting": "classroom"},
)
print(user_msg)
```

**Sample Output:**

```text
Answer the query below according to the target class structure and custom query parameters.

Target Class Structure:
Class: QuickTip
JSON Schema:
{
  "title": "QuickTip",
  "type": "object",
  "properties": {
    "title": {
      "type": "str"
    },
    "steps": {
      "type": "list[str]"
    },
    "caution": {
      "type": "str",
      "default": "Non-diagnostic"
    }
  },
  "required": [
    "title",
    "steps"
  ]
}

Custom Query Parameters:
{
  "age_band": "6-12",
  "setting": "classroom"
}

Additional Instructions: Populate every required field accurately based on the context and parameters.

Context:
"""

"""

Query:
How do visual timers help?

Structured JSON Answer:
```

---

## 8. Integration Examples

### LangChain / LangGraph Interoperability

```python
lc_system = prompt_config.get_system_prompt("rag_system").to_langchain()
lc_user = prompt_config.get_user_prompt("rag_answer").to_langchain()

print(lc_system.format())
print("---")
print(
    lc_user.format(
        context="Scaffolding adjusts support as independence grows (Vygotsky).",
        question="What is scaffolding?",
    )
)
```

**Sample Output:**

```text
You are an expert assistant specializing in neurodivergent education and developmental neuroscience.
Respond in a supportive, evidence-based, and neurodiversity-affirming tone.
Ground every claim in verified retrieved evidence, clearly distinguish educational or pedagogical strategies from medical diagnosis or treatment, and never fabricate citations, statistics, or clinical recommendations.
---
Target Audience: Caregiver or Educator
Additional Instructions: Cite source files or evidence sources where available.

Use ONLY the retrieved context below to answer the question. If the context does not contain enough information, state what is missing explicitly.

Retrieved Context:
"""
Scaffolding adjusts support as independence grows (Vygotsky).
"""

Question:
What is scaffolding?

Answer:
```

### Using with Retrieval Output (`build_augmented_llm_context`)

```python
from app.ingestion.processor import build_augmented_llm_context
from app.prompt_config import prompt_config

question = "How does open-ended process art support tactile modulation?"
retrieval = build_augmented_llm_context(query=question, top_k=5)

system_msg, user_msg = prompt_config.render_pair(
    "rag_system",
    "rag_answer",
    user_variables={
        "question": question,
        "context": retrieval["llm_context_string"],
        "audience": "Caregiver",
    },
)
print("SYSTEM:\n", system_msg, sep="")
print("\nUSER:\n", user_msg, sep="")
```

**Sample Output** *(illustrative `llm_context_string` returned by a live vector + MySQL lookup)*:

```text
SYSTEM:
You are an expert assistant specializing in neurodivergent education and developmental neuroscience.
Respond in a supportive, evidence-based, and neurodiversity-affirming tone.
Ground every claim in verified retrieved evidence, clearly distinguish educational or pedagogical strategies from medical diagnosis or treatment, and never fabricate citations, statistics, or clinical recommendations.

USER:
Target Audience: Caregiver
Additional Instructions: Cite source files or evidence sources where available.

Use ONLY the retrieved context below to answer the question. If the context does not contain enough information, state what is missing explicitly.

Retrieved Context:
"""
[Source: sensory_play_guide.md | Evidence: NAEYC]
Open-ended process art allows children to explore clay, brushes, and textured materials at their own pace, supporting gradual tactile desensitization without forced sensory contact.
"""

Question:
How does open-ended process art support tactile modulation?

Answer:
```
