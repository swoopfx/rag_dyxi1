# LiteLLM Gateway & Least-Busy Fallback Routing Guide

This guide documents the implementation and usage of `LiteLLMGateway` in [litellm.py](file:///c:/llm/RAG/app/services/gateway/litellm.py), its `.env`-backed configuration in [config.py](file:///c:/llm/RAG/app/config.py), its prompt resolution via [prompt_config.py](file:///c:/llm/RAG/app/prompt_config.py), and its orchestration integration inside [graph.py](file:///c:/llm/RAG/app/services/retreival/graph.py).

---

## 1. Architecture Overview

`LiteLLMGateway` wraps `litellm.Router` inside LangChain's `ChatLiteLLMRouter` (`langchain_litellm`) so the RAG pipeline can call multiple LLM providers through a single LangChain `BaseChatModel` interface with automatic failover and load-balanced fallback routing:

- **Primary model group (`"primary"`)**: `gemini/gemini-3.5-flash-lite` (via `GEMINI_API_KEY`)
- **Fallback model group (`"fallback"`)**: `gpt-6-luna` (via `OPENAI_API_KEY`) and `deepseek/deepseek-v4-flash` (via `DEEPSEEK_API_KEY`)
- **Fallback routing strategy**: `"least-busy"` — whenever the primary Gemini deployment fails, times out, or hits rate limits, LiteLLM Router routes to the `"fallback"` group and selects whichever fallback deployment (`gpt-6-luna` or `deepseek/deepseek-v4-flash`) currently has the fewest active in-flight requests. If that fallback also fails, cooldowns and retries fail over to the remaining healthy fallback deployment.
- **Centralized configuration**: All model names, routing parameters, and provider API keys live in `.env` and are read exclusively through `app.config.settings`.
- **Centralized prompts**: System and user prompts are resolved and rendered from `app.prompt_config.prompt_config`.

```mermaid
flowchart LR
    ENV[".env (Models + API Keys)"] --> CFG["app/config.py (settings)"]
    PC["app/prompt_config.py (System & User Prompts)"] --> GW["LiteLLMGateway (app/services/gateway/litellm.py)"]
    CFG --> GW
    GW --> LC["LangChain ChatLiteLLMRouter"]
    LC --> ROUTER["litellm.Router (routing_strategy='least-busy')"]
    ROUTER --> PRIMARY["Primary Group: gemini/gemini-3.5-flash-lite"]
    PRIMARY -- "On failure / 429 / timeout" --> FB["Fallback Group (least-busy)"]
    FB --> GPT["gpt-6-luna (OpenAI)"]
    FB --> DS["deepseek/deepseek-v4-flash (DeepSeek)"]
    GRAPH["app/services/retreival/graph.py (generate_response node)"] --> GW
```

---

## 2. Environment & `config.py` Setup

### `.env` Variables

Model names, routing controls, and API keys are declared in `.env`:

```dotenv
# Section 1 — Provider API Keys
GEMINI_API_KEY=<your-gemini-api-key>
OPENAI_API_KEY=<your-openai-api-key>
DEEPSEEK_API_KEY=<your-deepseek-api-key>

# Section 11 — LiteLLM Gateway & Fallback Routing Configuration
LITELLM_PRIMARY_MODEL=gemini/gemini-3.5-flash-lite
LITELLM_FALLBACK_MODEL_1=gpt-6-luna
LITELLM_FALLBACK_MODEL_2=deepseek/deepseek-v4-flash
LITELLM_ROUTING_STRATEGY=least-busy
LITELLM_TIMEOUT_SECONDS=30.0
LITELLM_NUM_RETRIES=2
LITELLM_ALLOWED_FAILS=1
LITELLM_COOLDOWN_TIME=60.0
LITELLM_TEMPERATURE=0.2
# Optional: override fallback list with comma-separated models
# LITELLM_FALLBACK_MODELS=gpt-6-luna,deepseek/deepseek-v4-flash
# Optional: cap output tokens
# LITELLM_MAX_TOKENS=1024
```

### `app/config.py` Settings & Helper Methods

`app.config.settings` loads `.env` via `python-dotenv` and exposes both raw attributes and helper methods used by `LiteLLMGateway`:

| Setting / Helper | Env Variable | Default | Purpose |
|---|---|---|---|
| `settings.GEMINI_API_KEY` | `GEMINI_API_KEY` | `None` | API key for `gemini/*` models |
| `settings.OPENAI_API_KEY` | `OPENAI_API_KEY` | `None` | API key for `gpt-*` / `openai/*` models |
| `settings.DEEPSEEK_API_KEY` | `DEEPSEEK_API_KEY` | `None` | API key for `deepseek/*` models |
| `settings.LITELLM_PRIMARY_MODEL` | `LITELLM_PRIMARY_MODEL` | `gemini/gemini-3.5-flash-lite` | Primary model in `"primary"` group |
| `settings.LITELLM_FALLBACK_MODEL_1` | `LITELLM_FALLBACK_MODEL_1` | `gpt-6-luna` | First fallback model in `"fallback"` group |
| `settings.LITELLM_FALLBACK_MODEL_2` | `LITELLM_FALLBACK_MODEL_2` | `deepseek/deepseek-v4-flash` | Second fallback model in `"fallback"` group |
| `settings.LITELLM_FALLBACK_MODELS` | `LITELLM_FALLBACK_MODELS` | `[MODEL_1, MODEL_2]` | Optional comma-separated override list |
| `settings.LITELLM_ROUTING_STRATEGY` | `LITELLM_ROUTING_STRATEGY` | `least-busy` | LiteLLM Router load-balancing strategy |
| `settings.LITELLM_TIMEOUT_SECONDS` | `LITELLM_TIMEOUT_SECONDS` | `30.0` | Per-request timeout in seconds |
| `settings.LITELLM_NUM_RETRIES` | `LITELLM_NUM_RETRIES` | `2` | Retries per deployment group before fallback |
| `settings.LITELLM_ALLOWED_FAILS` | `LITELLM_ALLOWED_FAILS` | `1` | Failures allowed before deployment cooldown |
| `settings.LITELLM_COOLDOWN_TIME` | `LITELLM_COOLDOWN_TIME` | `60.0` | Cooldown window (seconds) after failure |
| `settings.LITELLM_TEMPERATURE` | `LITELLM_TEMPERATURE` | `0.2` | Default sampling temperature |
| `settings.LITELLM_MAX_TOKENS` | `LITELLM_MAX_TOKENS` | `None` | Optional max output token cap |
| `settings.get_litellm_primary_model()` | — | — | Returns trimmed primary model name |
| `settings.get_litellm_fallback_models()` | — | — | Returns ordered list of fallback models |
| `settings.get_litellm_api_key(model)` | — | — | Maps a model name to its `.env` provider key |

> [!NOTE]
> `normalize_litellm_model_name()` automatically adds missing provider prefixes for common shorthand names (e.g. `gemini-3.5-flash-lite` -> `gemini/gemini-3.5-flash-lite`, `deepseek-v4-flash` -> `deepseek/deepseek-v4-flash`, `openai/gpt-6-luna` -> `gpt-6-luna`).

---

## 3. How `LiteLLMGateway` Works

1. **Model & Credential Loading**: On initialization, `LiteLLMGateway` reads model names, routing settings, and provider keys from `self.app_settings` (defaulting to `app.config.settings`).
2. **Router Construction (`build_model_list` / `build_router`)**:
   - Registers `primary_model` under `model_name="primary"` with deployment ID `primary-gemini-gemini-3.5-flash-lite`.
   - Registers each fallback model (`gpt-6-luna`, `deepseek/deepseek-v4-flash`) under the shared `model_name="fallback"` group with deployment IDs `fallback-gpt-6-luna` and `fallback-deepseek-deepseek-v4-flash`.
   - Configures `litellm.Router` with `routing_strategy="least-busy"` and `fallbacks=[{"primary": ["fallback"]}]`.
3. **LangChain Integration (`chat_model` / `build_chat_prompt_template` / `as_chain` / `with_structured_output`)**:
   - Lazily constructs `ChatLiteLLMRouter(router=self.router, model="primary", temperature=...)`.
   - Resolves system and user `PromptTemplate` instances from [prompt_config.py](file:///c:/llm/RAG/app/prompt_config.py) (accepting either registered prompt names or `PromptTemplate` objects directly).
   - Converts `PromptTemplate` objects to LangChain via `PromptTemplate.to_langchain()` wrapped in `SystemMessagePromptTemplate` and `HumanMessagePromptTemplate` (plus optional `MessagesPlaceholder("conversation_history")`) inside `build_chat_prompt_template()`, preserving `defaults` and supporting per-role embedded variables (`system_variables`, `user_variables`, and shared `**kwargs`).
   - Supports strongly typed structured outputs via LangChain's `ChatLiteLLMRouter.with_structured_output()` (`invoke_structured`, `ainvoke_structured`, `as_structured_chain`) with `"json_schema"` (default), `"function_calling"`, or `"json_mode"`, paired with `prompt_config.py`'s `structured_answer_system` and `structured_answer` templates.

---

## 3b. Using `PromptTemplate` with Embedded System & User Prompt Variables

`LiteLLMGateway` integrates directly with `PromptTemplate` and `PromptConfig` from [prompt_config.py](file:///c:/llm/RAG/app/prompt_config.py) so **both** the system prompt and the user prompt can contain embedded `{variable}` placeholders with optional defaults:

| Mechanism | How It Works | When to Use |
|---|---|---|
| `system_variables={...}` | Substituted only into the system `PromptTemplate` (overrides shared kwargs & defaults) | System persona variables (`domain`, `tone`, `guardrail_level`, or overlapping names) |
| `user_variables={...}` | Substituted only into the user `PromptTemplate` (overrides shared kwargs & defaults) | User task variables (`context`, `question`, `audience`, `instructions`) |
| `**shared_variables` | Passed to both templates (each template formats the placeholders it declares) | Variables referenced in both system and user prompts (e.g. `age_band`, `neurotype`) |
| `system_prompt=PromptTemplate(...)` / `user_prompt=PromptTemplate(...)` | Passes `app.prompt_config.PromptTemplate` instances directly without requiring global registration | Ad-hoc, node-specific, or dynamically constructed templates |
| `build_chat_prompt_template()` | Calls `PromptTemplate.partial(...)` + `PromptTemplate.to_langchain()` -> `SystemMessagePromptTemplate` + `HumanMessagePromptTemplate` | LangChain LCEL chains (`as_chain`, `as_structured_chain`, or custom `ChatPromptTemplate` pipelines) |

### Variable Precedence

For each role (`system` and `user`), variables resolve in ascending priority:
1. `PromptTemplate.defaults` (lowest priority — used automatically if omitted)
2. `**shared_variables` passed to `invoke()` / `render_prompts()` / `build_messages()`
3. Role-specific `system_variables` or `user_variables` (highest priority — prevents collisions when both templates share a placeholder name such as `{audience}` or `{focus}`)

### Example A: Embedding Variables into Built-In System & User Templates (`rag_system` + `rag_answer`)

Both built-in templates in [prompt_config.py](file:///c:/llm/RAG/app/prompt_config.py) declare embedded variables:
- **`rag_system`** (system): `{domain}`, `{tone}`
- **`rag_answer`** (user): `{audience}`, `{instructions}`, `{context}`, `{question}`

```python
from app.services.gateway.litellm import LiteLLMGateway

gateway = LiteLLMGateway()

# Inspect the rendered (system, user) pair before or during invocation:
pair = gateway.render_prompts(
    system_prompt_name="rag_system",
    user_prompt_name="rag_answer",
    system_variables={
        "domain": "early-childhood ADHD and sensory-friendly pedagogy",
        "tone": "warm, structured, and neurodiversity-affirming",
    },
    user_variables={
        "audience": "Kindergarten Educator",
        "instructions": "Provide 3 numbered classroom steps and cite every source.",
        "context": "NAEYC recommends First-Then visual cards and 2-minute visual timers.",
        "question": "How can I ease transitions between circle time and independent work?",
    },
)
print("SYSTEM PROMPT:\n", pair.system)
print("\nUSER PROMPT:\n", pair.user)

# Invoke directly with the exact same embedded variables:
reply = gateway.invoke(
    system_prompt_name="rag_system",
    user_prompt_name="rag_answer",
    system_variables={
        "domain": "early-childhood ADHD and sensory-friendly pedagogy",
        "tone": "warm, structured, and neurodiversity-affirming",
    },
    user_variables={
        "audience": "Kindergarten Educator",
        "instructions": "Provide 3 numbered classroom steps and cite every source.",
        "context": "NAEYC recommends First-Then visual cards and 2-minute visual timers.",
        "question": "How can I ease transitions between circle time and independent work?",
    },
)
print("\nANSWER:\n", gateway.extract_text(reply))
```

### Example B: Custom `PromptTemplate` Objects with Embedded Variables in Both System & User Prompts

You can define custom `PromptTemplate` objects from `app.prompt_config` with embedded placeholders in **both** prompts—and either pass them directly to `LiteLLMGateway` or register them in `prompt_config`:

```python
from app.prompt_config import PromptTemplate, prompt_config
from app.services.gateway.litellm import LiteLLMGateway

# 1. Define system and user PromptTemplates with embedded variables and defaults:
curriculum_system_tpl = PromptTemplate(
    name="curriculum_coach_system",
    role="system",
    description="System persona tailored by neurotype, age band, and tone.",
    defaults={"tone": "encouraging and evidence-based"},
    template=(
        "You are a developmental learning coach supporting {neurotype} learners "
        "in the {age_band} age band.\n"
        "Adopt a {tone} tone and ground all advice in the provided evidence."
    ),
)

curriculum_user_tpl = PromptTemplate(
    name="curriculum_coach_user",
    role="user",
    description="User task embedding learner profile, setting, context, and question.",
    defaults={"setting": "classroom"},
    template=(
        "Learner Profile: {learner_name} (Age Band: {age_band}, Setting: {setting})\n"
        "Active Evaluations: {evaluations}\n\n"
        "Retrieved Evidence:\n{context}\n\n"
        "Question: {question}"
    ),
)

# Option 1 — Pass PromptTemplate instances directly to LiteLLMGateway (no global registration needed):
gateway = LiteLLMGateway(
    system_prompt=curriculum_system_tpl,
    user_prompt=curriculum_user_tpl,
)

# `age_band` is a shared variable embedded in BOTH system and user prompts!
reply = gateway.invoke(
    age_band="4-8",
    system_variables={
        "neurotype": "ADHD",
        "tone": "practical and neurodiversity-affirming",
    },
    user_variables={
        "learner_name": "Maya",
        "setting": "preschool classroom",
        "evaluations": "Visual schedule baseline Q1",
        "context": "First-Then boards and visual timers improve transition predictability (NAEYC).",
        "question": "Which transition routine should we introduce first?",
    },
)
print(gateway.extract_text(reply))

# Option 2 — Or register them once in `prompt_config` and reference by name anywhere:
prompt_config.register_system_prompt("curriculum_coach_system", curriculum_system_tpl)
prompt_config.register_user_prompt("curriculum_coach_user", curriculum_user_tpl)
```

### Example C: LangChain `ChatPromptTemplate` & LCEL Chain Built via `PromptTemplate.to_langchain()`

`build_chat_prompt_template()` converts both `PromptTemplate` instances via `.to_langchain()` into `SystemMessagePromptTemplate` and `HumanMessagePromptTemplate` (and optionally a `MessagesPlaceholder` for conversation history). Both `as_chain()` and `as_structured_chain()` use this under the hood:

```python
from langchain_core.messages import HumanMessage
from app.services.gateway.litellm import LiteLLMGateway, RAGStructuredResponse

gateway = LiteLLMGateway()

# 1. Inspect or reuse the LangChain ChatPromptTemplate built from PromptTemplate.to_langchain():
chat_prompt = gateway.build_chat_prompt_template(
    system_prompt_name="rag_system",
    user_prompt_name="rag_answer",
    system_variables={"domain": "developmental neuroscience"},
    user_variables={"audience": "Educator"},
    include_history=True,
)
# Only unbound required variables remain as required LangChain inputs:
print("Required LCEL inputs:", chat_prompt.input_variables)  # ['context', 'question']

# 2. Compose and invoke an LCEL chain, overriding system `tone` and user variables at call time:
chain = gateway.as_chain(
    system_prompt_name="rag_system",
    user_prompt_name="rag_answer",
    system_variables={"domain": "developmental neuroscience"},
    user_variables={"audience": "Educator"},
    include_history=True,
)
ai_msg = chain.invoke(
    {
        "tone": "concise and evidence-based",  # overrides default in system PromptTemplate
        "conversation_history": [HumanMessage(content="We are designing a morning transition routine.")],
        "context": "Visual countdown timers reduce transition resistance (NAEYC).",
        "question": "How long before a transition should the visual timer start?",
    }
)
print(gateway.extract_text(ai_msg))

# 3. Same pattern with Structured Output (returning a validated Pydantic class):
structured_chain = gateway.as_structured_chain(
    RAGStructuredResponse,
    system_prompt_name="structured_answer_system",
    user_prompt_name="structured_answer",
    system_variables={"domain": "neurodivergent classroom support"},
    user_variables={"instructions": "Include at least two concrete strategies."},
)
structured_result: RAGStructuredResponse = structured_chain.invoke(
    {
        "query": "How do visual schedules support executive function?",
        "context": "Visual schedules externalize working memory demands during multi-step tasks.",
    }
)
print(structured_result.model_dump())
```
4. **Metadata Extraction (`extract_response_metadata`)**:
   - Returns a normalized dictionary containing `model_name`, `model_id`, `model_provider`, `primary_model`, `fallback_models`, `routing_strategy`, `used_fallback`, `finish_reason`, `response_cost`, and `usage`.

---

## 4. Usage Examples

### Example 1: Direct Synchronous Call (Using `.env`, `config.py`, and `prompt_config.py`)

```python
from app.services.gateway.litellm import LiteLLMGateway

# Reads LITELLM_PRIMARY_MODEL, LITELLM_FALLBACK_MODEL_1/2, routing settings,
# and GEMINI_API_KEY / OPENAI_API_KEY / DEEPSEEK_API_KEY from `.env` via `app.config.settings`.
gateway = LiteLLMGateway()

response = gateway.invoke(
    # Defaults to system_prompt_name="rag_system" and user_prompt_name="rag_answer"
    context=(
        "NAEYC guidance notes that First-Then visual boards and predictable "
        "countdown timers reduce transition anxiety for 5-year-olds with ADHD."
    ),
    question="What visual supports help a 5-year-old with ADHD during classroom transitions?",
    audience="Educator",
)

print("Answer:\n", gateway.extract_text(response))
print("Metadata:", gateway.extract_response_metadata(response))
```

### Example 2: Asynchronous Call with Custom Prompt Templates & Conversation History

```python
import asyncio
from app.services.gateway.litellm import get_litellm_gateway


async def summarize_evidence() -> None:
    gateway = get_litellm_gateway()

    reply = await gateway.ainvoke(
        system_prompt_name="summarization_system",
        user_prompt_name="summarization",
        system_variables={"audience": "Pediatric Occupational Therapists"},
        user_variables={
            "content": (
                "Graded tactile exploration with open-ended clay trays improved "
                "self-regulation duration by 35% in preschool classrooms."
            ),
            "focus": "practical sensory strategies and measured outcomes",
        },
        conversation_history=["We are preparing a classroom sensory regulation plan."],
    )

    meta = gateway.extract_response_metadata(reply)
    print("Model used:", meta["model_name"], "| Fallback?", meta["used_fallback"])
    print(gateway.extract_text(reply))


asyncio.run(summarize_evidence())
```

### Example 3: LangChain LCEL Chain (`ChatPromptTemplate | ChatLiteLLMRouter`)

```python
from app.services.gateway.litellm import LiteLLMGateway

gateway = LiteLLMGateway()

# Builds a LangChain Runnable combining `prompt_config` templates with `ChatLiteLLMRouter`.
chain = gateway.as_chain(
    system_prompt_name="rag_system",
    user_prompt_name="rag_answer",
)

ai_message = chain.invoke(
    {
        "context": "Visual schedules break multi-step routines into predictable icons.",
        "question": "How do visual schedules support executive function?",
    }
)
print(gateway.extract_text(ai_message))
```

### Example 4: Implementation Inside `app/services/retreival/graph.py`

In [graph.py](file:///c:/llm/RAG/app/services/retreival/graph.py), `build_orchestration_graph()` instantiates `LiteLLMGateway` and wires it into the `generate_response` (`NODE_GENERATE_RESPONSE`) node right after `aggregate_user_context`:

```text
START
  -> validate_config -> check_intent -> check_jailbreak -> check_off_topic
  -> process_entry_point
     |-- (parallel) -> retrieve_user_profile --┐
     `-- (parallel) -> retrieve_evaluation   --┼-> verify_retrievals
                                                      -> aggregate_user_context
                                                      -> generate_response (LiteLLMGateway)
                                                           |-- fail -> log_workflow_error -> END
                                                           `-- pass -> END
```

#### Running the Orchestration Graph (Sync & Async)

```python
import asyncio
from app.agents.states import OrchestrationState
from app.services.retreival.graph import arun_orchestration, run_orchestration

state = OrchestrationState(
    user_id="user-42",
    raw_query="What visual supports help a 5-year-old with ADHD in the classroom?",
    retrieved_context=(
        "Evidence: First-Then boards and visual countdown timers reduce transition "
        "friction in early-childhood classrooms (NAEYC)."
    ),
    system_prompt_name="rag_system",
    user_prompt_name="rag_answer",
    prompt_variables={"audience": "Educator"},
)

config = {
    "configurable": {
        "thread_id": "session-101",
        "jwt_token": "<caller-jwt-token>",
    }
}

# Synchronous execution — automatically uses LiteLLMGateway with `.env` settings.
result = run_orchestration(state, config=config)
print("Status:", result.orchestration_status)
print("Final Response:", result.final_response)
print("LLM Metadata:", result.llm_metadata)


# Asynchronous execution — concurrent fallback calls load-balance via `least-busy`.
async def run_async() -> None:
    async_result = await arun_orchestration(state, config=config)
    print("Async Model:", async_result.llm_metadata.get("model_name"))
    print("Used Fallback:", async_result.llm_metadata.get("used_fallback"))


asyncio.run(run_async())
```

### Example 5: Structured Output Returning a Pydantic Class (`invoke_structured` / `ainvoke_structured`)

Use `invoke_structured()` or `ainvoke_structured()` with either the built-in `RAGStructuredResponse` class or **any custom Pydantic `BaseModel` class** (or `TypedDict` / JSON schema `dict`). The gateway automatically serializes the target class schema into `prompt_config.py`'s `structured_answer_system` and `structured_answer` templates and enforces structured parsing via LangChain's `ChatLiteLLMRouter.with_structured_output()`.

#### 5a. Custom Pydantic Class (Direct Instance Return)

```python
from pydantic import BaseModel, Field
from app.services.gateway.litellm import LiteLLMGateway


class SupportPlan(BaseModel):
    summary: str = Field(..., description="One-paragraph overview of the support plan.")
    strategies: list[str] = Field(..., description="Concrete classroom strategies.")
    evidence_sources: list[str] = Field(default_factory=list, description="Cited guidelines.")
    confidence: float = Field(..., ge=0.0, le=1.0)


gateway = LiteLLMGateway()

plan: SupportPlan = gateway.invoke_structured(
    SupportPlan,
    query="What visual supports help a 5-year-old with ADHD during transitions?",
    context=(
        "NAEYC early-childhood guidance recommends laminated First-Then boards "
        "and 2-minute visual countdown timers before activity changes."
    ),
    query_params={"age_band": "4-8", "neurotypes": ["ADHD"], "setting": "classroom"},
)

print(type(plan))          # <class 'SupportPlan'>
print(plan.summary)
print(plan.strategies)
print(plan.confidence)
```

#### 5b. Built-In `RAGStructuredResponse` with Raw Message & Fallback Metadata (`include_raw=True`)

```python
import asyncio
from app.services.gateway.litellm import LiteLLMGateway, RAGStructuredResponse


async def run_structured_with_metadata() -> None:
    gateway = LiteLLMGateway()

    result = await gateway.ainvoke_structured(
        RAGStructuredResponse,
        query="How do sensory breaks support self-regulation?",
        context="Scheduled movement breaks reduce sensory overload in primary classrooms (CDC).",
        include_raw=True,       # returns {"parsed", "raw", "parsing_error", "metadata"}
        method="json_schema",   # also supports "function_calling" or "json_mode"
    )

    parsed: RAGStructuredResponse = result["parsed"]
    meta = result["metadata"]

    print("Answer:", parsed.answer)
    print("Strategies:", parsed.key_strategies)
    print("Citations:", parsed.citations)
    print("Served by:", meta["model_name"], "| Fallback?", meta["used_fallback"])


asyncio.run(run_structured_with_metadata())
```

#### 5c. LangChain LCEL Structured Chain (`as_structured_chain`)

```python
from app.services.gateway.litellm import LiteLLMGateway, RAGStructuredResponse

gateway = LiteLLMGateway()

# Composes: ChatPromptTemplate (from prompt_config) | ChatLiteLLMRouter.with_structured_output(...)
structured_chain = gateway.as_structured_chain(
    RAGStructuredResponse,
    method="json_schema",
)

structured_reply: RAGStructuredResponse = structured_chain.invoke(
    {
        "query": "How do visual schedules reduce transition anxiety?",
        "context": "Predictable visual schedules lower cognitive load during routine shifts.",
    }
)
print(structured_reply.model_dump())
```

#### 5d. Structured Output Inside `app/services/retreival/graph.py`

Pass `response_schema=<PydanticClass>` to `run_orchestration`, `arun_orchestration`, or `compile_orchestration_graph`. The `generate_response` node validates the response against your class, stores the serialized dict in `state.structured_response`, sets `state.final_response`, and records LiteLLM routing/fallback telemetry in `state.llm_metadata`:

```python
from app.agents.states import OrchestrationState
from app.services.gateway.litellm import RAGStructuredResponse
from app.services.retreival.graph import run_orchestration

state = OrchestrationState(
    user_id="user-42",
    raw_query="What visual supports help a 5-year-old with ADHD in the classroom?",
    retrieved_context="NAEYC guidance: use First-Then boards and visual countdown timers.",
)

result = run_orchestration(
    state,
    config={"configurable": {"thread_id": "session-202", "jwt_token": "<caller-jwt-token>"}},
    response_schema=RAGStructuredResponse,
    structured_output_method="json_schema",
)

# Re-hydrate into the Pydantic class or use the serialized dict directly:
structured = RAGStructuredResponse.model_validate(result.structured_response)
print("Answer:", structured.answer)
print("Strategies:", structured.key_strategies)
print("Metadata:", result.llm_metadata)
```

### Example 6: Injecting a Custom `LiteLLMGateway` or Custom `Settings`

```python
from app.config import Settings
from app.services.gateway.litellm import LiteLLMGateway
from app.services.retreival.graph import compile_orchestration_graph

custom_gateway = LiteLLMGateway(
    app_settings=Settings(),
    temperature=0.1,
    max_tokens=512,
    system_prompt_name="rag_system",
    user_prompt_name="rag_answer",
)

# Inject the gateway directly into the LangGraph orchestration workflow.
graph = compile_orchestration_graph(
    llm_gateway=custom_gateway,
    run_llm_generation=True,
)
```

---

## 5. Error Handling & Observability

- **Uniform Workflow Errors**: If the primary model and every fallback deployment in `LiteLLMGateway` fail during `generate_response`, [graph.py](file:///c:/llm/RAG/app/services/retreival/graph.py) records a normalized `WorkflowError` (`stage="generation"`, `source="generate_response"`, `code="llm_generation_failed"`, `orchestration_status="generation_failed"`), routes to `log_workflow_error`, and appends a sanitized JSON record (never logging raw API keys or JWTs) to `error.log`.
- **Logfire Spans**: Both `invoke()` and `ainvoke()` wrap calls inside `app.observe_block("litellm_gateway.invoke" | "litellm_gateway.ainvoke")` with `primary_model`, `routing_strategy`, `system_prompt`, and `user_prompt` attributes.

---

## 6. Running the Test Suite

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
.\.venv\Scripts\python.exe -m pytest tests/test_litellm_gateway.py tests/test_orchestration_graph.py -k "not png" -v
```

The test suite in [test_litellm_gateway.py](file:///c:/llm/RAG/tests/test_litellm_gateway.py) verifies:
- `.env` -> `app.config.settings` model name and API key resolution
- `litellm.Router` `"least-busy"` fallback configuration and `ChatLiteLLMRouter` binding
- System & user prompt rendering via `app.prompt_config` and LCEL `as_chain()`
- LangChain structured output (`invoke_structured`, `ainvoke_structured`, `as_structured_chain`, `include_raw=True`, and `RAGStructuredResponse` / custom Pydantic models) across both primary and fallback models
- Primary-to-fallback failover and cross-fallback failover across `gpt-6-luna` and `deepseek/deepseek-v4-flash`
- Concurrent async `"least-busy"` load distribution across both fallback models
- End-to-end sync/async integration (free-text and structured output) and uniform error logging inside `graph.py`
