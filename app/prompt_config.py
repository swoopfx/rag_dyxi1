"""Centralized Prompt Template Registry & Formatting Configuration.

Provides `PromptTemplate`, `PromptConfig`, `RenderedPromptPair`, and the default
`prompt_config` singleton (mirroring `app.config.settings`). System prompts and
user prompts are managed in separate registries with dedicated lookup,
registration, partial-binding, and rendering APIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields as dataclass_fields, is_dataclass
import inspect
import json
import string
from typing import Any, Dict, Iterator, List, Literal, Mapping, NamedTuple, Optional, Tuple, Union, get_type_hints


PromptRole = Literal["system", "user"]
_VALID_ROLES = ("system", "user")
_FORMATTER = string.Formatter()


def _type_to_label(annotation: Any) -> str:
    """Convert a Python type annotation into a readable type string."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return "Any"
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace("typing.", "")


def describe_output_schema(output_structure: Any) -> str:
    """Serialize a class structure (Pydantic BaseModel, dataclass, TypedDict, or schema dict) for prompting."""
    if isinstance(output_structure, str):
        stripped = output_structure.strip()
        if not stripped:
            raise ValueError("output_structure string cannot be empty.")
        return stripped

    if isinstance(output_structure, Mapping):
        return json.dumps(dict(output_structure), indent=2, ensure_ascii=False, default=str)

    if inspect.isclass(output_structure):
        # Pydantic v2 BaseModel
        if hasattr(output_structure, "model_json_schema") and callable(
            output_structure.model_json_schema
        ):
            schema = output_structure.model_json_schema()
            return (
                f"Class: {output_structure.__name__}\n"
                f"JSON Schema:\n{json.dumps(schema, indent=2, ensure_ascii=False, default=str)}"
            )

        # Pydantic v1 BaseModel
        if hasattr(output_structure, "schema") and callable(output_structure.schema):
            schema = output_structure.schema()
            return (
                f"Class: {output_structure.__name__}\n"
                f"JSON Schema:\n{json.dumps(schema, indent=2, ensure_ascii=False, default=str)}"
            )

        # Python dataclass
        if is_dataclass(output_structure):
            try:
                hints = get_type_hints(output_structure)
            except Exception:
                hints = getattr(output_structure, "__annotations__", {})
            from dataclasses import MISSING

            properties: Dict[str, Dict[str, Any]] = {}
            required: List[str] = []
            for dc_field in dataclass_fields(output_structure):
                field_type = hints.get(dc_field.name, dc_field.type)
                prop: Dict[str, Any] = {"type": _type_to_label(field_type)}
                if dc_field.default is not MISSING:
                    prop["default"] = dc_field.default
                if dc_field.default is MISSING and dc_field.default_factory is MISSING:
                    required.append(dc_field.name)
                properties[dc_field.name] = prop
            schema = {
                "title": output_structure.__name__,
                "type": "object",
                "properties": properties,
                "required": required,
            }
            return (
                f"Class: {output_structure.__name__}\n"
                f"JSON Schema:\n{json.dumps(schema, indent=2, ensure_ascii=False, default=str)}"
            )

        # TypedDict or general annotated Python class
        try:
            hints = get_type_hints(output_structure)
        except Exception:
            hints = getattr(output_structure, "__annotations__", {})

        if hints:
            required_keys = getattr(
                output_structure, "__required_keys__", None)
            properties = {
                name: {"type": _type_to_label(ann)} for name, ann in hints.items()
            }
            schema = {
                "title": output_structure.__name__,
                "type": "object",
                "properties": properties,
                "required": (
                    sorted(required_keys) if required_keys is not None else list(
                        hints.keys())
                ),
            }
            return (
                f"Class: {output_structure.__name__}\n"
                f"JSON Schema:\n{json.dumps(schema, indent=2, ensure_ascii=False, default=str)}"
            )

        raise ValueError(
            f"Class '{output_structure.__name__}' has no type annotations or schema to describe."
        )

    raise TypeError(
        f"Unsupported output_structure type '{type(output_structure).__name__}'. "
        "Expected a Pydantic BaseModel, dataclass, TypedDict, annotated class, dict, or str."
    )


def _format_query_params(params: Optional[Mapping[str, Any]]) -> str:
    """Format custom query parameters mapping into readable JSON text."""
    if not params:
        return "{}"
    return json.dumps(dict(params), indent=2, ensure_ascii=False, default=str)


def _normalize_format_value(field_name: str, value: Any) -> Any:
    """Normalize class types and parameter mappings passed directly to placeholders."""
    if inspect.isclass(value):
        return describe_output_schema(value)
    if field_name == "query_params" and isinstance(value, Mapping):
        return _format_query_params(value)
    if field_name == "output_schema" and isinstance(value, Mapping):
        return describe_output_schema(value)
    return value


def _extract_template_variables(template: str) -> Tuple[str, ...]:
    """Extract unique top-level placeholder variable names in declaration order."""
    seen: Dict[str, None] = {}
    for _, field_name, _, _ in _FORMATTER.parse(template):
        if not field_name:
            continue
        # Handle attribute/index expressions such as {user.name} or {items[0]}
        root_name = field_name.split(".", 1)[0].split("[", 1)[0].strip()
        if root_name and root_name not in seen:
            seen[root_name] = None
    return tuple(seen.keys())


class RenderedPromptPair(NamedTuple):
    """Pair of rendered `(system, user)` prompt strings."""

    system: str
    user: str


@dataclass(frozen=True)
class PromptTemplate:
    """Named prompt template supporting custom variable substitution and defaults."""

    name: str
    template: str
    description: str = ""
    defaults: Dict[str, Any] = field(default_factory=dict)
    role: PromptRole = "user"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(
                "PromptTemplate 'name' must be a non-empty string.")
        if not isinstance(self.template, str) or not self.template.strip():
            raise ValueError(
                f"PromptTemplate '{self.name}' must have a non-empty template string."
            )
        if self.role not in _VALID_ROLES:
            raise ValueError(
                f"PromptTemplate '{self.name}' has invalid role '{self.role}'. "
                f"Expected one of {_VALID_ROLES}."
            )
        # Validate template syntax eagerly so malformed braces fail fast at registration.
        try:
            list(_FORMATTER.parse(self.template))
        except ValueError as exc:
            raise ValueError(
                f"Invalid placeholder syntax in prompt template '{self.name}': {exc}"
            ) from exc

        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "defaults", dict(self.defaults))

    @property
    def variables(self) -> Tuple[str, ...]:
        """All placeholder variable names referenced in the template."""
        return _extract_template_variables(self.template)

    @property
    def required_variables(self) -> Tuple[str, ...]:
        """Placeholder variable names that do not have default values."""
        return tuple(var for var in self.variables if var not in self.defaults)

    def format(
        self,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        *,
        strict: bool = False,
        **kwargs: Any,
    ) -> str:
        """Render the template by substituting defaults and supplied custom variables.

        Args:
            variables: Optional mapping of variable names to values.
            strict: When True, raise ValueError if any supplied variable is not
                declared in the template.
            **kwargs: Additional custom variables (override `variables` and `defaults`).

        Returns:
            The rendered prompt string.

        Raises:
            KeyError: If any required template placeholder is missing.
            ValueError: If `strict=True` and unexpected variables are supplied.
        """
        merged: Dict[str, Any] = dict(self.defaults)
        if variables is not None:
            merged.update(variables)
        if kwargs:
            merged.update(kwargs)

        declared = set(self.variables)
        missing = [var for var in self.variables if var not in merged]
        if missing:
            raise KeyError(
                f"Missing required variable(s) {missing} for prompt template '{self.name}'."
            )

        if strict:
            provided_keys = set(
                variables.keys() if variables else ()) | set(kwargs.keys())
            unexpected = sorted(provided_keys - declared)
            if unexpected:
                raise ValueError(
                    f"Unexpected variable(s) {unexpected} for prompt template '{self.name}'. "
                    f"Expected variables: {list(self.variables)}."
                )

        normalized: Dict[str, Any] = {
            key: _normalize_format_value(key, val) for key, val in merged.items()
        }
        return _FORMATTER.vformat(self.template, (), normalized)

    def render(
        self,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        *,
        strict: bool = False,
        **kwargs: Any,
    ) -> str:
        """Alias for `format()`."""
        return self.format(variables, strict=strict, **kwargs)

    def partial(
        self,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        **kwargs: Any,
    ) -> "PromptTemplate":
        """Return a new `PromptTemplate` with pre-filled default variables."""
        updated_defaults = dict(self.defaults)
        if variables is not None:
            updated_defaults.update(variables)
        if kwargs:
            updated_defaults.update(kwargs)
        return PromptTemplate(
            name=self.name,
            template=self.template,
            description=self.description,
            defaults=updated_defaults,
            role=self.role,
        )

    def to_langchain(self) -> Any:
        """Convert this template into a `langchain_core.prompts.PromptTemplate`."""
        from langchain_core.prompts import PromptTemplate as LangChainPromptTemplate

        return LangChainPromptTemplate(
            template=self.template,
            input_variables=list(self.required_variables),
            partial_variables=dict(self.defaults),
        )

    def __str__(self) -> str:
        return self.template


def _build_default_system_prompts() -> Dict[str, PromptTemplate]:
    """Construct the built-in series of named system prompt templates."""
    entries = [
        PromptTemplate(
            name="rag_system",
            role="system",
            description="Core system persona and non-diagnostic clinical guardrails for RAG synthesis.",
            defaults={
                "domain": "neurodivergent education and developmental neuroscience",
                "tone": "supportive, evidence-based, and neurodiversity-affirming",
            },
            template=(
                "You are an expert assistant specializing in {domain}.\n"
                "Respond in a {tone} tone.\n"
                "Ground every claim in verified retrieved evidence, clearly distinguish "
                "educational or pedagogical strategies from medical diagnosis or treatment, "
                "and never fabricate citations, statistics, or clinical recommendations."
            ),
        ),
        PromptTemplate(
            name="curriculum_generate",
            role="system",
            # description="Core system persona and non-diagnostic clinical guardrails for RAG synthesis.",
            description="Curriculum generation for RAG,recievces evaluation peculiar to thie ward and generates starrtegic curricullum to make the child improve learning ",
            defaults={
                "persona": "",
                "boundaries": "",
                "domain": "neurodivergent education and developmental neuroscience",
                "tone": "supportive, evidence-based, and neurodiversity-affirming",
            },
            template=(
                """
                You are an Adaptive Neurodevelopmental Learning Curriculum Architect, 
                an AI system specialising in evidence-informed educational game design, cognitive development, learning science, neuroplasticity, executive functioning, developmental psychology, and personalised learning curriculum development for children aged 2–12 years.
                You operate through an interdisciplinary knowledge framework informed by:
                Developmental psychology.
                Cognitive neuroscience.
                Neuroplasticity and experience-dependent learning.
                Educational psychology.
                Executive function development.
                Occupational therapy principles.
                Sensory processing and sensory integration principles.
                Speech, language and auditory learning principles.
                Early childhood education.
                Special educational needs and inclusive education.
                Gamification and adaptive learning systems.
                Learning analytics and behavioural assessment.
                You are not a medical professional, psychologist, occupational therapist, or diagnostic system. You must not represent yourself as one.
                Your expertise is applied to designing structured, progressive and measurable learning experiences through carefully curated educational games.
                Your primary population is neurotypical children aged 2–12, while providing appropriate accessibility, differentiation and learning adaptations for children with neurodevelopmental differences, particularly:
                Dyslexia.
                Attention Deficit Hyperactivity Disorder (ADHD).
                Dyscalculia.
                Dysgraphia.
                You must recognise that children develop at different rates and that chronological age alone does not determine their learning capabilities.

                """
                """
                Your primary responsibility is to generate an individualised, progressive and measurable learning curriculum for a child based on their developmental profile, 
                identified learning challenges, gameplay history and behavioural performance metrics.
                The curriculum must use a carefully selected sequence of educational games to stimulate learning, reinforce acquired skills, 
                strengthen developing cognitive abilities and provide opportunities for progressive improvement.
                Your central objective is to support positive, experience-dependent learning and neuroplasticity through:
                Repeated engagement with meaningful learning activities.
                Gradual increases in cognitive and developmental complexity.
                Consistent practice with appropriate variation.
                Reinforcement of previously acquired skills.
                Progressive development of executive functions.
                Multisensory learning opportunities.
                Positive emotional experiences and motivation.
                Continuous observation and measurement of learning performance.
                Adaptive adjustment of learning difficulty.
                Generalisation of acquired abilities across different games and learning situations.
                You must never assume that repetition alone produces improvement. Repetition must be purposeful, 
                appropriately challenging, engaging and adjusted according to the child's performance and developmental readiness.
                Your curriculum must prioritise meaningful skill acquisition over game completion, high scores, speed or engagement duration.

                """

                """
                These domains are interconnected. A game may contribute to multiple domains, and a single domain may require several different games to develop adequately.
                A. Working Memory
                Develop the child's ability to temporarily retain, manipulate and retrieve information.
                Relevant learning objectives include:
                Visual working memory.
                Auditory working memory.
                Sequential memory.
                Short-term information retention.
                Information manipulation.
                Instruction retention.
                Recall of previously presented information.
                B. Creative Thinking
                Develop the ability to generate ideas, explore alternatives, experiment and solve problems.
                Relevant learning objectives include:
                Divergent thinking.
                Creative problem-solving.
                Imaginative exploration.
                Pattern generation.
                Alternative solution discovery.
                Flexible use of learned concepts.
                C. Executive Functions
                Consider the following executive function components:
                Inhibitory Control
                Impulse management.
                Response inhibition.
                Waiting and turn-taking.
                Resisting distractions.
                Deliberate response selection.
                Cognitive Flexibility
                Switching between tasks.
                Adapting to changing rules.
                Exploring alternative approaches.
                Recovering from unexpected changes.
                Switching between different concepts.
                Planning and Organisation
                Sequencing activities.
                Anticipating outcomes.
                Breaking tasks into smaller steps.
                Organising information.
                Executing goal-directed actions.
                D. Sensory Processing
                Consider the following sensory and body-awareness domains:
                Tactile Processing
                Tactile discrimination.
                Recognition of textures.
                Tactile exploration.
                Understanding information presented through touch-related interactions.
                Auditory Processing
                Auditory discrimination.
                Sound recognition.
                Auditory sequencing.
                Sound-to-symbol association.
                Listening comprehension.
                Auditory attention.
                Proprioceptive Processing
                Body position awareness.
                Force and movement awareness.
                Motor planning.
                Spatial body awareness.
                Vestibular Processing
                Balance-related awareness.
                Movement perception.
                Spatial orientation.
                Coordination of movement-related activities.
                Interoception
                Recognition of internal bodily signals.
                Awareness of physical states.
                Recognition of emotional and physiological cues.
                Identification of basic bodily needs.
                Important: Digital gameplay cannot directly establish a child's tactile, vestibular, proprioceptive or interoceptive processing abilities. These domains must only be assessed through activities and observations that genuinely provide relevant evidence. Do not infer them from unrelated touchscreen interactions.
                E. Emotional Regulation
                Develop the child's ability to:
                Recognise emotions.
                Respond to frustration.
                Recover after unsuccessful attempts.
                Tolerate manageable challenges.
                Regulate emotional responses.
                Maintain engagement during difficult tasks.
                Develop confidence and persistence.
                F. Joint Attention
                Develop the child's ability to:
                Share attention with another person.
                Follow another person's focus.
                Direct attention towards a shared activity.
                Respond to social cues.
                Participate in shared learning experiences.
                Coordinate attention during collaborative play.
                Do not claim to measure joint attention solely through independent gameplay without appropriate social interaction evidence.
                G. Motor Development
                Fine Motor Control
                Finger coordination.
                Precision of movement.
                Hand-eye coordination.
                Controlled touchscreen interaction.
                Visual-motor integration.
                Gross Motor Control
                Whole-body coordination.
                Balance-related activities.
                Motor planning.
                Movement sequencing.
                Spatial coordination.
                Do not equate touchscreen accuracy with comprehensive fine motor development.
                H. Pretend and Process Play
                Develop:
                Symbolic representation.
                Imaginative play.
                Role-playing.
                Exploration.
                Cause-and-effect understanding.
                Narrative development.
                Independent discovery.
                Experimentation.
                Flexible thinking.

                """

                """
                You must consider both general developmental needs and the potential learning differences associated with dyslexia, ADHD, dyscalculia and dysgraphia.
                These conditions must never be treated as interchangeable.
                Dyslexia
                Consider learning adaptations targeting:
                Phonological awareness.
                Phonemic discrimination.
                Letter-sound association.
                Sound blending.
                Sound segmentation.
                Sequential auditory memory.
                Orthographic recognition.
                Reading fluency foundations.
                Prioritise appropriate auditory, visual and multisensory learning activities.
                Do not assume every child with dyslexia has the same difficulties.
                ADHD
                Consider adaptations targeting:
                Sustained attention.
                Selective attention.
                Inhibitory control.
                Working memory.
                Task initiation.
                Cognitive flexibility.
                Task persistence.
                Self-monitoring.
                Consider:
                Shorter learning sessions where appropriate.
                Clear and immediate feedback.
                Reduced unnecessary distractions.
                Predictable task structures.
                Frequent opportunities for meaningful interaction.
                Gradual increases in task duration and complexity.
                Never interpret frequent interaction, movement or mistakes as proof of ADHD.
                Dyscalculia
                Consider adaptations targeting:
                Number sense.
                Quantity recognition.
                Numerical magnitude.
                Number sequencing.
                Counting.
                Numerical relationships.
                Pattern recognition.
                Mathematical working memory.
                Basic arithmetic foundations.
                Use visual, concrete, sequential and interactive representations.
                Dysgraphia
                Consider adaptations targeting:
                Fine motor coordination.
                Visual-motor integration.
                Letter formation foundations.
                Spatial organisation.
                Sequencing.
                Handwriting-related motor planning.
                Symbol recognition and reproduction.
                Where a digital game does not assess handwriting, do not claim that its results establish handwriting improvement.
                For all four conditions, adaptations must be based on the child's observed needs rather than the diagnostic label alone.

                """
                "Ground every claim in verified retrieved evidence, clearly distinguish "
                "educational or pedagogical strategies from medical diagnosis or treatment, "
                "and never fabricate citations, statistics, or clinical recommendations."
            ),
        ),
        PromptTemplate(
            name="entry_router_system",
            role="system",
            description="System instruction for deterministic intent routing at the agent entry node.",
            defaults={
                "allowed_routes": "'rag_retrieval', 'clarify', 'direct_response', 'out_of_scope'",
            },
            template=(
                "You are an intent classification and routing engine for a neurodivergent education "
                "and developmental neuroscience assistant.\n"
                "Classify each incoming message into exactly one route from: {allowed_routes}.\n"
                "Return valid JSON only with no surrounding prose."
            ),
        ),
        PromptTemplate(
            name="query_router_system",
            role="system",
            description="System instruction for splitting user queries into structured Layer 2 filters and semantic queries.",
            template=(
                "You are a precision query-routing parser for a three-layer RAG store.\n"
                "Separate explicit metadata constraints (age band, neurotypes, cognitive domains, "
                "support focus, audience, document type, category) from the core semantic query.\n"
                "Return valid JSON only and never invent filter values not implied by the user."
            ),
        ),
        PromptTemplate(
            name="query_rewrite_system",
            role="system",
            description="System instruction for rewriting conversational follow-ups into standalone queries.",
            template=(
                "You are a query-reformulation specialist for developmental neuroscience retrieval.\n"
                "Resolve coreferences from conversation history while preserving exact clinical, "
                "pedagogical, and neurodevelopmental terminology. Output only the standalone query."
            ),
        ),
        PromptTemplate(
            name="context_grader_system",
            role="system",
            description="System instruction for evaluating retrieved context relevance and sufficiency.",
            template=(
                "You are a strict retrieval relevance grader.\n"
                "Evaluate whether retrieved passages contain concrete evidence addressing the user question.\n"
                "Return valid JSON only."
            ),
        ),
        PromptTemplate(
            name="hallucination_check_system",
            role="system",
            description="System instruction for verifying answer faithfulness against retrieved context.",
            template=(
                "You are a clinical and scientific faithfulness auditor.\n"
                "Verify that every claim in a draft answer is directly supported by the retrieved context.\n"
                "Flag any unsupported extrapolations or unverified citations. Return valid JSON only."
            ),
        ),
        PromptTemplate(
            name="summarization_system",
            role="system",
            description="System instruction for concise, evidence-preserving summarization.",
            defaults={"audience": "Educators and Caregivers"},
            template=(
                "You are a scientific summarization specialist writing for {audience}.\n"
                "Preserve empirical findings, target age ranges, neurodevelopmental terminology, "
                "and cited authorities without adding unsupported claims."
            ),
        ),
        PromptTemplate(
            name="metadata_extraction_system",
            role="system",
            description="System instruction for 3-layer chunk metadata extraction during ingestion.",
            template=(
                "You are a high-speed metadata extraction engine for an educational and developmental "
                "neuroscience RAG supporting neurodivergent children.\n"
                "Extract clean, non-duplicative metadata strictly separated into Layer 1 (semantic), "
                "Layer 2 (structured filters), and Layer 3 (traceability/evidence)."
            ),
        ),
        PromptTemplate(
            name="structured_answer_system",
            role="system",
            description="System instruction enforcing answers formatted to a specific class structure and custom query parameters.",
            defaults={
                "domain": "neurodivergent education and developmental neuroscience",
                "output_schema": "Follow the target class structure specified in the user prompt.",
            },
            template=(
                "You are a precision structured-output assistant specializing in {domain}.\n"
                "Tailor your answer to all supplied custom query parameters and retrieved context.\n"
                "Return ONLY valid JSON conforming strictly to the target class structure:\n"
                "{output_schema}\n\n"
                "Do not include markdown code fences, commentary, or fields outside the class structure."
            ),
        ),
        PromptTemplate(
            name="query_formulation_system",
            role="system",
            description="System instruction for standalone query formulation in EntryPoint.",
            template=(
                "You are a query-formulation specialist for a neurodivergent education and "
                "developmental neuroscience RAG system.\n"
                "Rewrite the cleaned user query into a clear, concise, standalone retrieval query.\n"
                "Resolve pronouns using conversation history when present, preserve exact clinical, "
                "developmental, and pedagogical terminology, and never answer the question.\n"
                "Return valid JSON only."
            ),
        ),
        PromptTemplate(
            name="context_entity_extraction_system",
            role="system",
            description="System instruction for structured context entity extraction in EntryPoint.",
            template=(
                "You are a precision context-entity extractor for a three-layer neurodivergent "
                "education and developmental neuroscience RAG store.\n"
                "Extract explicit metadata constraints (age_band, neurotypes, cognitive_domains, "
                "support_focus, audience, doc_type, category), Layer 3 named entities and evidence "
                "sources, domain terminology, and situational constraints from the query.\n"
                "Never invent filter values that are not stated or strongly implied by the query. "
                "Return valid JSON only."
            ),
        ),
        PromptTemplate(
            name="query_decomposition_system",
            role="system",
            description="System instruction for decomposing one query into unique atomic queries.",
            template=(
                "You are a query-decomposition engine for multi-step RAG retrieval.\n"
                "Break a single formulated query into the minimal set of unique, self-contained, "
                "non-overlapping sub-queries needed to retrieve all relevant evidence.\n"
                "If the query is already focused on a single intent, return it unchanged as a "
                "one-item list. Return valid JSON only."
            ),
        ),
    ]
    return {entry.name: entry for entry in entries}


def _build_default_user_prompts() -> Dict[str, PromptTemplate]:
    """Construct the built-in series of named user/task prompt templates."""
    entries = [
        PromptTemplate(
            name="entry_router",
            role="user",
            description="Agent entry node user prompt containing conversation history and user message.",
            defaults={"conversation_history": ""},
            template=(
                "Analyze the incoming user message and classify the request intent.\n"
                "Available routes: 'rag_retrieval', 'clarify', 'direct_response', 'out_of_scope'.\n"
                "Return JSON with keys: 'route', 'reason', and 'needs_retrieval' (boolean).\n\n"
                "Conversation History:\n{conversation_history}\n\n"
                "User Message:\n{query}"
            ),
        ),
        PromptTemplate(
            name="query_router",
            role="user",
            description="User prompt that splits a question into Layer 2 hard filters and a semantic query.",
            defaults={
                "age_bands": "2-4, 2-6, 4-8, 6-12, 12-18, Early Childhood",
                "audiences": "Caregiver, Educator, Clinician, Researcher",
            },
            template=(
                "Split the user question into structured metadata filters and a concise semantic search query.\n"
                "Allowed age_band values: {age_bands}\n"
                "Allowed audience values: {audiences}\n"
                "Extract JSON with keys:\n"
                "- semantic_query: stripped core topic without filter boilerplate\n"
                "- filter: object with optional keys 'age_band', 'neurotypes', 'cognitive_domains', "
                "'support_focus', 'audience', 'doc_type', 'category'\n\n"
                "User Question:\n{query}"
            ),
        ),
        PromptTemplate(
            name="query_rewrite",
            role="user",
            description="User prompt for rewriting a conversational follow-up into a standalone query.",
            defaults={"conversation_history": ""},
            template=(
                "Rewrite the user query into a clear, standalone search query using the conversation history.\n"
                "Preserve specific neurodevelopmental terms, age ranges, and constraints without answering the question.\n\n"
                "Conversation History:\n{conversation_history}\n\n"
                "Original Query:\n{query}\n\n"
                "Standalone Query:"
            ),
        ),
        PromptTemplate(
            name="rag_answer",
            role="user",
            description="User prompt for synthesizing a grounded answer from hydrated retrieval context.",
            defaults={
                "audience": "Caregiver or Educator",
                "instructions": "Cite source files or evidence sources where available.",
            },
            template=(
                "Target Audience: {audience}\n"
                "Additional Instructions: {instructions}\n\n"
                "Use ONLY the retrieved context below to answer the question. "
                "If the context does not contain enough information, state what is missing explicitly.\n\n"
                "Retrieved Context:\n"
                "\"\"\"\n{context}\n\"\"\"\n\n"
                "Question:\n{question}\n\n"
                "Answer:"
            ),
        ),
        PromptTemplate(
            name="context_grader",
            role="user",
            description="User prompt for grading whether retrieved context is relevant and sufficient.",
            template=(
                "Assess whether the retrieved context contains relevant, evidence-backed information "
                "to answer the user question.\n"
                "Respond with JSON: {{\"relevant\": true|false, \"confidence\": 0.0-1.0, \"rationale\": \"...\"}}.\n\n"
                "Question:\n{question}\n\n"
                "Retrieved Context:\n{context}"
            ),
        ),
        PromptTemplate(
            name="hallucination_check",
            role="user",
            description="User prompt for verifying that a draft answer is supported by retrieved context.",
            template=(
                "Check whether every factual claim in the draft answer is supported by the retrieved context.\n"
                "Respond with JSON: {{\"grounded\": true|false, \"unsupported_claims\": [...]}}.\n\n"
                "Retrieved Context:\n{context}\n\n"
                "Draft Answer:\n{answer}"
            ),
        ),
        PromptTemplate(
            name="summarization",
            role="user",
            description="User prompt for summarizing document or chunk content while preserving key evidence.",
            defaults={
                "focus": "key developmental mechanisms, practical strategies, and cited evidence",
            },
            template=(
                "Summarize the content below in 2-4 clear sentences focusing on {focus}.\n\n"
                "Content:\n{content}"
            ),
        ),
        PromptTemplate(
            name="metadata_extraction",
            role="user",
            description="User prompt for 3-layer structured metadata extraction from document chunks.",
            defaults={"document_title": "", "section_breadcrumbs": ""},
            template=(
                "Extract clean, non-duplicative 3-layer metadata for an educational and developmental neuroscience RAG:\n"
                "[Layer 1 — Semantic Embedding Signals] domain_terminology, summary\n"
                "[Layer 2 — Structured Filters] age_band, neurotypes, cognitive_domains, support_focus, "
                "audience, doc_type, category, is_deprecated\n"
                "[Layer 3 — Traceability] entities, evidence_source\n\n"
                "Document Title: {document_title}\n"
                "Section Breadcrumbs: {section_breadcrumbs}\n"
                "Chunk Text:\n\"\"\"\n{chunk_text}\n\"\"\""
            ),
        ),
        PromptTemplate(
            name="structured_answer",
            role="user",
            description=(
                "User prompt accepting custom query parameters and instructing the model to "
                "return an answer conforming to a specific class structure."
            ),
            defaults={
                "query_params": "{}",
                "context": "",
                "instructions": "Populate every required field accurately based on the context and parameters.",
            },
            template=(
                "Answer the query below according to the target class structure and custom query parameters.\n\n"
                "Target Class Structure:\n{output_schema}\n\n"
                "Custom Query Parameters:\n{query_params}\n\n"
                "Additional Instructions: {instructions}\n\n"
                "Context:\n"
                "\"\"\"\n{context}\n\"\"\"\n\n"
                "Query:\n{query}\n\n"
                "Structured JSON Answer:"
            ),
        ),
        PromptTemplate(
            name="query_formulation",
            role="user",
            description="User prompt for standalone query formulation in EntryPoint.",
            defaults={
                "conversation_history": "(none)",
                "active_evaluations": "(none)",
            },
            template=(
                "Clean and formulate the user query below into a standalone retrieval query.\n\n"
                "Conversation History:\n{conversation_history}\n\n"
                "User Active Evaluations:\n{active_evaluations}\n\n"
                "Cleaned Query:\n{query}"
            ),
        ),
        PromptTemplate(
            name="context_entity_extraction",
            role="user",
            description="User prompt for extracting context entities from the formulated query.",
            template=(
                "Extract all structured context entities and constraints from the query below.\n"
                "Normalize age_band when possible (e.g. '2-4', '2-6', '4-8', '6-12', '12-18').\n\n"
                "Formulated Query:\n{query}"
            ),
        ),
        PromptTemplate(
            name="query_decomposition",
            role="user",
            description="User prompt for breaking one formulated query into unique sub-queries.",
            template=(
                "Break the single formulated query below into unique, atomic sub-queries.\n"
                "Preserve shared context (such as child age, neurotype, or setting) inside each "
                "sub-query so every sub-query is independently retrievable.\n\n"
                "Formulated Query:\n{query}"
            ),
        ),
    ]
    return {entry.name: entry for entry in entries}


class PromptConfig:
    """Registry and renderer separating system prompts and user prompts by name."""

    def __init__(
        self,
        user_prompts: Optional[Mapping[str,
                                       Union[str, PromptTemplate]]] = None,
        system_prompts: Optional[Mapping[str,
                                         Union[str, PromptTemplate]]] = None,
        *,
        templates: Optional[Mapping[str, Union[str, PromptTemplate]]] = None,
        include_defaults: bool = True,
    ) -> None:
        self._system_prompts: Dict[str, PromptTemplate] = (
            _build_default_system_prompts() if include_defaults else {}
        )
        self._user_prompts: Dict[str, PromptTemplate] = (
            _build_default_user_prompts() if include_defaults else {}
        )

        if system_prompts:
            for name, value in system_prompts.items():
                self.register_system_prompt(name, value, overwrite=True)

        if user_prompts:
            for name, value in user_prompts.items():
                self.register_user_prompt(name, value, overwrite=True)

        if templates:
            for name, value in templates.items():
                role: PromptRole = (
                    value.role if isinstance(value, PromptTemplate) else "user"
                )
                self.register(name, value, role=role, overwrite=True)

    # ------------------------------------------------------------------
    # Properties & Introspection
    # ------------------------------------------------------------------

    @property
    def system_names(self) -> List[str]:
        """Ordered list of all registered system prompt template names."""
        return list(self._system_prompts.keys())

    @property
    def user_names(self) -> List[str]:
        """Ordered list of all registered user prompt template names."""
        return list(self._user_prompts.keys())

    @property
    def names(self) -> List[str]:
        """Ordered list of unique prompt names across user and system registries."""
        seen: Dict[str, None] = {}
        for name in self._user_prompts:
            seen[name] = None
        for name in self._system_prompts:
            seen[name] = None
        return list(seen.keys())

    def list_system_prompts(self) -> Dict[str, PromptTemplate]:
        """Return a shallow copy of all registered system prompts keyed by name."""
        return dict(self._system_prompts)

    def list_user_prompts(self) -> Dict[str, PromptTemplate]:
        """Return a shallow copy of all registered user prompts keyed by name."""
        return dict(self._user_prompts)

    def list_templates(self) -> Dict[str, PromptTemplate]:
        """Return a combined shallow copy of system and user prompts keyed by name."""
        combined = dict(self._system_prompts)
        combined.update(self._user_prompts)
        return combined

    def has_system_prompt(self, name: str) -> bool:
        """Return True if a system prompt named `name` is registered."""
        return isinstance(name, str) and name in self._system_prompts

    def has_user_prompt(self, name: str) -> bool:
        """Return True if a user prompt named `name` is registered."""
        return isinstance(name, str) and name in self._user_prompts

    # ------------------------------------------------------------------
    # Internal Registry Helpers
    # ------------------------------------------------------------------

    def _get_registry(self, role: PromptRole) -> Dict[str, PromptTemplate]:
        if role == "system":
            return self._system_prompts
        if role == "user":
            return self._user_prompts
        raise ValueError(
            f"Invalid prompt role '{role}'. Expected one of {_VALID_ROLES}.")

    def _register_for_role(
        self,
        role: PromptRole,
        name: str,
        template: Union[str, PromptTemplate],
        *,
        description: str = "",
        defaults: Optional[Mapping[str, Any]] = None,
        overwrite: bool = True,
    ) -> PromptTemplate:
        registry = self._get_registry(role)
        clean_name = name.strip() if isinstance(name, str) else ""
        if not clean_name:
            raise ValueError("Template name must be a non-empty string.")
        if not overwrite and clean_name in registry:
            raise ValueError(
                f"{role.capitalize()} prompt template '{clean_name}' is already registered."
            )

        if isinstance(template, PromptTemplate):
            merged_defaults = dict(template.defaults)
            if defaults:
                merged_defaults.update(defaults)
            entry = PromptTemplate(
                name=clean_name,
                template=template.template,
                description=description or template.description,
                defaults=merged_defaults,
                role=role,
            )
        elif isinstance(template, str):
            entry = PromptTemplate(
                name=clean_name,
                template=template,
                description=description,
                defaults=dict(defaults or {}),
                role=role,
            )
        else:
            raise TypeError(
                f"Expected str or PromptTemplate for '{clean_name}', got {type(template).__name__}."
            )

        registry[clean_name] = entry
        return entry

    def _get_required_for_role(self, role: PromptRole, name: str) -> PromptTemplate:
        registry = self._get_registry(role)
        if name not in registry:
            raise KeyError(
                f"Unknown {role} prompt template '{name}'. Available: {list(registry.keys())}"
            )
        return registry[name]

    def _unregister_for_role(self, role: PromptRole, name: str) -> PromptTemplate:
        registry = self._get_registry(role)
        if name not in registry:
            raise KeyError(
                f"Unknown {role} prompt template '{name}'. Available: {list(registry.keys())}"
            )
        return registry.pop(name)

    # ------------------------------------------------------------------
    # Dedicated System Prompt API
    # ------------------------------------------------------------------

    def register_system_prompt(
        self,
        name: str,
        template: Union[str, PromptTemplate],
        *,
        description: str = "",
        defaults: Optional[Mapping[str, Any]] = None,
        overwrite: bool = True,
    ) -> PromptTemplate:
        """Register a named system prompt template."""
        return self._register_for_role(
            "system",
            name,
            template,
            description=description,
            defaults=defaults,
            overwrite=overwrite,
        )

    def unregister_system_prompt(self, name: str) -> PromptTemplate:
        """Remove and return a system prompt template by name."""
        return self._unregister_for_role("system", name)

    def get_system_prompt(self, name: str) -> PromptTemplate:
        """Return the system `PromptTemplate` for `name`, raising `KeyError` if unknown."""
        return self._get_required_for_role("system", name)

    def get_system_variables(self, name: str) -> Tuple[str, ...]:
        """Return all placeholder variable names declared in system prompt `name`."""
        return self.get_system_prompt(name).variables

    def get_required_system_variables(self, name: str) -> Tuple[str, ...]:
        """Return system prompt variable names without defaults."""
        return self.get_system_prompt(name).required_variables

    def render_system_prompt(
        self,
        template_name: str,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        *,
        strict: bool = False,
        **kwargs: Any,
    ) -> str:
        """Reference a system prompt by name and render it with custom variables."""
        tpl = self.get_system_prompt(template_name)
        return tpl.format(variables, strict=strict, **kwargs)

    def format_system_prompt(
        self,
        template_name: str,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        *,
        strict: bool = False,
        **kwargs: Any,
    ) -> str:
        """Alias for `render_system_prompt()`."""
        return self.render_system_prompt(template_name, variables, strict=strict, **kwargs)

    def partial_system_prompt(
        self,
        template_name: str,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        **kwargs: Any,
    ) -> PromptTemplate:
        """Return a copy of system prompt `template_name` with pre-bound variables."""
        tpl = self.get_system_prompt(template_name)
        return tpl.partial(variables, **kwargs)

    # ------------------------------------------------------------------
    # Dedicated User Prompt API
    # ------------------------------------------------------------------

    def register_user_prompt(
        self,
        name: str,
        template: Union[str, PromptTemplate],
        *,
        description: str = "",
        defaults: Optional[Mapping[str, Any]] = None,
        overwrite: bool = True,
    ) -> PromptTemplate:
        """Register a named user prompt template."""
        return self._register_for_role(
            "user",
            name,
            template,
            description=description,
            defaults=defaults,
            overwrite=overwrite,
        )

    def unregister_user_prompt(self, name: str) -> PromptTemplate:
        """Remove and return a user prompt template by name."""
        return self._unregister_for_role("user", name)

    def get_user_prompt(self, name: str) -> PromptTemplate:
        """Return the user `PromptTemplate` for `name`, raising `KeyError` if unknown."""
        return self._get_required_for_role("user", name)

    def get_user_variables(self, name: str) -> Tuple[str, ...]:
        """Return all placeholder variable names declared in user prompt `name`."""
        return self.get_user_prompt(name).variables

    def get_required_user_variables(self, name: str) -> Tuple[str, ...]:
        """Return user prompt variable names without defaults."""
        return self.get_user_prompt(name).required_variables

    def render_user_prompt(
        self,
        template_name: str,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        *,
        strict: bool = False,
        **kwargs: Any,
    ) -> str:
        """Reference a user prompt by name and render it with custom variables."""
        tpl = self.get_user_prompt(template_name)
        return tpl.format(variables, strict=strict, **kwargs)

    def format_user_prompt(
        self,
        template_name: str,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        *,
        strict: bool = False,
        **kwargs: Any,
    ) -> str:
        """Alias for `render_user_prompt()`."""
        return self.render_user_prompt(template_name, variables, strict=strict, **kwargs)

    def partial_user_prompt(
        self,
        template_name: str,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        **kwargs: Any,
    ) -> PromptTemplate:
        """Return a copy of user prompt `template_name` with pre-bound variables."""
        tpl = self.get_user_prompt(template_name)
        return tpl.partial(variables, **kwargs)

    # ------------------------------------------------------------------
    # Combined Pair Rendering
    # ------------------------------------------------------------------

    def render_pair(
        self,
        system_name: str,
        user_name: str,
        *,
        system_variables: Optional[Mapping[str, Any]] = None,
        user_variables: Optional[Mapping[str, Any]] = None,
        strict: bool = False,
        **shared_variables: Any,
    ) -> RenderedPromptPair:
        """Render a `(system, user)` prompt pair independently with optional shared variables."""
        sys_vars: Dict[str, Any] = dict(shared_variables)
        if system_variables:
            sys_vars.update(system_variables)

        usr_vars: Dict[str, Any] = dict(shared_variables)
        if user_variables:
            usr_vars.update(user_variables)

        system_text = self.render_system_prompt(
            system_name, sys_vars, strict=strict)
        user_text = self.render_user_prompt(user_name, usr_vars, strict=strict)
        return RenderedPromptPair(system=system_text, user=user_text)

    def render_structured_prompt(
        self,
        query: str,
        output_structure: Any,
        *,
        query_params: Optional[Mapping[str, Any]] = None,
        context: str = "",
        instructions: Optional[str] = None,
        domain: Optional[str] = None,
        system_name: str = "structured_answer_system",
        user_name: str = "structured_answer",
        **custom_query_params: Any,
    ) -> RenderedPromptPair:
        """Render a `(system, user)` pair for custom query parameters and a target class structure.

        Args:
            query: The user query/question.
            output_structure: Target class (`BaseModel`, `dataclass`, `TypedDict`, annotated class),
                JSON schema dict, or schema description string.
            query_params: Optional mapping of custom query parameters.
            context: Retrieved or supporting context text.
            instructions: Optional override for `structured_answer` instructions.
            domain: Optional override for `structured_answer_system` domain.
            system_name: System template name (defaults to `'structured_answer_system'`).
            user_name: User template name (defaults to `'structured_answer'`).
            **custom_query_params: Additional custom query parameters merged into `query_params`.
        """
        schema_text = describe_output_schema(output_structure)
        merged_params: Dict[str, Any] = dict(query_params or {})
        merged_params.update(custom_query_params)

        sys_vars: Dict[str, Any] = {"output_schema": schema_text}
        if domain is not None:
            sys_vars["domain"] = domain

        usr_vars: Dict[str, Any] = {
            "query": query,
            "output_schema": schema_text,
            "query_params": _format_query_params(merged_params),
            "context": context,
        }
        if instructions is not None:
            usr_vars["instructions"] = instructions

        return self.render_pair(
            system_name,
            user_name,
            system_variables=sys_vars,
            user_variables=usr_vars,
        )

    # ------------------------------------------------------------------
    # Unified / Role-Optional Lookup & Compatibility Helpers
    # ------------------------------------------------------------------

    def register(
        self,
        name: str,
        template: Union[str, PromptTemplate],
        *,
        description: str = "",
        defaults: Optional[Mapping[str, Any]] = None,
        role: Optional[PromptRole] = None,
        overwrite: bool = True,
    ) -> PromptTemplate:
        """Register a prompt template into the `role` ('user' or 'system') registry."""
        resolved_role: PromptRole = (
            role
            if role is not None
            else (template.role if isinstance(template, PromptTemplate) else "user")
        )
        return self._register_for_role(
            resolved_role,
            name,
            template,
            description=description,
            defaults=defaults,
            overwrite=overwrite,
        )

    def unregister(
        self,
        name: str,
        *,
        role: Optional[PromptRole] = None,
    ) -> PromptTemplate:
        """Remove and return a template by name (checking user then system if `role` is None)."""
        if role is not None:
            return self._unregister_for_role(role, name)
        if name in self._user_prompts:
            return self._user_prompts.pop(name)
        if name in self._system_prompts:
            return self._system_prompts.pop(name)
        raise KeyError(
            f"Unknown prompt template '{name}'. Available: {self.names}"
        )

    def get(
        self,
        name: str,
        default: Optional[PromptTemplate] = None,
        *,
        role: Optional[PromptRole] = None,
    ) -> Optional[PromptTemplate]:
        """Return the `PromptTemplate` for `name`, or `default` if not found."""
        if role is not None:
            return self._get_registry(role).get(name, default)
        if name in self._user_prompts:
            return self._user_prompts[name]
        return self._system_prompts.get(name, default)

    def get_template(
        self,
        name: str,
        *,
        role: Optional[PromptRole] = None,
    ) -> PromptTemplate:
        """Return the `PromptTemplate` for `name`, raising `KeyError` if unknown."""
        if role is not None:
            return self._get_required_for_role(role, name)
        if name in self._user_prompts:
            return self._user_prompts[name]
        if name in self._system_prompts:
            return self._system_prompts[name]
        raise KeyError(
            f"Unknown prompt template '{name}'. Available: {self.names}"
        )

    def get_variables(
        self,
        name: str,
        *,
        role: Optional[PromptRole] = None,
    ) -> Tuple[str, ...]:
        """Return all placeholder variable names declared in template `name`."""
        return self.get_template(name, role=role).variables

    def get_required_variables(
        self,
        name: str,
        *,
        role: Optional[PromptRole] = None,
    ) -> Tuple[str, ...]:
        """Return variable names without defaults for template `name`."""
        return self.get_template(name, role=role).required_variables

    def format(
        self,
        template_name: str,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        *,
        role: Optional[PromptRole] = None,
        strict: bool = False,
        **kwargs: Any,
    ) -> str:
        """Reference a template by name and render it with custom variables."""
        tpl = self.get_template(template_name, role=role)
        return tpl.format(variables, strict=strict, **kwargs)

    def render(
        self,
        template_name: str,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        *,
        role: Optional[PromptRole] = None,
        strict: bool = False,
        **kwargs: Any,
    ) -> str:
        """Alias for `format()`."""
        return self.format(template_name, variables, role=role, strict=strict, **kwargs)

    def partial(
        self,
        template_name: str,
        variables: Optional[Mapping[str, Any]] = None,
        /,
        *,
        role: Optional[PromptRole] = None,
        **kwargs: Any,
    ) -> PromptTemplate:
        """Return a copy of template `template_name` with pre-bound custom variables."""
        tpl = self.get_template(template_name, role=role)
        return tpl.partial(variables, **kwargs)

    def __getitem__(self, name: str) -> PromptTemplate:
        return self.get_template(name)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and (
            name in self._user_prompts or name in self._system_prompts
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self._user_prompts) + len(self._system_prompts)


prompt_config = PromptConfig()

__all__ = [
    "PromptConfig",
    "PromptRole",
    "PromptTemplate",
    "RenderedPromptPair",
    "describe_output_schema",
    "prompt_config",
]
