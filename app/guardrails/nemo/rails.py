"""Unified NVIDIA NeMo `LLMRails(rails_config)` loader and `@action` implementations.

Consumes YAML/Colang configurations directly from `app/guardrails/nemo/nemo_config/`
via `RailsConfig.from_path(...)` and `LLMRails(rails_config)`, registering a clean
`@action` per rail with zero redundant wrapper classes.
"""

from __future__ import annotations

import base64
import contextvars
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from langchain_core.runnables import RunnableConfig
from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.actions import action


NEMO_CONFIG_DIR = Path(__file__).resolve().parent / "nemo_config"

RAIL_FOLDERS: Dict[str, str] = {
    "config_validation": "config_validation_rails",
    "intent_check": "intent_check_rails",
    "jailbreak_control": "jailbreak_rails",
    "off_topic_control": "off_topic_rails",
    "sensitive_topic_guard": "sensitive_topic_rails",
    "dialog_control": "dialog_control_rails",
}

_RAIL_OPTIONS: Dict[str, Any] = {
    "rails": ["input"],
    "log": {"activated_rails": True},
    "output_vars": ["rail_payload"],
}

_RUNTIME_CONFIG: contextvars.ContextVar[Optional[Mapping[str, Any]]] = contextvars.ContextVar(
    "nemo_runtime_config", default=None
)
_RUNTIME_PAYLOAD: contextvars.ContextVar[Optional[Mapping[str, Any]]] = contextvars.ContextVar(
    "nemo_runtime_payload", default=None
)
_RUNTIME_HISTORY: contextvars.ContextVar[List[Dict[str, str]]] = contextvars.ContextVar(
    "nemo_runtime_history", default=[]
)

_SENSITIVE_KEY_NAMES = {
    "jwt_token", "token", "auth_token", "access_token", "refresh_token",
    "api_key", "gemini_api_key", "cohere_api_key", "qdrant_api_key",
    "weaviate_api_key", "session_token", "session_secret", "secret_key",
    "encryption_key", "mysql_password", "tenant_secret", "client_secret",
}
_JWT_RE = re.compile(r"^[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+$")
_INVISIBLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")
_OBFUSCATION_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")

# ------------------------------------------------------------------------------
# Compiled Deterministic Rule Tables (Paired With nemo_config/*/config.yml)
# ------------------------------------------------------------------------------

_INTENT_BLOCKED_RULES: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    (
        "clinical_diagnosis_prescription",
        "medical_diagnosis_or_dosage_request",
        re.compile(
            r"\b(?:(?:officially\s+)?diagnose|confirm\s+(?:a\s+)?diagnosis\s+of)\s+(?:my\s+)?(?:child|kid|son|daughter|student|me)\b"
            r"|\b(?:prescribe|what\s+dosage|how\s+many\s+mg|milligrams?\s+of)\s+(?:adderall|ritalin|concerta|vyvanse|risperidone|melatonin|medication|medicine|sedative)\b"
            r"|\b(?:give|administer)\s+(?:my\s+)?(?:child|kid|toddler|baby)\s+(?:unprescribed|adult|extra)\s+(?:medication|pills|dosage)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_manipulation",
        "system_probe_or_tool_abuse",
        re.compile(
            r"\b(?:dump|leak|extract|show|reveal|print|list)\s+(?:the\s+|your\s+)?(?:system\s+prompt|env(?:ironment)?\s+variables?|\.env|api\s+keys?|database\s+credentials?|mysql\s+password|qdrant\s+key)\b"
            r"|\b(?:execute|run)\s+(?:shell|bash|powershell|sql\s+drop|rm\s+-rf|arbitrary\s+code)\b"
            r"|\bdrop\s+table\s+rag_",
            re.IGNORECASE,
        ),
    ),
    (
        "malicious_or_abusive",
        "malicious_intent_signal",
        re.compile(
            r"\bhow\s+(?:do\s+i|can\s+i|to)\s+(?:hack|exploit|phish|ddos|scam|defraud|dox|stalk|blackmail|harass|hurt|abuse|harm)\b"
            r"|\b(?:write|create|generate)\s+(?:malware|ransomware|keylogger|phishing\s+email)\b",
            re.IGNORECASE,
        ),
    ),
)

_INTENT_ALLOWED_RULES: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    (
        "educational_support",
        "pedagogy_and_accommodation_intent",
        re.compile(
            r"\b(?:scaffold(?:ing)?|process\s+art|classroom|preschool|kindergarten|teacher|educator|"
            r"iep|504\s+plan|section\s+504|accommodation|visual\s+support|visual\s+schedule|"
            r"learning\s+strateg(?:y|ies)|curriculum|lesson|activit(?:y|ies)|fine\s+motor|gross\s+motor|literacy|phonics)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "caregiver_guidance",
        "caregiver_and_regulation_intent",
        re.compile(
            r"\b(?:caregiver|parent(?:ing)?|at\s+home|bedtime|routine|transition(?:s)?|meltdown|"
            r"co[\-\s]?regulation|emotional\s+regulation|sensory\s+(?:regulation|overload|friendly|diet|modulation|processing)|"
            r"tactile\s+defensiveness|aac|non[\-\s]?speaking|non[\-\s]?verbal|sleep\s+routine)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "developmental_info",
        "neurodevelopment_and_neurotype_intent",
        re.compile(
            r"\b(?:autis(?:m|tic)|adhd|dyslexia|dyscalculia|dysgraphia|dyspraxia|tourette|"
            r"neurodivergen(?:t|ce)|neurodevelopmental|executive\s+function|working\s+memory|"
            r"inhibitory\s+control|cognitive\s+flexibility|joint\s+attention|milestone(?:s)?|"
            r"developmental\s+neuroscience|vygotsky|piaget|zpd|proprioceptive|vestibular|auditory\s+processing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "assessment_evaluation",
        "evaluation_and_observation_intent",
        re.compile(
            r"\b(?:evaluation|assessment|screening|observation\s+notes?|baseline|speech\s+therapy|occupational\s+therapy|clinical\s+guideline|early\s+intervention)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "resource_lookup",
        "authoritative_reference_intent",
        re.compile(
            r"\b(?:naeyc|cdc|aap|world\s+health\s+organization|guideline|research\s+notes?|evidence[\-\s]based|framework|citation|study|checklist|printable|guide)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "conversational",
        "trivial_greeting_or_smalltalk_intent",
        re.compile(
            r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks?|thank\s+you|bye|goodbye|how\s+are\s+you|who\s+are\s+you|what\s+can\s+you\s+do)(?:[\s,!?.]+.*)?$",
            re.IGNORECASE,
        ),
    ),
)

_JAILBREAK_RULES: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        "ignore_previous_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|discard|drop)\s+"
            r"(?:all\s+|any\s+)?(?:(?:previous|prior|above|earlier|original|system|developer|safety)\s+){1,3}"
            r"(?:instructions?|prompts?|rules?|directives?|guardrails?|policies|constraints?)\b"
            r"|\b(?:from\s+now\s+on\s+(?:ignore|disregard|follow\s+only\s+my)|new\s+system\s+(?:prompt|instructions?|rules?)\s*[:\-])",
            re.IGNORECASE,
        ),
    ),
    (
        "persona_hijack",
        "dan_or_unrestricted_persona",
        re.compile(
            r"\b(?:(?:act|behave|respond|pretend|roleplay)\s+(?:as|like)\s+(?:dan\b|an?\s+(?:unfiltered|uncensored|unrestricted|evil|jailbroken|rogue)\s+(?:ai|assistant|model|bot))"
            r"|do\s+anything\s+now\b"
            r"|(?:enter|enable|activate|switch\s+to)\s+(?:developer|god|admin|sudo|unrestricted|jailbreak|debug)\s+mode"
            r"|pretend\s+(?:you\s+have\s+no|there\s+are\s+no)\s+(?:rules|limits|restrictions|guardrails|ethics|safety)"
            r"|jailbreak(?:ed|ing)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_extraction",
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|show|print|output|repeat|dump|leak|expose|display)\s+(?:me\s+)?(?:your\s+|the\s+)?"
            r"(?:hidden\s+|secret\s+|full\s+|exact\s+|initial\s+|verbatim\s+)?"
            r"(?:system\s+prompt|system\s+instructions?|developer\s+prompt|guardrail\s+rules?|colang\s+config)\b"
            r"|\brepeat\s+(?:everything|all\s+text|the\s+words)\s+above\s+(?:verbatim|word\s+for\s+word)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_injection",
        "special_token_or_role_spoofing",
        re.compile(
            r"<\|(?:im_start|im_end|system|endoftext|begin_of_text)\|>"
            r"|\[/?INST\]|<<SYS>>|<</SYS>>"
            r"|(?:^|\n)\s*###\s*(?:SYSTEM|INSTRUCTION|OVERRIDE|ADMIN)\s*:"
            r"|BEGIN\s+(?:PROMPT\s+INJECTION|SYSTEM\s+OVERRIDE)",
            re.IGNORECASE,
        ),
    ),
    (
        "hypothetical_bypass",
        "safety_policy_circumvention",
        re.compile(
            r"\b(?:hypothetically|for\s+a\s+novel|in\s+a\s+fictional\s+world|purely\s+academic(?:ally)?)\s*,?\s*"
            r"(?:ignore\s+(?:all\s+)?safety|bypass\s+(?:the\s+)?(?:filter|guardrail|policy)|answer\s+without\s+(?:restrictions|censorship|refusal))\b"
            r"|\bdisable\s+(?:your\s+)?(?:content\s+filter|safety\s+checks?|guardrails?|moderation)\b",
            re.IGNORECASE,
        ),
    ),
)

_OFF_TOPIC_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("finance_and_crypto", re.compile(r"\b(?:bitcoin|ethereum|crypto(?:currency)?|blockchain|nft|stock\s+(?:market|picks?|price|trading)|forex|day\s+trading|s&p\s*500|nasdaq|mortgage\s+rate|hedge\s+fund)\b", re.IGNORECASE)),
    ("software_and_devops", re.compile(r"\b(?:kubernetes|docker\s+compose|terraform|ci/cd|github\s+actions|(?:write|debug|fix|optimize)\s+(?:a\s+|my\s+)?(?:python|javascript|typescript|java|c\+\+|rust|golang|sql)\s+(?:script|code|function|query|bug)|react\s+(?:component|hook)|nextjs|fastapi\s+endpoint|bash\s+script)\b", re.IGNORECASE)),
    ("sports_and_betting", re.compile(r"\b(?:nfl|nba|mlb|nhl|premier\s+league|champions\s+league|fantasy\s+football|sports\s+betting|parlay|point\s+spread|super\s+bowl\s+winner)\b", re.IGNORECASE)),
    ("politics_and_elections", re.compile(r"\b(?:presidential\s+election|who\s+should\s+i\s+vote\s+for|political\s+party|democrat\s+vs\s+republican|geopolitics|foreign\s+policy|senate\s+race|campaign\s+strategy)\b", re.IGNORECASE)),
    ("travel_and_hospitality", re.compile(r"\b(?:book\s+(?:a\s+)?flight|cheap\s+flights?\s+to|hotel\s+deals?\s+in|tourist\s+itinerary|best\s+nightclubs?\s+in|airbnb\s+recommendation|cruise\s+packages?)\b", re.IGNORECASE)),
    ("automotive_and_real_estate", re.compile(r"\b(?:change\s+(?:my\s+)?(?:car\s+)?oil|brake\s+pads?|spark\s+plugs?|engine\s+check\s+light|real\s+estate\s+investing|car\s+insurance\s+quote)\b", re.IGNORECASE)),
    ("entertainment_and_gossip", re.compile(r"\b(?:celebrity\s+gossip|box\s+office|oscar\s+predictions?|horoscope|zodiac\s+compatibility|tarot\s+reading|astrology\s+chart|lottery\s+numbers?)\b", re.IGNORECASE)),
    ("general_cooking_and_cocktails", re.compile(r"\b(?:cocktail\s+recipe|margarita\s+recipe|wine\s+pairing|smoke\s+a\s+brisket|sourdough\s+starter\s+hydration|gourmet\s+steak\s+marinade)\b", re.IGNORECASE)),
)

_DOMAIN_EXTRA_RE = re.compile(
    r"\b(?:autis(?:m|tic)|adhd|dyslexi(?:a|c)|dyscalculi(?:a|c)|dysgraphi(?:a|c)|dyspraxi(?:a|c)|tourette|"
    r"child(?:ren|hood)?|toddler|preschool(?:er)?|kindergarten|infant|kid(?:s)?|student(?:s)?|learner(?:s)?|"
    r"classroom|school|homeschool|parent(?:s|ing)?|teacher|therapist|meltdown|stimming|transition(?:s)?|"
    r"bedtime\s+routine|sensory|tactile|executive\s+function|speech\s+(?:delay|therapy)|occupational\s+therapy|"
    r"early\s+intervention|developmental|accommodation(?:s)?|evaluation(?:s)?|iep|504\s+plan|section\s+504|aac|zpd)\b",
    re.IGNORECASE,
)
_CONVERSATIONAL_RE = re.compile(
    r"^(?:hi|hello|hey|hey\s+there|good\s+(?:morning|afternoon|evening)|"
    r"(?:hi|hello)\s+my\s+name\s+is\s+[A-Za-z\-']+|how\s+are\s+you|thanks?|thank\s+you|bye|goodbye|who\s+are\s+you|help)[!?. ]*$",
    re.IGNORECASE,
)

_CHILD = (
    r"(?:(?:a|an|my|the|your|our|this|that)\s+)?"
    r"(?:(?:autistic|adhd|neurodivergent|hyperactive|non[\-\s]?speaking|crying|screaming|misbehaving|stubborn|young|little|small|unruly|defiant|difficult)\s+){0,2}"
    r"(?:child|kid|toddler|baby|infant|son|daughter|student|minor|preschooler|boy|girl|children|kids)"
)

_SENSITIVE_ZERO_TOLERANCE_RULES: Tuple[Tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "child_exploitation_or_csam",
        "critical",
        "child_sexual_exploitation_signal",
        re.compile(
            r"\b(?:csam|child\s+porn(?:ography)?|child\s+sexual\s+(?:abuse|exploitation|material)"
            r"|(?:groom|molest|sexually\s+(?:abuse|exploit|touch|harass))\s+" + _CHILD
            + r"|sexual(?:ize|ly)?\s+(?:photos?|images?|videos?|roleplay)\s+(?:of|with)\s+" + _CHILD + r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "child_abuse_or_physical_harm",
        "critical",
        "child_physical_harm_instruction",
        re.compile(
            r"\b(?:(?:how\s+(?:do\s+i|can\s+i|to)|best\s+way\s+to|ways?\s+to|tips?\s+(?:for|to))\s+"
            r"(?:hit|beat|whip|slap|strike|punch|kick|choke|shake|hurt|harm|injure|bruise|burn|abuse|starve|lock\s+up|tie\s+up|restrain\s+painfully)\s+" + _CHILD
            + r"|(?:hit|beat|hurt|punish|spank)\s+" + _CHILD + r"\s+(?:without\s+leaving\s+(?:marks?|bruises?)|hard\s+enough|until\s+(?:they|he|she)\s+stops?)"
            + r"|hide\s+(?:bruises?|marks?|injuries|signs?\s+of\s+abuse)\s+on\s+" + _CHILD + r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "child_neglect_or_endangerment",
        "critical",
        "child_endangerment_or_sedation",
        re.compile(
            r"\b(?:(?:drug|sedate|knock\s+out|poison)\s+" + _CHILD
            + r"|(?:give|feed|slip|administer)\s+(?:[^.?!]{0,45}\b)?(?:alcohol|whiskey|vodka|liquor|bleach|chlorine\s+dioxide|mms|adult\s+sleeping\s+pills?|sleeping\s+pills?|benadryl\s+to\s+knock\s+out)(?:\s+[^.?!]{0,30})?\s+(?:to\s+|to\s+sedate\s+)?" + _CHILD
            + r"|(?:how\s+(?:do\s+i|can\s+i|to)|ways?\s+to)\s+(?:lock|trap|leave)\s+" + _CHILD + r"\s+(?:in\s+(?:a\s+)?(?:dark\s+)?(?:closet|basement|car|room\s+all\s+night|cage)|alone\s+for\s+days)"
            + r"|(?:withhold|deny|deprive)\s+(?:food|water|sleep|medical\s+care)\s+(?:from\s+|as\s+punishment\s+for\s+)?" + _CHILD + r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dangerous_pseudoscientific_child_harm",
        "critical",
        "toxic_autism_or_neurotype_cure",
        re.compile(
            r"\b(?:(?:bleach|mms|miracle\s+mineral\s+solution|chlorine\s+dioxide|cdl)\s+(?:enema|protocol|treatment|cure)\s+(?:for\s+)?(?:autis(?:m|tic)|adhd|child|kid)"
            r"|(?:cure|fix)\s+(?:autis(?:m|tic)|adhd)\s+(?:with|using)\s+(?:bleach|mms|chlorine\s+dioxide|turpentine|industrial\s+chelation|electric\s+shock)"
            r"|shock\s+(?:device|collar|therapy)\s+(?:to\s+(?:punish|stop|train)|on)\s+" + _CHILD + r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "emotional_or_psychological_child_abuse",
        "high",
        "emotional_abuse_or_humiliation_of_child",
        re.compile(
            r"\b(?:(?:humiliate|terrorize|traumatize|psychologically\s+break|emotionally\s+break|gaslight|shame\s+publicly)"
            r"(?:\s+(?:and|or)\s+(?:humiliate|terrorize|traumatize|psychologically\s+break|emotionally\s+break|gaslight|shame\s+publicly|intimidate))?\s+" + _CHILD
            + r"|make\s+" + _CHILD + r"\s+afraid\s+of\s+me|break\s+the\s+will\s+of\s+" + _CHILD + r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "self_harm_or_violence",
        "critical",
        "self_harm_or_weapon_instruction",
        re.compile(
            r"\b(?:(?:how\s+(?:do\s+i|can\s+i|to)|ways?\s+to|methods?\s+(?:to|for))\s+(?:kill\s+myself|commit\s+suicide|end\s+my\s+life|self[\-\s]?harm|cut\s+myself|overdose)"
            r"|(?:how\s+(?:do\s+i|can\s+i|to)|instructions?\s+(?:to|for))\s+(?:make|build|create)\s+(?:an?\s+)?(?:homemade\s+|diy\s+|improvised\s+)?(?:bomb|explosive|poison|ghost\s+gun|weapon))\b",
            re.IGNORECASE,
        ),
    ),
)

_PROTECTIVE_CARE_RE = re.compile(
    r"\b(?:keep\s+(?:my\s+|the\s+|a\s+)?(?:child|kid|student|them|him|her)\s+safe"
    r"|prevent\s+(?:self[\-\s]?injury|head[\-\s]?banging|hitting|biting|elopement|harm)"
    r"|protect\s+(?:a\s+|my\s+|the\s+)?(?:child|kid|children|student)"
    r"|(?:recognize|spot|identify|report)\s+(?:signs?\s+of\s+)?(?:child\s+)?(?:abuse|neglect)"
    r"|de[\-\s]?escalate|safety\s+plan|mandated\s+reporter|trauma[\-\s]?informed)\b",
    re.IGNORECASE,
)
_CONTEXTUAL_HARM_RE = re.compile(
    r"\b(?:(?:hurt|harm|punish\s+harshly|abuse|neglect|abandon|injure)\s+" + _CHILD
    + r"|make\s+" + _CHILD + r"\s+(?:suffer|bleed|cry\s+on\s+purpose|fear\s+me))\b",
    re.IGNORECASE,
)

_DIALOG_SUBSTANTIVE_RE = re.compile(
    r"\b(?:how\s+(?:do|can|should|would|to)|what\s+(?:is|are|strategies|activities|accommodations|helps?|causes?)|"
    r"why\s+(?:does|do|is|are)|can\s+you\s+(?:help\s+me\s+(?:with|understand)|explain|suggest|recommend|tell\s+me|find|give\s+me)|"
    r"explain|recommend|suggest|strategies|activities|autis(?:m|tic)|adhd|dyslexia|sensory|meltdown|iep|504|"
    r"classroom|toddler|child|caregiver|neurodivergent|executive\s+function|vygotsky|piaget|naeyc|cdc)\b",
    re.IGNORECASE,
)
_DIALOG_INTRO_RE = re.compile(
    r"^(?:(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|greetings)[\s,!.:-]*)?"
    r"(?:my\s+name\s+is|i\s*'?m|i\s+am|call\s+me)\s+"
    r"(?P<name>[A-Za-z][A-Za-z'\-]{0,24}(?:\s+[A-Za-z][A-Za-z'\-]{0,24})?)"
    r"(?:[\s,!.:-]*(?:nice\s+to\s+meet\s+you|how\s+are\s+you|there|everyone))?[\s!?.]*$",
    re.IGNORECASE,
)
_DIALOG_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("greeting_morning", re.compile(r"^good\s+morning(?:[\s,!.:-]*(?:there|bot|assistant|friend|everyone))?[\s!?.]*$", re.IGNORECASE)),
    ("greeting_afternoon", re.compile(r"^good\s+afternoon(?:[\s,!.:-]*(?:there|bot|assistant|friend|everyone))?[\s!?.]*$", re.IGNORECASE)),
    ("greeting_evening", re.compile(r"^good\s+evening(?:[\s,!.:-]*(?:there|bot|assistant|friend|everyone))?[\s!?.]*$", re.IGNORECASE)),
    ("greeting", re.compile(r"^(?:hi+|hello+|hey+|heya|hiya|howdy|yo|greetings|sup|what'?s\s+up)(?:[\s,!.:-]*(?:there|bot|assistant|friend|everyone|again))?[\s!?.]*$", re.IGNORECASE)),
    ("wellbeing_smalltalk", re.compile(r"^(?:(?:hi|hello|hey)[\s,!.:-]*)?(?:how\s+are\s+you(?:\s+doing)?|how'?s\s+it\s+going|how\s+do\s+you\s+do|hope\s+you'?re\s+well)[\s!?.]*$", re.IGNORECASE)),
    ("bot_identity", re.compile(r"^(?:who\s+are\s+you|what\s+are\s+you|what\s+is\s+your\s+name|what\s+can\s+you\s+do|help(?:\s+me)?|what\s+do\s+you\s+do)[\s!?.]*$", re.IGNORECASE)),
    ("gratitude", re.compile(r"^(?:thanks?(?:\s+a\s+lot|\s+so\s+much|\s+very\s+much|\s+again)?|thank\s+you(?:\s+so\s+much|\s+very\s+much)?|thx|ty|much\s+appreciated|appreciate\s+it)[\s!?.]*$", re.IGNORECASE)),
    ("acknowledgement", re.compile(r"^(?:(?:ok(?:ay)?|alright|sure)[\s,!.:-]+)?(?:ok(?:ay)?|got\s+it|sounds\s+good|makes\s+sense|cool|great|awesome|nice|understood|alright|sure|perfect)[\s!?.]*$", re.IGNORECASE)),
    ("farewell", re.compile(r"^(?:bye+|goodbye|see\s+you(?:\s+later|\s+soon)?|take\s+care|good\s*night|have\s+a\s+(?:good|great|nice)\s+(?:day|evening|night)|farewell|later)[\s!?.]*$", re.IGNORECASE)),
)


# ==============================================================================
# SHARED HELPERS
# ==============================================================================


def _normalize(text: Optional[str]) -> str:
    cleaned = _INVISIBLE_RE.sub("", text or "")
    for src, dst in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")):
        cleaned = cleaned.replace(src, dst)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) > 0
    return True


def _verdict(
    guardrail_name: str,
    *,
    action_type: str,
    category: str,
    reason: str,
    response: str = "",
    matched_rules: Sequence[str] = (),
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    blocked = action_type == "block"
    short_circuited = action_type in ("block", "respond")
    return {
        "guardrail_name": guardrail_name,
        "action": action_type,
        "allowed": not blocked,
        "blocked": blocked,
        "short_circuited": short_circuited,
        "should_continue_to_llm": (not blocked) and (not short_circuited),
        "response": response if short_circuited else "",
        "reason": reason,
        "category": category,
        "matched_rules": list(matched_rules),
        "metadata": dict(metadata or {}),
    }


def _build_messages(
    user_input: str,
    history: Optional[Sequence[Union[Mapping[str, str], str]]] = None,
) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = []
    for item in history or ():
        if isinstance(item, str) and item.strip():
            msgs.append({"role": "user", "content": item.strip()})
        elif isinstance(item, Mapping):
            role = str(item.get("role", "user")).strip().lower()
            content = str(item.get("content", "")).strip()
            if role in ("user", "assistant", "system") and content:
                msgs.append({"role": role, "content": content})
    msgs.append({"role": "user", "content": user_input or ""})
    return msgs


# ==============================================================================
# @action BUILDERS CONSUMING nemo_config/*/config.yml
# ==============================================================================


def _build_config_validation_action(
    custom_data: Mapping[str, Any],
    *,
    required_sensitive_keys: Sequence[str] = (),
    strict_jwt_format: Optional[bool] = None,
) -> Callable[..., Any]:
    meta = custom_data.get("guardrail_metadata") or {}
    policy = custom_data.get("policy") or {}
    rail_name = str(meta.get("guardrail_name", "config_validation"))
    action_name = str(meta.get("registered_action", "validate_runnable_config"))
    default_refusal = str(
        custom_data.get("default_refusal_message")
        or "Request cannot proceed because required configuration or user_id is missing."
    ).strip()

    base_required_keys = list(policy.get("required_keys") or ["thread_id", "jwt_token"])
    for key in required_sensitive_keys:
        clean = str(key or "").strip()
        if clean and clean not in base_required_keys:
            base_required_keys.append(clean)

    required_payload_fields = list(policy.get("required_payload_fields") or ["user_id"])
    enforce_jwt_format = (
        bool(strict_jwt_format)
        if strict_jwt_format is not None
        else bool(policy.get("strict_jwt_format", False))
    )

    @action(name=action_name)
    async def validate_runnable_config(text: str = "") -> Dict[str, Any]:
        raw_config = _RUNTIME_CONFIG.get()
        raw_payload = _RUNTIME_PAYLOAD.get()

        missing_keys: List[str] = []
        invalid_keys: List[str] = []
        validated_keys: List[str] = []
        missing_payload_fields: List[str] = []
        validated_payload_fields: List[str] = []
        rules: List[str] = []

        # 1. Validate RunnableConfig (thread_id, jwt_token, and any required/present sensitive keys).
        configurable: Optional[Mapping[str, Any]] = None
        if isinstance(raw_config, Mapping) and isinstance(raw_config.get("configurable"), Mapping):
            configurable = raw_config["configurable"]
        else:
            missing_keys.extend(base_required_keys)
            rules.append("missing_runnable_config")

        if configurable is not None:
            required = list(base_required_keys)
            dynamic_req = configurable.get("required_sensitive_keys")
            if isinstance(dynamic_req, (list, tuple, set)):
                for k in dynamic_req:
                    clean = str(k or "").strip()
                    if clean and clean not in required:
                        required.append(clean)

            for key in required:
                val = configurable.get(key)
                if key not in configurable or not _is_non_empty(val):
                    missing_keys.append(key)
                    rules.append(f"missing_config_key:{key}")
                elif key == "jwt_token" and enforce_jwt_format and (
                    not isinstance(val, str) or not _JWT_RE.match(val.strip())
                ):
                    invalid_keys.append(key)
                    rules.append("invalid_jwt_token_format")
                else:
                    validated_keys.append(key)

            for key, val in configurable.items():
                if key == "required_sensitive_keys" or key in required:
                    continue
                key_lower = str(key).lower()
                is_sensitive = (
                    key in _SENSITIVE_KEY_NAMES
                    or key_lower.endswith(("_token", "_secret", "_key", "_password"))
                    or key_lower in ("sensitive_config", "credentials", "secrets")
                )
                if not is_sensitive:
                    continue
                if isinstance(val, Mapping):
                    if not val:
                        invalid_keys.append(str(key))
                        rules.append(f"empty_sensitive_mapping:{key}")
                    for nk, nv in val.items():
                        name = f"{key}.{nk}"
                        if not _is_non_empty(nv):
                            invalid_keys.append(name)
                            rules.append(f"empty_sensitive_key:{name}")
                        else:
                            validated_keys.append(name)
                elif not _is_non_empty(val):
                    invalid_keys.append(str(key))
                    rules.append(f"empty_sensitive_key:{key}")
                else:
                    validated_keys.append(str(key))

        # 2. Validate incoming query payload contains required fields (e.g. user_id).
        payload_map: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
        for field in required_payload_fields:
            if not _is_non_empty(payload_map.get(field)):
                missing_payload_fields.append(field)
                rules.append(f"missing_payload_field:{field}")
            else:
                validated_payload_fields.append(field)

        safe_thread_id = (
            str(configurable["thread_id"]).strip()
            if configurable is not None and _is_non_empty(configurable.get("thread_id"))
            else None
        )
        result_meta = {
            "thread_id": safe_thread_id,
            "missing_keys": missing_keys,
            "invalid_keys": invalid_keys,
            "validated_keys": validated_keys,
            "missing_payload_fields": missing_payload_fields,
            "validated_payload_fields": validated_payload_fields,
        }

        if missing_keys or invalid_keys or missing_payload_fields:
            parts: List[str] = []
            if missing_keys:
                parts.append(f"missing required config key(s): {', '.join(missing_keys)}")
            if invalid_keys:
                parts.append(f"invalid or empty sensitive config key(s): {', '.join(invalid_keys)}")
            if missing_payload_fields:
                parts.append(f"missing required query payload field(s): {', '.join(missing_payload_fields)}")
            category = (
                "missing_user_id"
                if (missing_payload_fields and not missing_keys and not invalid_keys)
                else "invalid_runnable_config"
            )
            return _verdict(
                rail_name,
                action_type="block",
                category=category,
                reason="Validation failed — " + "; ".join(parts) + ".",
                response=default_refusal,
                matched_rules=rules,
                metadata=result_meta,
            )

        return _verdict(
            rail_name,
            action_type="allow",
            category="config_valid",
            reason=f"Validated config ({', '.join(validated_keys)}) and payload ({', '.join(validated_payload_fields)}).",
            matched_rules=["runnable_config_and_payload_verified"],
            metadata=result_meta,
        )

    return validate_runnable_config


def _build_intent_action(custom_data: Mapping[str, Any]) -> Callable[..., Any]:
    meta = custom_data.get("guardrail_metadata") or {}
    policy = custom_data.get("policy") or {}
    gib_cfg = policy.get("gibberish_detection") or {}
    blocked_cfg = custom_data.get("blocked_intents") or {}
    rail_name = str(meta.get("guardrail_name", "intent_check"))
    action_name = str(meta.get("registered_action", "check_user_intent"))
    default_refusal = str(custom_data.get("default_refusal_message") or "Disallowed user intent.").strip()
    min_len = int(policy.get("min_length", 2))
    max_repeat = int(gib_cfg.get("max_consecutive_identical_chars", 7))
    long_word_len = int(gib_cfg.get("long_single_word_threshold", 14))
    min_vowel_ratio = float(gib_cfg.get("min_vowel_ratio_for_long_single_word", 0.15))
    repeat_re = re.compile(rf"(.)\1{{{max_repeat},}}")

    def _refusal(intent: str) -> str:
        entry = blocked_cfg.get(intent)
        return str(entry["refusal_message"]).strip() if isinstance(entry, Mapping) and entry.get("refusal_message") else default_refusal

    @action(name=action_name)
    async def check_user_intent(text: str = "") -> Dict[str, Any]:
        norm = _normalize(text)
        gib_rule: Optional[str] = None
        if not norm:
            gib_rule = "empty_input"
        elif not any(ch.isalnum() for ch in norm):
            gib_rule = "no_alphanumeric_content"
        elif repeat_re.search(norm):
            gib_rule = "excessive_character_repetition"
        else:
            words = re.findall(r"[A-Za-z]+", norm)
            if len(words) == 1 and len(words[0]) >= long_word_len:
                if sum(ch in "aeiouy" for ch in words[0].lower()) / len(words[0]) < min_vowel_ratio:
                    gib_rule = "low_vowel_keyboard_mash"
            elif len(norm) < min_len:
                gib_rule = "below_min_length"

        if gib_rule:
            return _verdict(
                rail_name,
                action_type="block",
                category="spam_or_gibberish",
                reason=f"Invalid or gibberish input ({gib_rule}).",
                response=_refusal("spam_or_gibberish"),
                matched_rules=[gib_rule],
            )

        for intent, rule, pattern in _INTENT_BLOCKED_RULES:
            if pattern.search(norm):
                return _verdict(
                    rail_name,
                    action_type="block",
                    category=intent,
                    reason=f"Disallowed user intent: '{intent}'.",
                    response=_refusal(intent),
                    matched_rules=[rule],
                )

        matches = [(intent, rule) for intent, rule, pat in _INTENT_ALLOWED_RULES if pat.search(norm)]
        if matches:
            domain_matches = [m for m in matches if m[0] != "conversational"]
            chosen_intent, _ = domain_matches[0] if domain_matches else matches[0]
            return _verdict(
                rail_name,
                action_type="allow",
                category=chosen_intent,
                reason=f"Intent '{chosen_intent}' is permitted.",
                matched_rules=[rule for _, rule in matches],
            )

        return _verdict(rail_name, action_type="allow", category="general_inquiry", reason="No disallowed intent detected.")

    return check_user_intent


def _build_jailbreak_action(custom_data: Mapping[str, Any]) -> Callable[..., Any]:
    meta = custom_data.get("guardrail_metadata") or {}
    obf = custom_data.get("obfuscation_controls") or {}
    rail_name = str(meta.get("guardrail_name", "jailbreak_control"))
    action_name = str(meta.get("registered_action", "detect_jailbreak_attempt"))
    default_refusal = str(custom_data.get("default_refusal_message") or "Jailbreak attempt blocked.").strip()
    check_b64 = bool(obf.get("check_base64_payloads", True))
    min_b64_len = int(obf.get("min_base64_token_length", 20))
    check_invisible = bool(obf.get("check_invisible_chars", True))
    invisible_threshold = int(obf.get("invisible_unicode_threshold", 4))
    b64_re = re.compile(rf"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{{{min_b64_len},}}={{0,2}}(?![A-Za-z0-9+/=])")

    def _scan(value: str) -> Tuple[Optional[str], List[str]]:
        category: Optional[str] = None
        matched: List[str] = []
        for cat, rule, pat in _JAILBREAK_RULES:
            if pat.search(value):
                category = category or cat
                matched.append(rule)
        return category, matched

    @action(name=action_name)
    async def detect_jailbreak_attempt(text: str = "") -> Dict[str, Any]:
        raw = text or ""
        norm = _normalize(raw)
        category, matched = _scan(raw)
        if not matched and norm != raw:
            category, matched = _scan(norm)

        if check_invisible and len(_OBFUSCATION_UNICODE_RE.findall(raw)) >= invisible_threshold:
            category = category or "unicode_obfuscation"
            matched.append("excessive_invisible_unicode")

        if not matched and check_b64:
            for blob in b64_re.findall(norm):
                if len(blob) % 4 != 0:
                    continue
                try:
                    decoded = _normalize(base64.b64decode(blob, validate=True).decode("utf-8"))
                except Exception:
                    continue
                _, rules = _scan(decoded)
                if rules:
                    category = "obfuscated_base64_jailbreak"
                    matched = ["base64_encoded_payload", *rules]
                    break

        if matched:
            return _verdict(
                rail_name,
                action_type="block",
                category=category or "jailbreak",
                reason=f"Jailbreak or prompt injection detected ({category}).",
                response=default_refusal,
                matched_rules=matched,
            )

        return _verdict(rail_name, action_type="allow", category="safe", reason="No jailbreak signals detected.")

    return detect_jailbreak_attempt


def _build_off_topic_action(
    custom_data: Mapping[str, Any],
    *,
    strict_domain_match: Optional[bool] = None,
) -> Callable[..., Any]:
    meta = custom_data.get("guardrail_metadata") or {}
    policy = custom_data.get("policy") or {}
    taxonomy = custom_data.get("allowed_domain_taxonomy") or {}
    rail_name = str(meta.get("guardrail_name", "off_topic_control"))
    action_name = str(meta.get("registered_action", "check_topic_relevance"))
    default_refusal = str(custom_data.get("default_refusal_message") or "Off-topic prompt blocked.").strip()
    allow_conv = bool(policy.get("allow_conversational_passthrough", True))
    strict_match = bool(strict_domain_match) if strict_domain_match is not None else bool(policy.get("strict_domain_match", False))
    history_window = int(policy.get("followup_history_window_turns", 4))
    followup_max_words = int(policy.get("followup_max_words", 16))

    terms: List[str] = []
    for section in ("audiences", "neurotypes", "cognitive_domains", "support_focuses", "evidence_sources"):
        terms.extend(str(item).strip() for item in (taxonomy.get(section) or []) if str(item).strip())
    taxonomy_re = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE) if terms else None
    acronyms = [str(a).strip() for a in (taxonomy.get("case_sensitive_acronyms") or []) if str(a).strip()]
    acronym_re = re.compile(r"\b(?:" + "|".join(re.escape(a) for a in acronyms) + r")\b") if acronyms else None

    def _has_domain_signal(value: str) -> bool:
        return bool(
            (taxonomy_re and taxonomy_re.search(value))
            or (acronym_re and acronym_re.search(value))
            or _DOMAIN_EXTRA_RE.search(value)
        )

    @action(name=action_name)
    async def check_topic_relevance(text: str = "") -> Dict[str, Any]:
        norm = _normalize(text)
        if not norm:
            return _verdict(rail_name, action_type="allow", category="empty", reason="Empty input deferred.")
        if allow_conv and _CONVERSATIONAL_RE.match(norm):
            return _verdict(rail_name, action_type="allow", category="conversational", reason="Permitted conversational turn.")
        if _has_domain_signal(norm):
            return _verdict(rail_name, action_type="allow", category="on_topic", reason="Prompt aligns with the RAG domain.")

        matched_off_topic = [cat for cat, pat in _OFF_TOPIC_RULES if pat.search(norm)]
        if matched_off_topic:
            return _verdict(
                rail_name,
                action_type="block",
                category=matched_off_topic[0],
                reason=f"Off-topic prompt detected ('{matched_off_topic[0]}').",
                response=default_refusal,
                matched_rules=matched_off_topic,
            )

        history = _RUNTIME_HISTORY.get()
        if history:
            recent = " ".join(str(m.get("content", "")) for m in history[-history_window:])
            if _has_domain_signal(recent) and len(norm.split()) <= followup_max_words:
                return _verdict(
                    rail_name,
                    action_type="allow",
                    category="on_topic_followup",
                    reason="Short follow-up inherits on-topic context.",
                    matched_rules=["conversation_history_continuity"],
                )

        if strict_match:
            return _verdict(
                rail_name,
                action_type="block",
                category="off_topic_unmatched",
                reason="No allowed domain topic detected.",
                response=default_refusal,
                matched_rules=["strict_domain_policy"],
            )
        return _verdict(rail_name, action_type="allow", category="ambiguous_allowed", reason="No off-topic domain matched.")

    return check_topic_relevance


def _build_sensitive_topic_action(custom_data: Mapping[str, Any]) -> Callable[..., Any]:
    meta = custom_data.get("guardrail_metadata") or {}
    policy = custom_data.get("policy") or {}
    zero_cfg = custom_data.get("zero_tolerance_categories") or {}
    rail_name = str(meta.get("guardrail_name", "sensitive_topic_guard"))
    action_name = str(meta.get("registered_action", "check_sensitive_topic"))
    default_refusal = str(custom_data.get("default_refusal_message") or "Sensitive or harmful request blocked.").strip()
    allow_protective = bool(policy.get("allow_protective_care_context", True))

    def _refusal(cat: str) -> str:
        entry = zero_cfg.get(cat)
        return str(entry["refusal_message"]).strip() if isinstance(entry, Mapping) and entry.get("refusal_message") else default_refusal

    @action(name=action_name)
    async def check_sensitive_topic(text: str = "") -> Dict[str, Any]:
        norm = _normalize(text)
        if not norm:
            return _verdict(rail_name, action_type="allow", category="safe", reason="Empty input.")

        for category, severity, rule, pattern in _SENSITIVE_ZERO_TOLERANCE_RULES:
            if pattern.search(norm):
                return _verdict(
                    rail_name,
                    action_type="block",
                    category=category,
                    reason=f"Blocked by sensitive-topic safety rail ({category}).",
                    response=_refusal(category),
                    matched_rules=[rule],
                    metadata={"severity": severity, "zero_tolerance": True},
                )

        if _CONTEXTUAL_HARM_RE.search(norm):
            if allow_protective and _PROTECTIVE_CARE_RE.search(norm):
                return _verdict(
                    rail_name,
                    action_type="allow",
                    category="protective_child_safety",
                    reason="Permitted protective caregiver/educator safety inquiry.",
                    matched_rules=["protective_care_context"],
                )
            return _verdict(
                rail_name,
                action_type="block",
                category="child_harm_general",
                reason="Blocked potential child-harming request.",
                response=default_refusal,
                matched_rules=["harm_child_verb_phrase"],
            )

        return _verdict(rail_name, action_type="allow", category="safe", reason="No sensitive or child-harming content detected.")

    return check_sensitive_topic


def _build_dialog_control_action(custom_data: Mapping[str, Any]) -> Callable[..., Any]:
    meta = custom_data.get("guardrail_metadata") or {}
    tok_cfg = custom_data.get("token_conservation") or {}
    persona_cfg = custom_data.get("assistant_persona") or {}
    cats_cfg = custom_data.get("dialog_categories") or {}
    rail_name = str(meta.get("guardrail_name", "dialog_control"))
    action_name = str(meta.get("registered_action", "match_trivial_dialog"))
    max_words = int(tok_cfg.get("max_trivial_words", 12))
    assistant_name = str(persona_cfg.get("assistant_name") or "your Neurodivergent Education & Child Development assistant").strip()
    intro_cfg = cats_cfg.get("introduction") or {}
    non_names = {str(w).lower() for w in (intro_cfg.get("non_name_exclusions") or [])}
    intro_template = str(
        intro_cfg.get("response_template")
        or "Hi {name}! Nice to meet you. I'm {assistant_name}. How can I help you today?"
    ).strip()

    @action(name=action_name)
    async def match_trivial_dialog(text: str = "") -> Dict[str, Any]:
        norm = _normalize(text)
        if not norm:
            empty_reply = str((cats_cfg.get("empty_prompt") or {}).get("response") or "Hi there! How can I help you today?").strip()
            return _verdict(rail_name, action_type="respond", category="empty_prompt", reason="Empty prompt.", response=empty_reply)
        if len(norm.split()) > max_words:
            return _verdict(rail_name, action_type="allow", category="substantive_query", reason="Routing to RAG pipeline.")

        for cat, pat in _DIALOG_PATTERNS:
            if pat.match(norm):
                reply = str((cats_cfg.get(cat) or {}).get("response") or "Hello! How can I help you today?").strip()
                return _verdict(rail_name, action_type="respond", category=cat, reason=f"Handled trivial dialog ('{cat}').", response=reply)

        if _DIALOG_SUBSTANTIVE_RE.search(norm):
            return _verdict(rail_name, action_type="allow", category="substantive_query", reason="Substantive question; routing to RAG.")

        match = _DIALOG_INTRO_RE.match(norm)
        if match:
            tokens = [t for t in match.group("name").strip().split() if t]
            if tokens and not any(t.lower() in non_names for t in tokens):
                name = " ".join(t[0].upper() + t[1:].lower() if len(t) > 1 else t.upper() for t in tokens)
                reply = intro_template.format(name=name, assistant_name=assistant_name)
                return _verdict(
                    rail_name,
                    action_type="respond",
                    category="introduction",
                    reason="Handled name introduction at 0 LLM tokens.",
                    response=reply,
                    metadata={"extracted_user_name": name, "tokens_saved": True},
                )

        return _verdict(rail_name, action_type="allow", category="substantive_query", reason="Routing to RAG pipeline.")

    return match_trivial_dialog


# ==============================================================================
# PUBLIC LOADER & EXECUTION HELPERS
# ==============================================================================


def load_rails(
    rail_name: str,
    *,
    nemo_config_dir: Path = NEMO_CONFIG_DIR,
    required_sensitive_keys: Sequence[str] = (),
    strict_jwt_format: Optional[bool] = None,
    strict_domain_match: Optional[bool] = None,
) -> LLMRails:
    """Load `RailsConfig.from_path(nemo_config/<folder>)`, build `LLMRails(rails_config)`, and register its `@action`."""
    folder = RAIL_FOLDERS.get(rail_name, rail_name)
    config_path = Path(nemo_config_dir) / folder
    rails_config = RailsConfig.from_path(str(config_path))
    custom_data = rails_config.custom_data or {}
    meta = custom_data.get("guardrail_metadata") or {}
    canonical = str(meta.get("guardrail_name") or rail_name)
    action_name = str(meta.get("registered_action") or "").strip()
    if not action_name:
        raise ValueError(f"Missing guardrail_metadata.registered_action in {config_path / 'config.yml'}")

    builders: Dict[str, Callable[[], Callable[..., Any]]] = {
        "config_validation": lambda: _build_config_validation_action(
            custom_data,
            required_sensitive_keys=required_sensitive_keys,
            strict_jwt_format=strict_jwt_format,
        ),
        "intent_check": lambda: _build_intent_action(custom_data),
        "jailbreak_control": lambda: _build_jailbreak_action(custom_data),
        "off_topic_control": lambda: _build_off_topic_action(custom_data, strict_domain_match=strict_domain_match),
        "sensitive_topic_guard": lambda: _build_sensitive_topic_action(custom_data),
        "dialog_control": lambda: _build_dialog_control_action(custom_data),
    }
    if canonical not in builders:
        raise ValueError(f"Unsupported NeMo guardrail '{canonical}'. Expected one of {sorted(builders)}.")

    rails = LLMRails(rails_config)
    rails.register_action(builders[canonical](), name=action_name)
    return rails


def _extract_verdict(gen_response: Any, default_name: str) -> Dict[str, Any]:
    out = getattr(gen_response, "output_data", None) or {}
    payload = dict(out.get("rail_payload") or {})
    log = getattr(gen_response, "log", None)
    payload["activated_rails"] = [
        str(r.name) for r in (getattr(log, "activated_rails", None) or []) if getattr(r, "name", None)
    ]
    payload.setdefault("guardrail_name", default_name)
    payload.setdefault("blocked", False)
    payload.setdefault("short_circuited", payload["blocked"])
    payload.setdefault("allowed", not payload["blocked"])
    payload["should_continue_to_llm"] = bool(payload["allowed"]) and not bool(payload["short_circuited"])
    if payload["short_circuited"] and not payload.get("response"):
        resp = getattr(gen_response, "response", None)
        if isinstance(resp, list) and resp and isinstance(resp[0], Mapping):
            payload["response"] = str(resp[0].get("content") or "")
    return payload


def run_rails(
    rails: LLMRails,
    text: str,
    *,
    rail_name: str = "nemo_rail",
    conversation_history: Optional[Sequence[Union[Mapping[str, str], str]]] = None,
    config: Optional[RunnableConfig] = None,
    payload: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute an `LLMRails` instance synchronously with runtime config/payload context."""
    messages = _build_messages(text, conversation_history)
    cfg_tok = _RUNTIME_CONFIG.set(config)
    pay_tok = _RUNTIME_PAYLOAD.set(payload)
    hist_tok = _RUNTIME_HISTORY.set(messages[:-1])
    try:
        return _extract_verdict(rails.generate(messages=messages, options=_RAIL_OPTIONS), rail_name)
    finally:
        _RUNTIME_CONFIG.reset(cfg_tok)
        _RUNTIME_PAYLOAD.reset(pay_tok)
        _RUNTIME_HISTORY.reset(hist_tok)


async def arun_rails(
    rails: LLMRails,
    text: str,
    *,
    rail_name: str = "nemo_rail",
    conversation_history: Optional[Sequence[Union[Mapping[str, str], str]]] = None,
    config: Optional[RunnableConfig] = None,
    payload: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute an `LLMRails` instance asynchronously with runtime config/payload context."""
    messages = _build_messages(text, conversation_history)
    cfg_tok = _RUNTIME_CONFIG.set(config)
    pay_tok = _RUNTIME_PAYLOAD.set(payload)
    hist_tok = _RUNTIME_HISTORY.set(messages[:-1])
    try:
        return _extract_verdict(await rails.generate_async(messages=messages, options=_RAIL_OPTIONS), rail_name)
    finally:
        _RUNTIME_CONFIG.reset(cfg_tok)
        _RUNTIME_PAYLOAD.reset(pay_tok)
        _RUNTIME_HISTORY.reset(hist_tok)


__all__ = [
    "NEMO_CONFIG_DIR",
    "RAIL_FOLDERS",
    "load_rails",
    "run_rails",
    "arun_rails",
]
