"""Query routing by specification.

A transparent rule-based router: each specification has weighted regular
expression cues. The decision is one of
  * single spec   -> retrieve only from that spec,
  * several specs -> retrieve from each with a balanced budget (cross question),
  * no signal     -> no routing (search everything).
No training is involved; the cue lists are derived from the scope clauses of
the specifications themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

Cue = tuple[str, float]

CUES: dict[str, list[Cue]] = {
    # Stage 3 NAS protocol: messages, IEs, causes, timers, states, coding.
    "TS 24.501": [
        (r"\bTS\s*24\.501\b|\bstage[- ]3\b", 5),
        (r"\b5GMM\b|\b5GSM\b", 2),
        (r"\bNAS\b", 1),
        (r"\bcause\s*(?:#|value|code|number)?\s*\d+\b|\bcause values?\b|\breject cause\b", 2),
        (r"\binformation elements?\b|\bIEI?s?\b", 2),
        (r"\bT3\d{3}\b|\btimers?\b", 2),
        (r"\boctets?\b|\bcod(?:ed|ing)\b|\bbits?\b|\bmessage type\b|\bsecurity header\b", 2),
        (r"\b5GMM-[A-Z-]+\b|\b5GSM-[A-Z-]+\b|\bsubstates?\b", 2),
        (r"\babnormal cases?\b|\battempt counter\b|\bUE behaviou?r\b|\bupon receipt\b", 1),
        (
            r"\b(?:REGISTRATION|DEREGISTRATION|SERVICE|AUTHENTICATION|SECURITY MODE|IDENTITY|"
            r"CONFIGURATION UPDATE|PDU SESSION (?:ESTABLISHMENT|MODIFICATION|RELEASE|AUTHENTICATION)|"
            r"[DU]L NAS TRANSPORT|NOTIFICATION|NETWORK SLICE-SPECIFIC AUTHENTICATION)\s+"
            r"(?:REQUEST|ACCEPT|REJECT|COMPLETE|COMMAND|RESPONSE|FAILURE|RESULT)\b",
            3,
        ),
        (r"\bmessages?\b", 1),
        (r"\bN1 mode\b|\bS1 mode\b|\bmapped (?:5G NAS )?security context\b", 1),
    ],
    # Stage 2 architecture: NFs, reference points, QoS model, slicing, features.
    "TS 23.501": [
        (r"\bTS\s*23\.501\b", 5),
        (r"\barchitecture\b|\barchitectural\b", 2),
        (r"\breference points?\b|\bN(?:[2-9]|1[0-9]|2[0-9]|3[0-9]|40)\b", 2),
        (r"\bnetwork functions?\b|\bNFs?\b|\bservice[- ]based\b|\bSBA\b", 2),
        (r"\b(?:UPF|PCF|NRF|NEF|UDM|UDR|AUSF|SCP|SEPP|NWDAF|NSSF|SMSF|CHF|NSACF|BSF|UDSF|AF)\b", 2),
        (r"\bQoS (?:flows?|model|rules?|characteristics|parameters)\b|\b5QI\b|\bQFI\b|\bGBR\b|\bARP\b|\breflective QoS\b", 2),
        (r"\bslic(?:e|es|ing)\b|\bNSSAI\b|\bS-NSSAI\b", 1),
        (r"\bSSC mode\b|\buplink classifier\b|\bUL CL\b|\bbranching point\b|\bedge computing\b", 2),
        (r"\bfunctional(?:ity| description)\b|\bresponsib(?:le|ility|ilities)\b|\brole of\b", 1),
        (r"\bAMF\b|\bSMF\b", 1),
        (r"\bregistration management\b|\bconnection management\b|\bRM-[A-Z]+\b|\bCM-[A-Z]+\b", 2),
        (r"\bnetwork exposure\b|\bTSN\b|\btime sensitive\b|\binterworking with EPC\b|\bN26\b", 2),
        (r"\bhome[- ]routed\b|\blocal breakout\b|\broaming architecture\b", 2),
    ],
    # Stage 2 procedures (bonus corpus): call flows and NF service operations.
    "TS 23.502": [
        (r"\bTS\s*23\.502\b", 5),
        (r"\bcall flows?\b|\bsteps?\b|\bsequence\b|\bprocedures?\b", 1),
        (r"\b(?:Namf|Nsmf|Nudm|Npcf|Nnrf|Nausf|Nnef|Nudr|Nnssf|Nupf|Nchf)_\w+", 3),
        (r"\bservice operations?\b|\bhandover\b|\bN2 based\b|\bXn based\b", 2),
    ],
}

_COMPILED = {spec: [(re.compile(p), w) for p, w in cues] for spec, cues in CUES.items()}
DOMINANCE = 3.0  # a spec wins alone when it scores >= DOMINANCE x every other spec


@dataclass
class Route:
    specs: list[str]  # specs to search; empty = everything
    balanced: bool  # retrieve a share from each routed spec
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def label(self) -> str:
        if not self.specs:
            return "all (no routing signal)"
        return " + ".join(self.specs) + (" (balanced)" if self.balanced else "")


def route(query: str, available: list[str]) -> Route:
    scores = {
        spec: sum(w for rx, w in _COMPILED.get(spec, []) if rx.search(query)) for spec in available
    }
    positive = {s: v for s, v in scores.items() if v > 0}
    if not positive:
        return Route([], False, scores)
    best = max(positive, key=positive.get)
    others = [v for s, v in scores.items() if s != best]
    if all(positive[best] >= DOMINANCE * max(o, 1e-9) for o in others):
        return Route([best], False, scores)
    # Several specs carry signal: keep those within the dominance band of the best.
    kept = [s for s, v in sorted(positive.items(), key=lambda kv: -kv[1]) if v * DOMINANCE > positive[best]]
    return Route(kept, len(kept) > 1, scores)
