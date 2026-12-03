"""Deterministic business tool layer for NepVoice Brain.

Rule (docs/SPEC.md): the LLM never invents prices, dates, or availability.
Every fact the caller hears comes from a tool result, and every tool result
carries `entities` - the exact protected spans (price strings, dates, names)
that the filler policy must never interrupt and the speech layer must read
verbatim. Tools here are stubs backed by a small in-repo catalogue; a real
deployment swaps the catalogue source, not the interface.
"""
from __future__ import annotations
from dataclasses import dataclass, field

CATALOGUE = {
    "website":     {"name_ne": "वेबसाइट विकास", "name_en": "Website development",
                    "price_npr": 15000, "unit_ne": "देखि", "available": True},
    "mobile_app":  {"name_ne": "मोबाइल एप", "name_en": "Mobile app development",
                    "price_npr": 50000, "unit_ne": "देखि", "available": True},
    "online_store": {"name_ne": "अनलाइन स्टोर", "name_en": "Online store / ecommerce",
                     "price_npr": 25000, "unit_ne": "देखि", "available": True},
    "ai_chatbot":  {"name_ne": "एआई च्याटबट", "name_en": "AI chatbot",
                    "price_npr": 20000, "unit_ne": "देखि", "available": True},
}

def fmt_npr(n: int) -> str:
    """Format a price in Nepali digits with Indian-style grouping: १५,०००."""
    s = str(n)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:]); head = head[:-2]
        if head: parts.insert(0, head)
        s = ",".join(parts + [tail])
    dev = str.maketrans("0123456789,", "०१२३४५६७८९,")
    return "रु. " + s.translate(dev)

@dataclass
class ToolResult:
    ok: bool
    data: dict = field(default_factory=dict)
    entities: list[str] = field(default_factory=list)   # protected spans, verbatim
    spoken_ne: str = ""                                  # deterministic spoken rendering
    spoken_en: str = ""

def get_price(service: str) -> ToolResult:
    item = CATALOGUE.get(service)
    if item is None:
        return ToolResult(False, spoken_ne="त्यो सेवा हाम्रो सूचीमा छैन।",
                          spoken_en="That service is not in our list.")
    price = fmt_npr(item["price_npr"])
    return ToolResult(
        True,
        data={"service": service, "price_npr": item["price_npr"]},
        entities=[price],
        spoken_ne=f"{item['name_ne']}को मूल्य {price} {item['unit_ne']} हो।",
        spoken_en=f"{item['name_en']} starts at {price}.",
    )

def check_availability(service: str) -> ToolResult:
    item = CATALOGUE.get(service)
    if item is None:
        return ToolResult(False, spoken_ne="त्यो सेवा हाम्रो सूचीमा छैन।",
                          spoken_en="That service is not in our list.")
    return ToolResult(
        True,
        data={"service": service, "available": item["available"]},
        spoken_ne="हो, यो सेवा अहिले उपलब्ध छ।" if item["available"] else "माफ गर्नुहोस्, यो सेवा अहिले उपलब्ध छैन।",
        spoken_en="Yes, that service is available now." if item["available"] else "Sorry, that service is not available right now.",
    )

def list_services() -> ToolResult:
    names_ne = ", ".join(v["name_ne"] for v in CATALOGUE.values())
    names_en = ", ".join(v["name_en"] for v in CATALOGUE.values())
    return ToolResult(True, data={"services": list(CATALOGUE)},
                      spoken_ne=f"हामीले दिने सेवाहरू: {names_ne}।",
                      spoken_en=f"Our services are: {names_en}.")

TOOLS = {"get_price": get_price, "check_availability": check_availability,
         "list_services": list_services}

def run_tool(name: str, **kwargs) -> ToolResult:
    fn = TOOLS.get(name)
    if fn is None:
        return ToolResult(False, spoken_ne="माफ गर्नुहोस्, त्यो जानकारी दिन सकिनँ।",
                          spoken_en="Sorry, I could not get that information.")
    return fn(**kwargs)
