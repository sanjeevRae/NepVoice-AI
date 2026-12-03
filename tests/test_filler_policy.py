import sys
sys.path.insert(0, 'src')
from voice.filler_policy import FillerPolicy, has_protected_span

LONG_NE = "तपाईंले रोज्नु भएको प्याकेजमा वेबसाइट र मोबाइल एप दुवै समावेश छ अनि सपोर्ट पनि एक वर्ष सम्म पाउनुहुन्छ"

def test_protected_price_blocks():
    p = FillerPolicy(tts_tested={"हम्म"})
    d = p.decide(kind="think", reply_text="यो प्याकेजको मूल्य रु. १५,००० पर्छ अनि अफर पनि छ", lang="ne", now=1000.0)
    assert not d.allowed and "protected" in d.reason

def test_entity_blocks_even_without_digits():
    p = FillerPolicy(tts_tested={"हम्म"})
    d = p.decide(kind="think", reply_text="तपाईंको बुकिङ भोलि बिहान दश बजे पक्का भयो है", lang="ne",
                 entities=["भोलि बिहान दश बजे"], now=1000.0)
    assert not d.allowed

def test_confirmation_never():
    p = FillerPolicy(tts_tested={"हम्म"})
    d = p.decide(kind="think", reply_text=LONG_NE, lang="ne", is_confirmation=True, now=1000.0)
    assert not d.allowed

def test_allowed_then_cooldown_and_turn_gap():
    p = FillerPolicy(tts_tested={"हम्म", "अँ"})
    d = p.decide(kind="think", reply_text=LONG_NE, lang="ne", now=1000.0)
    assert d.allowed and d.form == "tts" and d.text == "हम्म"
    d2 = p.decide(kind="ack", reply_text=LONG_NE, lang="ne", now=1005.0)
    assert not d2.allowed  # cooldown
    p.note_turn_without_filler(); p.note_turn_without_filler()
    d3 = p.decide(kind="ack", reply_text=LONG_NE, lang="ne", now=1020.0)
    assert d3.allowed

def test_untested_tts_falls_back_to_clip_then_silence():
    p = FillerPolicy(tts_tested=set(), clips_available={"think"})
    d = p.decide(kind="think", reply_text=LONG_NE, lang="ne", now=1000.0)
    assert d.allowed and d.form == "clip" and d.clip == "think"
    p2 = FillerPolicy()
    d2 = p2.decide(kind="think", reply_text=LONG_NE, lang="ne", now=1000.0)
    assert not d2.allowed and "silence" in d2.reason

def test_wait_threshold():
    p = FillerPolicy(tts_tested={"अँ"})
    assert not p.decide(kind="wait", reply_text="", lang="ne", tool_wait_ms=300, now=1000.0).allowed
    assert p.decide(kind="wait", reply_text="", lang="ne", tool_wait_ms=900, now=1000.0).allowed

def test_short_turn_blocked():
    p = FillerPolicy(tts_tested={"हम्म"})
    d = p.decide(kind="think", reply_text="ठिक छ हुन्छ", lang="ne", now=1000.0)
    assert not d.allowed

def test_protected_span_regex():
    assert has_protected_span("कुल २,५०० रुपैयाँ")
    assert has_protected_span("call 9841 on it")
    assert not has_protected_span("भोलि भेटौंला है")
