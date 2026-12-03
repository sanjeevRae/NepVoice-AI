import sys
sys.path.insert(0, 'src')
from brain.tools import run_tool, fmt_npr

def test_price_entities_and_rendering():
    r = run_tool("get_price", service="website")
    assert r.ok and r.entities == ["रु. १५,०००"]
    assert "१५,०००" in r.spoken_ne

def test_fmt_npr_grouping():
    assert fmt_npr(15000) == "रु. १५,०००"
    assert fmt_npr(125000) == "रु. १,२५,०००"
    assert fmt_npr(500) == "रु. ५००"

def test_unknown_service_and_tool():
    assert not run_tool("get_price", service="rocket").ok
    assert not run_tool("nope").ok

def test_availability():
    r = run_tool("check_availability", service="ai_chatbot")
    assert r.ok and r.data["available"] is True
