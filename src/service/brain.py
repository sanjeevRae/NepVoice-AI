"""Brain backend for /respond.

Grounding rule (Open-Call contract, matches the NepVoice Brain design): the
reply may use ONLY the kbContext Open-Call passes in. Two paths:
- LLM path: a local llama.cpp server (Qwen3-0.6B) with a system prompt that
  enforces kbContext-only, 1-2 sentence replies.
- Fallback (no LLM server configured/reachable): extractive - returns the
  kbContext sentence with the best keyword overlap with the question, or a
  fixed handoff line when nothing matches. It never invents content.
Replies then pass the filler policy (src/voice/filler_policy.py) with the
policy's protected-span safety net, so numbers/prices are never decorated.
"""
import json
import re
import urllib.request

HANDOFF = 'Let me connect you with the team for that.'

SYSTEM = (
    'You are the voice of a business on a phone call. Answer ONLY from the '
    'information inside <context>. If the answer is not in the context, say '
    'you will connect them with the team. Reply in 1-2 short sentences, in '
    'the language of the customer. No lists, no formatting.'
)


def _strip_think(out: str) -> str:
    """Qwen3 emits reasoning text (sometimes without the opening tag) before
    the answer. Only the text after the last </think> is the reply; if the
    output was cut off mid-reasoning there is no usable reply."""
    if '</think>' in out:
        return out.rsplit('</think>', 1)[-1].strip()
    if '<think>' in out:
        return ''
    return out


def _sentences(text: str):
    parts = re.split(r'(?<=[.!?।])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]


def _words(text: str):
    return {w for w in re.findall(r'[^\s।,.!?;:\'\"()\-]+', text.lower()) if len(w) > 2}


class Responder:
    def __init__(self, llama_url: str | None = None, filler_state=None):
        self.llama_url = llama_url.rstrip('/') if llama_url else None
        self._filler_state = filler_state

    def respond(self, text: str, kb_context: str) -> str:
        kb = (kb_context or '').strip()
        if not kb:
            return HANDOFF
        reply = self._llm(text, kb) if self.llama_url else None
        if reply is None:
            reply = self._extractive(text, kb)
        return self._humanise(reply)

    def _llm(self, text: str, kb: str):
        body = {
            'messages': [
                {'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': f'<context>\n{kb}\n</context>\n\nCustomer: {text}'},
            ],
            'temperature': 0.2, 'max_tokens': 120,
        }
        req = urllib.request.Request(
            self.llama_url + '/v1/chat/completions',
            data=json.dumps(body).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode('utf-8'))
            out = data['choices'][0]['message']['content'].strip()
            return _strip_think(out) or None
        except Exception:
            return None

    def _extractive(self, text: str, kb: str) -> str:
        q = _words(text)
        best, best_score = None, 0
        for s in _sentences(kb):
            score = len(q & _words(s))
            if score > best_score:
                best, best_score = s, score
        return best if best is not None else HANDOFF

    def _humanise(self, reply: str) -> str:
        # Fillers are optional decoration governed by the policy engine
        # (protected spans, cooldowns, ceilings). Any failure, or a policy
        # refusal, keeps the plain reply. Clip-form decisions are left to
        # the audio layer later; only TTS-text fillers are inlined here.
        try:
            from ..voice.filler_policy import FillerPolicy
            if self._filler_state is None:
                self._filler_state = FillerPolicy()
            lang = 'ne' if any('\u0900' <= ch <= '\u097f' for ch in reply) else 'en'
            d = self._filler_state.decide(kind='transition', reply_text=reply, lang=lang)
            if d.allowed and d.form == 'tts' and d.text:
                return f'{d.text} ... {reply}'
            self._filler_state.note_turn_without_filler()
            return reply
        except Exception:
            return reply
