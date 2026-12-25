"""Service contract tests with stub backends (no model files needed).

Run: python3 -m pytest tests/test_service.py -q   (or plain unittest)
"""
import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

from src.service.app import Service, make_handler
from src.service.audio import float_to_pcm16, pcm16_to_float
from src.service.brain import HANDOFF, Responder


class StubASR:
    modes = ['english', 'formal', 'mixed', 'normal']

    def transcribe(self, wav, rate, mode=None):
        assert rate == 16000
        return mode or 'नमस्ते'


class StubTTS:
    def synthesize(self, text):
        return np.zeros(2400, dtype=np.float32)  # 0.1 s of silence at 24 kHz


class TestAudio(unittest.TestCase):
    def test_pcm_roundtrip(self):
        w = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        back = pcm16_to_float(float_to_pcm16(w))
        self.assertTrue(np.allclose(w, back, atol=1e-3))


class TestBrainGrounding(unittest.TestCase):
    def test_no_context_is_handoff(self):
        self.assertEqual(Responder().respond('price?', ''), HANDOFF)

    def test_extractive_uses_only_kb(self):
        kb = 'Our website package costs Rs 15,000. Delivery takes two weeks.'
        out = Responder().respond('what is the price of a website?', kb)
        self.assertIn('15,000', out)

    def test_no_match_is_handoff(self):
        kb = 'We are open Sunday to Friday.'
        self.assertEqual(Responder().respond('do you sell motorbikes?', kb), HANDOFF)


class TestHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        svc = Service(asr=StubASR(), responder=Responder(), tts=StubTTS())
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(svc))
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def _req(self, method, path, body=b'', ctype='application/octet-stream'):
        r = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}',
                                   data=body if method == 'POST' else None,
                                   method=method, headers={'Content-Type': ctype})
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_health(self):
        code, body = self._req('GET', '/health')
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)['ok'])

    def test_transcribe(self):
        code, body = self._req('POST', '/transcribe', float_to_pcm16(np.zeros(1600, dtype=np.float32)))
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)['text'], 'नमस्ते')

    def test_transcribe_mode(self):
        code, body = self._req('POST', '/transcribe?mode=mixed',
                               float_to_pcm16(np.zeros(1600, dtype=np.float32)))
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)['text'], 'mixed')

    def test_transcribe_bad_mode(self):
        code, body = self._req('POST', '/transcribe?mode=hindi',
                               float_to_pcm16(np.zeros(1600, dtype=np.float32)))
        self.assertEqual(code, 400)
        self.assertIn('unknown mode', json.loads(body)['error'])

    def test_respond(self):
        payload = json.dumps({'text': 'price?', 'context': {'kbContext': 'The price is Rs 15,000.'}}).encode()
        code, body = self._req('POST', '/respond', payload, 'application/json')
        self.assertEqual(code, 200)
        self.assertIn('15,000', json.loads(body)['text'])

    def test_synthesize(self):
        payload = json.dumps({'text': 'hello'}).encode()
        code, body = self._req('POST', '/synthesize', payload, 'application/json')
        self.assertEqual(code, 200)
        self.assertEqual(len(body), 4800)  # 2400 samples x 2 bytes


if __name__ == '__main__':
    unittest.main()


class ThinkStripTests(unittest.TestCase):
    def test_strips_reasoning(self):
        from src.service.brain import _strip_think
        self.assertEqual(_strip_think('reasoning </think>\n\nजवाफ।'), 'जवाफ।')
        self.assertEqual(_strip_think('<think>all of it'), '')
        self.assertEqual(_strip_think('plain answer'), 'plain answer')


class TestLMRouting(unittest.TestCase):
    def test_adopted_routes_both_lms(self):
        from src.service.config import resolve_route
        both = {'old', 'lm_v3'}
        self.assertEqual(resolve_route('normal', both), ('old', 0.9, 1.0))
        self.assertEqual(resolve_route('formal', both), ('lm_v3', 0.75, 1.0))
        self.assertEqual(resolve_route('mixed', both), ('lm_v3', 0.75, 1.0))
        self.assertEqual(resolve_route('english', both), ('old', 0.6, 1.0))

    def test_single_lm_falls_back_to_legacy(self):
        from src.service.config import resolve_route
        # mixed needs lm_v3; with only old LM loaded use legacy a/b, not 0.75/1.0
        self.assertEqual(resolve_route('mixed', {'old'}), ('old', 0.6, 1.5))
        self.assertEqual(resolve_route('normal', {'lm_v3'}), ('lm_v3', 0.6, 1.5))

    def test_no_lm_is_greedy_and_bad_mode_raises(self):
        from src.service.config import resolve_route
        self.assertIsNone(resolve_route('normal', set()))
        with self.assertRaises(ValueError):
            resolve_route('hindi', {'old'})

    def test_config_env_mode_and_lm_v3(self):
        import os
        from unittest import mock
        from src.service.config import Config
        env = {'NEPVOICE_LM_V3_ARPA': '/x/lm_v3.arpa', 'NEPVOICE_ASR_MODE': 'mixed'}
        with mock.patch.dict(os.environ, env, clear=False):
            cfg = Config.from_env()
        self.assertEqual(cfg.lm_v3_arpa, '/x/lm_v3.arpa')
        self.assertEqual(cfg.asr_mode, 'mixed')
        with mock.patch.dict(os.environ, {'NEPVOICE_ASR_MODE': 'hindi'}, clear=False):
            with self.assertRaises(ValueError):
                Config.from_env()
