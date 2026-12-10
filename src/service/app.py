"""HTTP layer for the NepVoice service (standard library only).

One call at a time: a single lock serialises the model stages, which matches
the production target (one simultaneous phone call on 2 vCPU). The server is
resident - backends load once at startup and stay loaded.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .audio import ASR_RATE, TTS_RATE, float_to_pcm16, pcm16_to_float
from .brain import Responder
from .config import Config


class Service:
    """Holds the resident backends. Each backend may be None (unavailable);
    /health reports which, and the affected stage returns 503."""

    def __init__(self, asr=None, responder=None, tts=None):
        self.asr = asr
        self.responder = responder or Responder()
        self.tts = tts
        self.lock = threading.Lock()
        self.status = {
            'asr': asr is not None,
            'asr_lm': bool(getattr(asr, 'lm', None)),
            'brain_llm': bool(getattr(self.responder, 'llama_url', None)),
            'tts': tts is not None,
        }

    @classmethod
    def from_config(cls, cfg: Config) -> 'Service':
        asr = tts = None
        errors = {}
        if cfg.asr_onnx:
            try:
                from .asr import OnnxASR
                asr = OnnxASR(cfg.asr_onnx, cfg.vocab, threads=cfg.asr_threads,
                              lm_path=cfg.lm_arpa, alpha=cfg.asr_alpha, beta=cfg.asr_beta)
            except Exception as e:
                errors['asr'] = str(e)
        if cfg.tts_dir:
            try:
                from .tts import PawpTTS
                tts = PawpTTS(cfg.tts_dir, threads=cfg.asr_threads, pawp_src=cfg.pawp_src)
            except Exception as e:
                errors['tts'] = str(e)
        svc = cls(asr=asr, responder=Responder(llama_url=cfg.llama_url or None), tts=tts)
        svc.status['errors'] = errors
        return svc


def make_handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):  # keep stdout clean
            pass

        def _send(self, code, body: bytes, ctype='application/json'):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode('utf-8'))

        def _body(self) -> bytes:
            n = int(self.headers.get('Content-Length') or 0)
            return self.rfile.read(n) if n else b''

        def do_GET(self):
            if self.path == '/health':
                self._json(200, {'ok': True, 'backends': service.status})
            else:
                self._json(404, {'error': 'not found'})

        def do_POST(self):
            try:
                if self.path == '/transcribe':
                    return self._transcribe()
                if self.path == '/respond':
                    return self._respond()
                if self.path == '/synthesize':
                    return self._synthesize()
                return self._json(404, {'error': 'not found'})
            except Exception as e:  # never leak a stack trace to the caller
                return self._json(500, {'error': f'{type(e).__name__}: {e}'})

        def _transcribe(self):
            if service.asr is None:
                return self._json(503, {'error': 'ASR backend unavailable'})
            raw = self._body()
            with service.lock:
                text = service.asr.transcribe(pcm16_to_float(raw), ASR_RATE)
            return self._json(200, {'text': text})

        def _respond(self):
            try:
                req = json.loads(self._body().decode('utf-8') or '{}')
            except Exception:
                return self._json(400, {'error': 'invalid JSON'})
            text = str(req.get('text', ''))
            kb = str((req.get('context') or {}).get('kbContext', ''))
            with service.lock:
                reply = service.responder.respond(text, kb)
            return self._json(200, {'text': reply})

        def _synthesize(self):
            if service.tts is None:
                return self._json(503, {'error': 'TTS backend unavailable'})
            try:
                req = json.loads(self._body().decode('utf-8') or '{}')
            except Exception:
                return self._json(400, {'error': 'invalid JSON'})
            with service.lock:
                wav = service.tts.synthesize(str(req.get('text', '')))
            return self._send(200, float_to_pcm16(wav), 'audio/L16;rate=24000')

    return Handler


def serve(cfg: Config | None = None):
    cfg = cfg or Config.from_env()
    service = Service.from_config(cfg)
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(service))
    print(f'NepVoice service on http://{cfg.host}:{cfg.port} backends={service.status}')
    httpd.serve_forever()


if __name__ == '__main__':
    serve()
