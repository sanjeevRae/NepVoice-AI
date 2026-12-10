"""Swar (F5-TTS) CPU feasibility benchmark.

Question: can the Sarita cloning model speak live on a no-GPU box?
Runs the author's clone.py synthesis path (podvoices_ema, chars mode) on
2 CPU threads and reports wall-clock RTF for one Nepali greeting line.

Usage: python3 benchmarks/swar_cpu_bench.py [nfe_step]
Assets expected under assets/swar/ (HF Aarjan/swar snapshot: app/,
podvoices_ema.pt, vocab.txt) plus assets/swar/ref_text.txt (the MMS
transcript of voice-samples/sarita-ref-25s.wav, from NB24).
"""
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '2')
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets', 'swar')
sys.path.insert(0, os.path.join(BASE, 'app'))

import torch  # noqa: E402

torch.set_num_threads(2)

from f5_tts.api import F5TTS  # noqa: E402
import soundfile as sf  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(BASE))
REF = os.path.join(ROOT, 'voice-samples', 'sarita-ref-25s.wav')
ref_text = open(os.path.join(BASE, 'ref_text.txt'), encoding='utf-8').read().strip()
print('ref_text chars:', len(ref_text))

t0 = time.time()
tts = F5TTS(model='F5TTS_Base', ckpt_file=os.path.join(BASE, 'podvoices_ema.pt'),
            vocab_file=os.path.join(BASE, 'vocab.txt'))
tts.ema_model.float()
print(f'model load: {time.time() - t0:.1f}s')

sys.path.insert(0, os.path.join(BASE, 'app', 'pipeline'))
os.chdir(os.path.join(BASE, 'app', 'pipeline'))
from clone import patch_f5_chunker, set_pace, speed_for, to_model_text  # noqa: E402

patch_f5_chunker()
set_pace(ref_text, REF)
gen = 'नमस्ते, तपाईंलाई कस्तो छ? म तपाईंको सहायक हुँ।'
nfe = int(sys.argv[1]) if len(sys.argv) > 1 else 32
out = f'/tmp/swar_cpu_out_{nfe}.wav'
t0 = time.time()
tts.infer(ref_file=REF, ref_text=to_model_text(ref_text, 'chars'),
          gen_text=to_model_text(gen, 'chars'), file_wave=out,
          remove_silence=True, speed=speed_for(gen), nfe_step=nfe)
dt = time.time() - t0
info = sf.info(out)
print(f'CPU BENCH nfe={nfe}: audio {info.duration:.2f}s in {dt:.1f}s wall '
      f'-> RTF {dt / info.duration:.2f} (threads=2)')
