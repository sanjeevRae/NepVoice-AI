# 53 exam route notes — V11+V13 average (candidate V14 init)

Decision (Meena, 2026-12-22): keep V11 main, train V14. First build and exam
the V11+V13 checkpoint average (`notebooks/53_average_v11v13.ipynb`).
Adopt the average as V14 init **only if** exams hold digits >= 247/300 and
real-call (NepTel) WER <= 0.7431 without losing normal Nepali WER <= 0.1566.
Otherwise V14 inits from V13 round 2 best
(`sanjeebrae/fork-of-notebook3a6411d0b2`, step 10696, CER 0.0553).

Reference scores (V11 main / V13 round 2): normal WER 0.1576 / 0.1566
(Turbo 0.1476), formal 0.3163 / 0.3163, mixed 0.4227 / 0.4186,
English 0.2179 / 0.2185, phone NE tele CER 0.0694 / 0.0665 (PASS both),
digits exact 247/300 / 246/300, NepTel canon WER 0.7431 / 0.7461.

Rules for every run below: Accelerator **None (CPU)**, Internet **ON**,
verify the signed-in account before launching, share **Viewer** to the other
two accounts of the rotation (sudeepshresth / sanjeebrae / sanjeeeeprai),
read anchors verbatim with exact-find count 1 and reload-identical.
Never attach `notebookd9c031c4b5` or `43-batch5-selflabel`.
No other models; FLEURS test and NepTel are exam-only, never training data.
sanjeebrae GPU quota was low (1h56m on 2026-12-22) — all runs here are CPU,
so any account works; save GPU accounts for V14 rounds.

The average output is referred to below as **AVG** = the committed output of
the NB53 run (slug assigned by Kaggle at creation; record it in the state
file). Its layout: `ckpt/best.pt`, `ckpt/manifest.json` (run `v11v13avg`),
`vocab.json` at output root. The averaged checkpoint carries step 0 /
epoch 0 / best_cer None, so every exam must print
`loaded step 0 epoch 0 | saved best NE CER None` — if an exam prints
step 10200 or 10696 it scored a parent, not the average; stop and fix inputs.

## (a) Average notebook — NB53

Fresh import of `notebooks/53_average_v11v13.ipynb`, unedited.
Exactly 2 inputs, nothing else checkpoint-bearing:

1. `sudeepshresth/fork-of-45-v11-train` (V11 best, step 10200, CER 0.0576)
2. `sanjeebrae/fork-of-notebook3a6411d0b2` (V13 round 2 best, step 10696, CER 0.0553)

Matching is exact output-dir name + `ckpt/best.pt`, so `fork-of-fork...`
copies never match; the notebook asserts exactly one of each, no extra
`ckpt/best.pt`, and the exact parent step/CER, and fails loudly otherwise.

Expected anchors (verbatim formats; sha/bytes filled at runtime):

```
ckpt inputs: ['/kaggle/input/notebooks/sanjeebrae/fork-of-notebook3a6411d0b2/ckpt/best.pt', ..., '/kaggle/input/notebooks/sudeepshresth/fork-of-45-v11-train/ckpt/best.pt', ...]
v11 checkpoint: /kaggle/input/notebooks/sudeepshresth/fork-of-45-v11-train/ckpt/best.pt
v13 checkpoint: /kaggle/input/notebooks/sanjeebrae/fork-of-notebook3a6411d0b2/ckpt/best.pt
v11 step 10200 epoch <e> best_cer 0.05759310696672524
v13 step 10696 epoch 1 best_cer 0.055325661810554955
averaged tensors: <n>
reload verified: run v11v13avg | step 0 | best_cer None | tensors <n>
vocab copied: /kaggle/input/notebooks/sanjeebrae/fork-of-notebook3a6411d0b2/vocab.json | vocab size 127
manifest: {'file': 'best.pt', 'run': 'v11v13avg', 'true_epoch': 0, 'step': 0, 'best_cer': None, 'sha256_16': '<16 hex>', 'bytes': <int>, 'parents': [...]}
AVERAGE DONE | run v11v13avg | parents v11+v13r2 | sha256_16 <16 hex> | bytes <int>
```

Output files: `ckpt/best.pt`, `ckpt/manifest.json`, `vocab.json`.
Record AVG slug + sha256_16 + bytes in the state file; share Viewer to the
other two accounts before starting exams.

## (b) Routing exam — NB52 copy pointed at AVG

Copy `notebooks/52_v13_routing_exam.ipynb`. Exactly 6 inputs:

1. `sudeepshresth/01-dataset-preparation-committed`
2. `sudeepshresth/06-librispeech-persistence`
3. `sanjeebrae/14-codeswitch-shard`
4. AVG (the NB53 output; only checkpoint-bearing input)
5. `sanjeebrae/notebookc7fa75ee9e` (old LM, `lm.arpa`)
6. `sanjeebrae/notebook724be40b2c` (lm_v3, `lm_v3.arpa`)

**Required edit** — NB52 hard-matches the V13 slug, so unedited it asserts
`V13 best not found`. In cell 1, replace the checkpoint block

```python
CKPT = None
for cand in sorted(Path('/kaggle/input').rglob('ckpt/best.pt')):
    if cand.parent.parent.name == 'fork-of-notebook3a6411d0b2':
        CKPT = cand; break
assert CKPT, 'V13 best not found - attach sanjeebrae/fork-of-notebook3a6411d0b2'
```

with a manifest-run match (slug-independent, cannot pick a parent):

```python
_hits = [c for c in sorted(Path('/kaggle/input').rglob('ckpt/best.pt'))
         if (c.parent / 'manifest.json').exists()
         and json.loads((c.parent / 'manifest.json').read_text()).get('run') == 'v11v13avg']
assert len(_hits) == 1, f'need exactly one v11v13avg ckpt/best.pt, got {_hits}'
CKPT = _hits[0]
```

Also update the markdown title/compare line to the average + gates above.
Nothing else changes: same sets (NE val 1000 normal, FLEURS-ne test 300
formal exam-only, CS eval 300 mixed, EN val 500), same four LM settings.

Expected anchors:

```
SHARDS: /kaggle/input/notebooks/sudeepshresth/01-dataset-preparation-committed/shards
EN_SHARDS: <under sudeepshresth/06-librispeech-persistence>
checkpoint: /kaggle/input/notebooks/<owner>/<avg-slug>/ckpt/best.pt
manifest: {'file': 'best.pt', 'run': 'v11v13avg', ...}
vocab: 127
CS_DIR: <under sanjeebrae/14-codeswitch-shard>
OLD_LM: /kaggle/input/notebooks/sanjeebrae/notebookc7fa75ee9e/lm.arpa
LM_V3: /kaggle/input/notebooks/sanjeebrae/notebook724be40b2c/lm_v3.arpa
NE val: 1000 | EN val: 500
CS eval: 300
loaded step 0 epoch 0 | saved best NE CER None
[NE greedy] CER <x.xxxx> | WER <x.xxxx>  (compare with NB11 eval for this checkpoint)
[EN greedy] CER <x.xxxx> | WER <x.xxxx>
[CS greedy] CER <x.xxxx> | WER <x.xxxx>  (held-out code-switched eval, 300 rows)
FLEURS loaded via datasets: 300        (or: FLEURS loaded via parquet fallback: 300)
[FL greedy] CER <x.xxxx> | WER <x.xxxx> (FLEURS-ne test formal, n 300)
[NE beam OLD a=0.6 b=1.5] CER <x.xxxx> | WER <x.xxxx>   ... (16 beam lines: NE/FL/CS/EN x OLD a0.6, OLD a0.9, NEW a0.9, NEW a0.6)
ROUTING normal NE: old a09 WER <x.xxxx> vs lm_v3 a09 WER <x.xxxx> vs shipped WER <x.xxxx>
ROUTING formal FL: old a09 WER <x.xxxx> vs lm_v3 a09 WER <x.xxxx> vs shipped WER <x.xxxx> vs greedy WER <x.xxxx>
ROUTING mixed CS: lm_v3 a09 WER <x.xxxx> vs old a09 WER <x.xxxx> vs shipped WER <x.xxxx>
ROUTING EN: old shipped WER <x.xxxx> vs lm_v3 a06 WER <x.xxxx>
ROUTING DONE {<json>}
```

Output: `beam_routing_results.json`. Routed verdicts: normal = old a09
(gate <= 0.1566), formal = lm_v3 a06 (hold <= 0.3163),
mixed = lm_v3 a06 (hold <= 0.4186), English = old shipped a06
(compare 0.2179 V11 / 0.2185 V13). Normal is the early kill criterion:
if old a09 WER > 0.1566 the average already fails the V14-init gate.

## (c) Phone exam — NB12

Fresh import of `notebooks/12_phone_eval.ipynb`, **unedited** (it scores the
sole manifest-bearing `ckpt/best.pt`). Exactly 3 inputs:

1. `sudeepshresth/01-dataset-preparation-committed`
2. `sudeepshresth/06-librispeech-persistence`
3. AVG (only checkpoint-bearing input)

Expected anchors:

```
checkpoint: /kaggle/input/notebooks/<owner>/<avg-slug>/ckpt/best.pt
manifest: {'file': 'best.pt', 'run': 'v11v13avg', ...}
vocab: 127
loaded step 0 epoch 0 | saved best NE CER None
[NE clean] CER <x.xxxx> | WER <x.xxxx> | pred/ref len ratio <x.xx>
[NE tele] CER <x.xxxx> | WER <x.xxxx> | pred/ref len ratio <x.xx>
[EN clean] CER <x.xxxx> | WER <x.xxxx> | pred/ref len ratio <x.xx>
[EN tele] CER <x.xxxx> | WER <x.xxxx> | pred/ref len ratio <x.xx>
GATE NE: telephone CER delta <+x.xxxx> (bar: <= +0.0500) -> PASS
GATE EN: telephone CER delta <+x.xxxx> (bar: <= +0.0500) -> PASS
PHONE-EVAL DONE {<json>}
```

Output: `phone_eval_results.json`. Compare NE tele CER vs V11 0.0694 /
V13 0.0665; both gates must PASS.

## (d) Digits exam — NB38

Fresh import of `notebooks/38_digit_eval.ipynb`, **unedited**.
Exactly 3 inputs: same list as (c) — 01, 06, AVG only checkpoint.

Expected anchors:

```
checkpoint: /kaggle/input/notebooks/<owner>/<avg-slug>/ckpt/best.pt
manifest: {'file': 'best.pt', 'run': 'v11v13avg', ...}
vocab: 127
loaded step 0 epoch 0 | saved best NE CER None
NE digit rows in full set: 451 of 7853
[NE digit] n=300 CER <x.xxxx> | WER <x.xxxx> | digit exact <n>/300 = <x.xxxx> | digit CER <x.xxxx>
[NE numword] n=200 CER <x.xxxx> | WER <x.xxxx>
[NE control] n=200 CER <x.xxxx> | WER <x.xxxx>
EN digit rows in full set: 0 of 2703
[EN digit] no rows
[EN numword] n=200 CER <x.xxxx> | WER <x.xxxx>
[EN control] n=200 CER <x.xxxx> | WER <x.xxxx>
DIGIT-EVAL DONE {<json>}
```

Output: `digit_eval_results.json`. **Gate: digit exact >= 247/300**
(V11 247, V13 246).

## (e) NepTel exam — NB39

Fresh import of `notebooks/39_neptel_eval.ipynb`, **unedited**.
Exactly 1 input: AVG only (audio fetched from Hugging Face, Internet ON).
NepTel is evaluation-only; never train on it.

Expected anchors:

```
checkpoint: /kaggle/input/notebooks/<owner>/<avg-slug>/ckpt/best.pt
manifest: {'file': 'best.pt', 'run': 'v11v13avg', ...}
vocab: 127
loaded step 0 epoch 0 | saved best NE CER None
scored segments: 78
audio seconds: <x.x>
[NepTel canon] n=78 CER <x.xxxx> | WER <x.xxxx>
[NepTel nopunct] n=78 CER <x.xxxx> | WER <x.xxxx>
reference words (raw): 2647
reference words (canon): 2647
NEPTEL-EVAL DONE {<json>}
```

Output: `neptel_eval_results.json`. **Gate: canon WER <= 0.7431**
(V11 0.7431, V13 0.7461). Read full floats from the DONE json, not rounded
readouts (the V13 run's first readout was misread exactly this way).

## Verdict

Average becomes V14 init iff all three hold: normal old-a09 WER <= 0.1566,
digits exact >= 247/300, NepTel canon WER <= 0.7431 — with formal/mixed/
phone/English recorded against the holds above. Otherwise V14 inits from
V13 round 2 best (`sanjeebrae/fork-of-notebook3a6411d0b2`). Either way V11
routing stays the main model until a V14 exam set beats it on every test.
