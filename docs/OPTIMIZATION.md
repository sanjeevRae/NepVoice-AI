# NepVoice AI — Optimisation Plan and Experiment Matrix

## The selection rule (binding)

**No model is selected on size alone.** A component is selected only
by measured results on the simulated production target
(2 vCPU pinned, 8 GB budget, no GPU, one simultaneous call), in this
priority order:

1. **Accuracy** — WER (ASR) / task success (Brain) / intelligibility
   and pronunciation (TTS)
2. **Real-time performance** — RTF and latency
3. **Memory** — peak RSS of the full pipeline, not one process
4. **Model size** — only as a tie-breaker

Every experiment below ends the same way: a run through
`benchmarks/bench.py` (or the pipeline harness in §5) whose JSON lands
in `benchmarks/results/`. A claim without a results file is not a
result. All target numbers are re-verified on the real VPS in Phase 8;
simulated-limit numbers are labelled as such.

### Global acceptance gates

| Gate | Threshold |
|---|---|
| ASR clean Nepali WER | < 20% to pass, < 15% is the goal |
| ASR clean English WER | < 15% to pass, < 10% is the goal |
| ASR code-mixed WER | < 23% |
| ASR telephone code-mixed WER | < 30% |
| ASR RTF (streaming, target) | < 1.0 hard, < 0.5 goal |
| Brain tool-call exact-match | ≥ 95% on the business test set |
| Brain response latency | first token < 1 s, short reply complete < 2.5 s |
| TTS pronunciation test | ≥ 95% of 200 test sentences fully intelligible, no dropped words |
| Full pipeline peak RSS | < 8 GB with all components loaded together |
| End-to-end first audio | < 4 s hard, < 3 s goal, < 2 s stretch (median; p95 reported) |

Latency is always reported as median / p95 / worst, never a single
average.

---

## 1. ASR experiments (NepVoice Ears)

Test set: held-out, speaker-disjoint, human-verified; categories
`ne`, `en`, `mixed`, `phone`. The same manifest is used for every ASR
experiment — changing the test set invalidates comparisons.

| # | Experiment | What varies | What is measured | Acceptance gate |
|---|---|---|---|---|
| A1 | Student size sweep | Student params: 120M / 80M / 60M, same training recipe, FP32 ONNX | WER per category, RTF, peak RSS | A size is only dropped if its code-mixed WER is > 2 points worse than the next size up **and** it is not needed to meet the RTF gate. 30M is not attempted unless 60M passes all WER gates with margin. |
| A2 | INT8 dynamic quantisation | FP32 vs INT8 dynamic, per student size | WER delta vs FP32, RTF, RSS, model MB | WER regression ≤ 1 point per category and RTF improves; otherwise rejected. |
| A3 | INT8 static quantisation | Static INT8 with a representative calibration set (must include phone audio and code-mixed) vs dynamic | Same as A2 | Beats or matches dynamic on WER and RTF; calibration-set bias checked by scoring phone and mixed separately. |
| A4 | Quantisation-aware training | QAT fine-tune of the best size, only if A2/A3 fail the WER gate | Same as A2 | Recovers at least half the quantisation WER loss without losing the RTF gain. QAT is a fallback, never the first move. |
| A5 | Streaming lookahead | Lookahead settings (e.g. 0 / 160 / 320 / 640 / 1040 ms) on the streaming encoder | WER per category, algorithmic latency, RTF, repeated-audio reprocessing check (must be zero) | Chosen setting is the smallest lookahead whose code-mixed WER is within 1 point of the best setting. |
| A6 | ONNX graph optimisations | ORT graph optimisation level (disabled / basic / extended / all), operator fusion on/off | RTF, RSS, WER sanity (must be identical output) | Any level that changes transcripts is rejected outright; otherwise fastest wins. |
| A7 | Thread counts | ONNX Runtime intra-op threads 1 vs 2; inter-op 1 fixed. Whole box is 2 cores and ASR shares it with the Brain | RTF, wall latency per utterance, CPU contention measured again in §5 pipeline runs | The winner must still pass gates when the Brain and TTS are loaded (§5), not only standalone. |
| A8 | Encoder frame / chunk settings | Streaming chunk size (e.g. 160 / 320 / 560 ms of audio per step) | Partial-result latency, RTF, WER | Partial transcript latency < 500 ms with no WER regression vs the largest chunk. |
| A9 | Telephone adaptation check | Model with vs without 8 kHz augmentation in training | `phone` category WER, other categories (must not regress) | Phone mixed WER < 30% and clean categories regress < 1 point. |
| A10 | Vocabulary / digits handling | Extended tokenizer (digits, currency, date forms) vs base tokenizer | WER on a numbers-and-names sub-manifest; overall WER | Numbers sub-manifest WER improves materially and overall WER does not regress. No silent script conversion: English must stay Latin, Nepali Devanagari — scored as-is. |

**ASR decision rule:** the production ASR is the *smallest* student
that passes every WER gate **and** RTF < 0.5 in the §5 pipeline run.
If no student passes, the answer is more/better training data or a
better recipe — not a bigger deployment target.

## 2. Brain experiments (Qwen3-0.6B, llama.cpp)

Test set: fixed Nepali / English / mixed conversation prompts plus a
business tool-call set with exact expected JSON calls. Extended
reasoning (`/think`) is off for phone responses in all experiments.

| # | Experiment | What varies | What is measured | Acceptance gate |
|---|---|---|---|---|
| B1 | Quantisation variant | GGUF Q4_K_M vs Q4_0 vs Q5_K_M (Qwen3-0.6B; Qwen3-1.7B Q4 only as a quality reference) | Tool-call exact-match, response quality (human-scored sample), tokens/sec, first-token latency, RSS | Q4_K_M is the default. A variant wins only if it is measurably better on quality **and** keeps first token < 1 s. 1.7B is selected only if 0.6B fails the quality gate *and* 1.7B passes every latency/RSS gate on target — otherwise 0.6B + a better tool layer. |
| B2 | Context length | 512 vs 1024 tokens (2048 only as a diagnostic) | First-token latency, tokens/sec, RSS, quality on multi-turn prompts | Shortest context that holds a full phone conversation without losing required state. Application state lives outside the LLM; the context is not the database. |
| B3 | Output token caps | Max reply tokens 64 / 128 / 256, plus sentence-stop behaviour | Reply completeness, latency to complete reply, rambling rate | Replies complete, spoken-length (target ≤ 2 short sentences per turn), no cut-off mid-sentence. |
| B4 | Thread counts | llama.cpp threads 1 vs 2 | Tokens/sec, first-token latency, contention with ASR (§5) | Must pass inside the pipeline run, not standalone. Expect ASR to need a core during listening and the Brain during thinking — measure the hand-over, not just peaks. |
| B5 | LoRA adapter on/off | Base Qwen3-0.6B vs LoRA fine-tuned adapter | Tool-call exact-match, Nepali naturalness (human-scored), hallucinated-business-data rate (must be 0 on the test set) | Adapter ships only if it beats base on tool-calls and naturalness with zero invented business data. |
| B6 | Deterministic tool layer coverage | Fraction of test intents handled without the LLM (intent rules → validated tool call) | Coverage %, latency of covered intents, error rate | Covered intents must be 100% correct on the test set and near-instant; the LLM handles only what the layer cannot. |

## 3. TTS experiments (NepVoice Mouth)

PAWP-TTS (fixed voice, CPU) is the deployable path. Swar experiments
run on the Kaggle T4 GPU worker and are reported separately — a Swar
number is never presented as a CPU number.

| # | Experiment | What varies | What is measured | Acceptance gate |
|---|---|---|---|---|
| T1 | PAWP chunk size | Text chunking: per-sentence vs fixed character chunks (e.g. 80 / 120 / 200 chars) | Time to first audio, total synthesis RTF, audible gaps at chunk joins (human check) | First audio < 800 ms after reply text is ready; no audible join gaps on the listening sample. |
| T2 | PAWP thread counts | ONNX threads 1 vs 2 | Synthesis RTF, first-audio latency, contention (§5) | Must pass in the pipeline run. |
| T3 | PAWP language routing | EN graph / NE graph / code-mix handling per the model's split ONNX graphs | Pronunciation test: 200 fixed sentences (ne / en / mixed), human-scored intelligibility and word drops | ≥ 95% sentences fully intelligible, zero dropped words on the fixed set. (No listening test exists upstream — ours is the first, and it decides adoption.) |
| T4 | Text normalisation for TTS | Numbers/dates/currency expanded to spoken form before synthesis vs raw text | Pronunciation accuracy on a numbers-heavy sentence set | Spoken forms correct in Nepali and English; normaliser ships if it fixes errors without adding new ones. |
| T5 | Swar checkpoints (GPU only) | `podvoices_ema.pt` vs `swar_v6_ema.pt`; routing rule: v6 only for sentences with no Devanagari | Cloning similarity (human A/B vs the reference speaker), intelligibility, synthesis latency on T4 | Documents what the GPU worker would deliver. The CC BY-NC English F5-TTS route stays **off** in all experiments (licence). |
| T6 | Voice enrolment quality | Reference sample lengths 10 s / 20 s / 30 s, clean vs phone-quality samples | Clone similarity and intelligibility (human-scored) | Sets the minimum sample the enrolment API accepts; enrolment rejects samples below the quality bar instead of enrolling a bad voice. |

## 4. Audio front-end experiments

| # | Experiment | What varies | What is measured | Acceptance gate |
|---|---|---|---|---|
| F1 | VAD sensitivity | Silero VAD threshold (e.g. 0.3 / 0.5 / 0.7) and min-silence for end-of-turn (300 / 500 / 800 ms) | False cut-offs mid-sentence, end-of-turn detection delay, background-noise false triggers on phone recordings | No mid-sentence cut-offs on the test calls; end-of-turn delay is counted inside the end-to-end latency budget. |
| F2 | Barge-in | TTS stop latency after caller speech is detected | ms from caller speech onset to TTS audio stopped; false barge-ins from line echo | Stop < 300 ms; zero false barge-ins on the echo test set. |
| F3 | Sample-rate path | Native 8 kHz phone audio vs upsampled 16 kHz into ASR | `phone` WER, CPU cost | The cheaper path wins unless WER regresses > 1 point. |

## 5. Pipeline experiments (all components together)

These runs use the full stack — VAD → ASR → orchestrator → Brain →
TTS → PCM out — under `--cpus 2 --mem-limit-gb 8`, with scripted
test calls (recorded caller audio, fixed business scenario).

| # | Experiment | What varies | What is measured | Acceptance gate |
|---|---|---|---|---|
| P1 | Streaming granularity | ASR partials on/off; Brain streaming sentence-by-sentence vs full-reply; TTS starts on first sentence vs full text | End-to-end first-audio latency (median / p95 / worst), total turn time | First audio < 4 s hard, < 3 s goal. Sentence-level streaming is expected to be the single biggest latency win and is measured, not assumed. |
| P2 | Component thread budget | Fixed allocations, e.g. ASR 1 + Brain 1 + TTS 1 shared, vs dynamic (ASR 2 while listening, Brain 2 while thinking) | First-audio latency, RTF stability, CPU saturation | No component may starve another into missing its gate; the schedule that passes all gates with headroom wins. |
| P3 | Warm vs cold | Models pre-loaded at server start vs lazy load; per-call session setup cost | First-call latency, steady-state call latency, idle RSS | Production config pre-loads; idle RSS of the loaded pipeline must leave headroom under 8 GB. |
| P4 | Response-length policy | Brain reply caps (B3) at pipeline level | First-audio and complete-reply latency, caller-perceived quality (human) | Shorter spoken replies are a latency feature; quality must not drop. |
| P5 | Failure and fallback | GPU worker (Swar) unavailable → PAWP fixed voice; ASR low-confidence → ask-to-repeat path | Behaviour correctness, added latency | The call never dead-ends; fallback is automatic and the caller hears a voice, not silence. |

## 6. How experiments are run and recorded

1. Fix the test manifest / prompt set for the whole matrix. Changing
   a test set mid-matrix restarts that section's comparisons.
2. Run `benchmarks/bench.py` (components) or the pipeline harness
   (end-to-end) with `--cpus 2 --mem-limit-gb 8` and a label that
   names the variable, e.g. `asr-80m-int8static-t1-lookahead320`.
3. Results JSON goes to `benchmarks/results/` and is committed.
4. Record the decision in this file's results log (below) with the
   results filename. Decisions cite numbers, not impressions.
5. Any number measured without CPU pinning is labelled
   `development-only` and cannot pass a gate.

## 7. Results log

| Date | Experiment | Label / results file | Outcome |
|---|---|---|---|
| — | — | — | No runs yet. Baselines (Notebook 02) come first. |
