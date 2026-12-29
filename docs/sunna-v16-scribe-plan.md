# Sunna V16 plan: close the gap to ElevenLabs Scribe v2

Meena order 2026-12-29: "improve more i want to beat the scribe v2".
This reopens improvement after the 2026-12-28 training stop.
V1 main stays frozen and shippable until a candidate beats/ties it
on every exam (adoption gate unchanged).

## Honest gap (measured Sunna vs published Scribe)

| Test | Sunna V1 | Scribe v2 | Gap |
| --- | ---: | ---: | --- |
| English WER | 20.60% | 3.64% final (AA streaming, English/agent audio) | 5.7x |
| Nepali normal WER | 14.19% | 5-10% vendor tier | ~1.5-2.8x |
| Nepali formal WER | 30.20% | ~9.4% implied (FLEURS 90.6% accuracy, secondary) | 3.2x |
| Mixed WER | 40.75% | unknown | unmeasured |
| Real-call WER | 73.78% | unknown Nepali | unmeasured |
| Size / cost | 45.2M, CPU RTF 0.039, ours | closed cloud API, paid/min | Sunna wins |
| Latency | RTF 0.039 batch CPU | 0.132s after end of speech | different measure |

No same-audio Nepali race vs Scribe exists yet. First V16 step is
that race (benchmark only, never training/labels), so the target is
measured, not vendor tiers. Needs Meena: ElevenLabs API key placed
as a Kaggle secret (never in chat), or he runs the clips himself.

Verdict up front: beating Scribe on English (3.64%) with a 45M
from-scratch model, no teacher models, licence-clean data only, is
not realistic in one cycle. Beating or matching Scribe on Nepali
normal/formal is the plausible fight, because Scribe's Nepali is a
5-10% tier, not its 3.64% English. English goal: halve the gap.
Real-call goal: get under 50% WER; Scribe Nepali call number unknown.

## Why Sunna loses today (error-class read)

1. Data scale: V15b mix was 101,015 rows. Nepali supervised core is
   SLR54 replay 60k rows (~half of ~154h) + FLEURS train/val 3,637
   + SLR43 2,064 + Common Voice 487 + self-labeled podcast
   30,780 rows (batches1-9, agreement-filtered, so biased easy).
   English: LibriSpeech train-clean-100 subset only (28,539 rows)
   + Open Yap 4,047. Scribe-class systems train on orders of
   magnitude more audio.
2. Formal gap (30.20% vs ~9.4%): FLEURS-style read/formal Nepali is
   only 3,637 rows repeated 3x. Vocabulary/register coverage thin;
   char-CTC + n-gram LM cannot recover unseen formal words.
3. Mixed gap (40.75%): code-switch corpus is 10,000 rows; real
   mixed speech in podcasts is self-labeled, so hard switches were
   filtered out by the CER<=0.10 agreement rule.
4. Real-call gap (73.78%): no real conversational/phone training
   data; only synthetic telephone augmentation (TELE_PROB 0.8) on
   read/podcast speech. NepTel is eval-only and stays that way.
5. English gap (20.60%): 100h LibriSpeech subset, shared 45M
   capacity with Nepali, char vocab. Capacity + data both bind.
6. Decoding: ARPA n-gram LM, per-mode alpha/beta grid already tuned
   (NB73). Remaining LM headroom is neural rescoring, not alpha.

## Data found (licence checked 2026-12-29)

### Use first
- **AI4Bharat IndicVoices (original), Nepali**: ~106h natural
  speech (read 8% / extempore 76% / conversational 15% corpus-wide),
  Nepali train ~100h / 496 speakers + held-out ~5h / 114 speakers
  per secondary summary. Licence CC BY 4.0 on the dataset card
  ("This dataset is released under the CC BY 4.0"), HF gated:auto
  (accept terms once), full-length archives v1-v5 linked from card
  at iv-release.objectstore.e2enetworks.net. Human transcripts.
  This is the single biggest unused lever: spontaneous +
  conversational Nepali, exactly the real-call/mixed weakness.
  Overlap risk: none vs SLR54/FLEURS/podcasts known; verify speaker
  IDs and dedupe transcripts vs exams in prep notebook. Keep its
  held-out split as a new exam, never train on it.
- **AI4Bharat IndicVoices-R, Nepali**: 104.31h, CC BY 4.0 (GitHub
  LICENSE + NeurIPS datasheet: "released under CC-BY-4.0"),
  cleaned/enhanced derivative of IndicVoices. Same speakers/audio
  family as above: use ONE of the two, not both (duplicate risk).
  Prefer original IndicVoices for ASR (human transcripts, natural
  acoustics); R only if original access fails. Note R metadata
  carries a CER field from its enhancement pipeline; transcripts
  must be audited before any training use.
- **LibriSpeech train-clean-360** (+360h, 921 speakers, CC BY 4.0,
  OpenSLR SLR12 LICENSE.TXT): English scale-up. train-other-500
  (+497h) only in a later phase; quality strategy said clean only,
  revisit with Meena if English becomes the priority.
- **Common Voice Nepali current release**: CC0, but only ~1.4h
  validated / 66 speakers (28.0 datasheet). Sunna already used 487
  rows; refresh adds little. Take it, expect ~nothing.
- **Nepali text for LM**: Nepali Wikipedia CC BY-SA 4.0; OSCAR
  Nepali claimed CC0 in secondary cards (verify primary licence
  before use; OSCAR terms changed across versions). IRIISNEPAL
  news corpus claimed MIT (6.4M articles) - verify primary card
  before use. Text only feeds our own LM; no other-model outputs.

### Reject / hold
- Sagarmatha-ASR-Nepali-Diamond-V3: claims CC BY 4.0 and 111h
  internal studio/broadcast, but provenance unverifiable and
  "CTC-filtered" suggests another model's filtering. Hold until
  provenance is proven; do not train on it.
- Seamless / BhasaAnuvaad Nepali: licence not verified commercial-
  safe in this pass (Meta speech data is often CC BY-NC). Hold.
- SLR143: CC BY-NC-SA, already rejected. InfoBayAI call-center:
  NepTel overlap risk, eval-contamination. Hold.
- Any Scribe/Turbo/Whisper outputs: benchmark only, locked rule.

### Self-label scale-up (our own labels only)
- Batches1-9 accepted ~39k clips total from 900 CC videos.
  Agreement filter keeps easy audio; to move mixed/real-call,
  scale 5-10x fresh CC podcast/news/talk audio AND add a
  hard-example pass: clips where greedy vs beam disagree are
  currently discarded; instead route a sample to Meena/team
  human correction (gold hard set), never to another model.
- Licence check per video stays mandatory; zero overlap with
  batches1-9 video IDs.

## Architecture options (Meena decision needed)

Current: 12-block Conformer d384, 45.2M, RTF 0.039 CPU.
RTF budget: even 3x compute is RTF ~0.12, still real-time on the
2 vCPU target for one call. Light mission has headroom.

- A. Stay 45M, data-only V16: safest, keeps lineage/averaging.
  Estimate: normal 14.19 -> ~11-12.5%, formal 30.20 -> ~22-26%,
  mixed 40.75 -> ~34-38%, English 20.60 -> ~15-17% (with LS360),
  real-call 73.78 -> ~60-68% (IndicVoices conversational + phone
  aug). Estimates, not promises.
- B. Grow to ~90-120M (d512, 16-18 blocks), train from scratch on
  enlarged mix: breaks checkpoint averaging with V1; needs full
  schedule (~24 epochs), more Kaggle quota. Estimate: extra
  10-20% relative WER cut over A if data grows with it; without
  data growth it overfits and wastes quota.
- C. Two-model: keep 45M Nepali-first, separate English-heavy
  model. Splits effort; English still will not reach 3.64%.
  Not recommended.
- Decoding upgrade either way: neural LM rescoring (small
  transformer LM trained from scratch on licence-clean Nepali+
  English text + training transcripts), n-best from CTC beam.
  Estimate: 5-15% relative on formal/mixed. Also BPE/subword CTC
  head is a V17 question; char vocab is a formal-WER ceiling.

Recommendation: Phase 1 = A (data) + neural LM prototype.
Phase 2 decision with measured Phase-1 numbers: B if gap remains
and Meena accepts bigger-but-still-CPU model.

## V16 phases and gates

Phase 0 (now, no Meena input): NB77 IndicVoices prep notebook
(download archives, licence/anchor print, speaker stats, dedupe
vs exam transcripts, shard pack train.jsonl + train-*.tar with
source=indicvoices-ne). Error analysis notebook on existing exam
outputs if raw hypotheses are in Kaggle outputs.
Phase 0b (needs Meena): Scribe same-audio race NB78 (normal 1000 /
formal 300 / mixed 300 / English 500, same rows/scoring as NB76;
Scribe API key as Kaggle secret; benchmark only). Also Meena/team
real-call recordings with consent for a gold hard set + smoke test.
Phase 1 data: IndicVoices-ne shards + LibriSpeech-360 shards +
batch10 self-label (fresh CC, zero overlap) + LM text rebuild.
Phase 2 train V16 from V1 main (option A): mix = V15b mix +
indicvoices repeat 2 + LS360 English rows + batch10 repeat 1;
peak LR 2.5e-5, 6 rounds x ~3h GPU = ~18h quota (one account-week
is 30h; queue rule across 3 accounts). Verify MERGE PLAN anchors
every launch; share Viewer to other accounts.
Phase 3 exams: full 8-test gate vs V1 (normal <=14.19, formal
<=30.20, mixed <=40.75, English <=20.60, phone NE <=0.0644 /
EN <=0.0818, digits >=251/300, NepTel <=73.78) + new IndicVoices
held-out exam + Scribe race rerun. Adopt only if every test holds
or Meena delegates an exception after seeing the tradeoff.
Phase 4: neural LM rescoring A/B on frozen V16; adopt on exams.
Phase 5 decision: option B bigger model, sized by measured gap.

Quota estimate Phase 1-3: prep CPU ~4-8h, self-label CPU/GPU
~6h, training ~18h GPU, exams ~6h CPU. Inside 90h combined
weekly quota if queues cooperate; queue rule applies.

## What needs Meena
1. Scribe API key as Kaggle secret for NB78 race (benchmark only),
   or skip race and target vendor tiers.
2. Accept IndicVoices HF terms once if gated download needs his
   account (archives may be direct; NB77 tries archives first).
3. Size decision: stay 45M (A) now, revisit ~90-120M (B) after
   Phase 1 numbers. Default if silent: A.
4. Real recordings: his/team consented call-style Nepali+English,
   number-rich; gold hard set + smoke test.
5. Kaggle credentials on staging VPS still pending for V1 deploy;
   V16 does not block V1 shipping.
