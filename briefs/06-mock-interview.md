# Module 6: Mock Interview — Put It All Together

### Teaching Arc
- **Metaphor:** You've been training in a gym. This is the match. A mock interview is not about memorizing answers — it's about building the mental model that lets you reason live under pressure.
- **Opening hook:** "You've spent 5 modules learning vLLM inside-out. Now let's practice using that knowledge the way you'll need to in a real interview: under time pressure, with follow-up questions, and with tradeoffs to defend."
- **Key insight:** LLM systems interviews have predictable patterns. The "explain PagedAttention" question always leads to "how is that like OS virtual memory?" which leads to "what happens when KV cache is full?" — you can map the entire decision tree in advance.
- **"Why should I care?":** This module is literally interview preparation. It gives you the question map and lets you practice with immediate feedback.

### Interview Questions This Module Answers (it answers ALL of them — this IS the quiz)
This module IS the mock interview. It includes:
1. A full systems design scenario: "Design an LLM serving system for 10,000 concurrent users"
2. Rapid-fire concept questions across all modules
3. A "what would you change?" architecture critique
4. A common follow-up chain drill

### Code Snippets (pre-extracted)
No new code — this module uses knowledge from all previous modules. Reference the key snippets learned earlier:
- `step()` method (Module 1/4) — for the "walk me through the execution loop" question
- `get_computed_blocks()` (Module 2) — for the prefix caching follow-up
- `schedule()` (Module 3) — for the scheduler/batching question

### Screens (5 screens)

**Screen 1: The Interview Question Map**
- Visual architecture diagram (clickable) where each component is a potential interview question topic:
  - Click "KV Cache" → see the question cluster: "What is KV cache? What is PagedAttention? What is prefix caching?"
  - Click "Scheduler" → "What is continuous batching? What happens when memory is full?"
  - Click "GPUModelRunner" → "How does tensor parallelism work? What are CUDA graphs?"
  - Click "Advanced" → "Explain speculative decoding. What is LoRA serving?"
- Brief intro: "These are the actual question clusters. Interviewers move between them based on your answer depth. Deep on PagedAttention? They'll push to prefix caching and eviction. Shallow? They'll move on."

**Screen 2: The Big Systems Design Question**
- Scenario context block: "You're the founding ML infrastructure engineer at a startup. Your product uses a 13B parameter LLM. You expect 10,000 daily active users, peak 500 concurrent sessions, average 500 tokens input + 300 tokens output."
- Walk-through using numbered step cards:
  1. Estimate memory: 13B × 2 bytes (float16) = ~26GB weights. Plus KV cache. One A100 (80GB) might work.
  2. Estimate throughput: 500 concurrent × 300 tokens = 150,000 tokens/step in flight.
  3. Choose parallelism: TP=1 (single GPU) or TP=2 if memory-constrained. PP only if model doesn't fit.
  4. Enable prefix caching: high probability of shared system prompt across users.
  5. Configure chunked prefill: prevent long prompts from starving decode requests.
  6. Enable speculative decoding: if latency matters more than throughput (TTFT vs TPS tradeoff).
- Callout: "Interviewers aren't testing memorization — they're testing whether you can reason through tradeoffs. The 'right' answer is a thought process, not a number."

**Screen 3: Rapid-Fire Concept Drill**
- 6 rapid-fire multiple choice questions (the most common ones across all modules)
- Framed as a timer quiz: "Can you answer these in 30 seconds each?"
- Q1: What does PagedAttention borrow from OS design?
- Q2: What is the difference between prefill and decode?
- Q3: In speculative decoding, if the draft model proposes 5 tokens and 3 are accepted, how many tokens does the target model advance?
- Q4: What does TP=4 mean for a transformer layer?
- Q5: What is the accept rate threshold below which speculative decoding becomes harmful?
- Q6: What is the key advantage of prefix caching for chatbot workloads?

**Screen 4: The Follow-Up Chain — "And Then What?"**
- Group chat animation showing an interviewer drilling deeper. Actors: Interviewer, Candidate (you).
- Chain: 
  1. "Explain PagedAttention" → Candidate explains blocks + virtual memory analogy
  2. "How does it handle prefix caching?" → Candidate explains hash-based block lookup
  3. "What happens when KV cache is full?" → Candidate explains preemption/eviction
  4. "How does eviction interact with continuous batching?" → Candidate explains block ref counting, request suspension, recompute-on-resume
  5. "How would you tune the block size?" → "Smaller blocks = finer granularity but more overhead; typical default is 16 tokens. For very long contexts, larger blocks reduce metadata overhead."
- Shows the interviewer is testing depth, not breadth — prepare to go 4-5 levels deep on PagedAttention

**Screen 5: Final Architecture Critique + Summary**
- Architecture critique quiz: 
  - Scenario context: "Here is how someone configured vLLM: single GPU, TP=1, no prefix caching, no chunked prefill, speculative decoding enabled with EAGLE for a customer support chatbot."
  - Quiz: identify the two configuration mistakes (missing prefix caching = huge waste for repeated system prompts; speculative decoding adds complexity and memory overhead for chatbot with short outputs)
- Study guide pattern cards (the 5 "anchor concepts" to memorize cold):
  1. PagedAttention = OS virtual memory for KV cache
  2. Continuous batching = dynamic batch membership per iteration
  3. Prefix caching = hash-based block reuse across requests
  4. Speculative decoding = draft K tokens, verify in one pass
  5. LoRA serving = base model + hot-swappable adapters per request

### Interactive Elements
- [x] **Code↔English translation** — NONE (this is a quiz/review module — no new code)
- [x] **Quiz** — Multiple: rapid-fire 6-question drill (Screen 3) + architecture critique quiz (Screen 5)
- [x] **Group chat animation** — Interviewer drilling the PagedAttention follow-up chain (Screen 4)
- [x] **Interactive architecture diagram** — question map showing component → question cluster (Screen 1)
- [x] **Pattern cards** — the 5 anchor concepts to memorize (Screen 5)
- [x] **Scenario quiz** — systems design walkthrough (Screen 2)
- [x] **Glossary tooltips** — TTFT (time to first token), TPS (tokens per second), ref counting, eviction, hot-swap

### Reference Files
- `references/content-philosophy.md` — always
- `references/gotchas.md` — always
- `references/interactive-elements.md` → "Multiple-Choice Quizzes", "Scenario Quiz", "Group Chat Animation", "Interactive Architecture Diagram", "Callout Boxes", "Pattern/Feature Cards", "Numbered Step Cards", "Glossary Tooltips"

### Connections
- **Previous module:** Module 5 (Advanced Techniques) — the mock interview covers all modules 1-5
- **Next module:** None — this is the finale
- **Tone/Style:** Teal accent. Background: module 6 uses --color-bg-warm. Tone should feel like a practice run, slightly more urgent/exciting than previous modules. Use "You" language throughout.
