# Module 3: The Scheduler & Continuous Batching

### Teaching Arc
- **Metaphor:** A traditional LLM server is like a single-lane highway: one car (request) at a time, everyone waits. Continuous batching is a dynamic carpool lane where vehicles join and leave mid-journey — you don't wait for everyone to arrive before driving.
- **Opening hook:** "Here's what makes vLLM fast in practice: it never has an idle GPU. While some requests are finishing their last tokens, new requests are already starting their first. That's continuous batching — and the scheduler is what makes it possible."
- **Key insight:** The scheduler decides, every iteration, which requests run and how many tokens they process. It's the traffic controller that maximizes GPU utilization by mixing prefill (prompt processing) and decode (generation) work in every batch.
- **"Why should I care?" (interview angle):** Questions about "how does continuous batching work?", "what is the difference between prefill and decode?", and "how does vLLM decide which requests to run?" come up in almost every LLM systems interview.

### Interview Questions This Module Answers
1. "What is continuous batching? How is it different from static batching?"
2. "What is the difference between prefill and decode in an LLM?"
3. "How does vLLM's scheduler decide which requests get GPU time?"
4. "What is chunked prefill and why does it matter?"
5. "What happens when the GPU runs out of KV cache memory?"

### Code Snippets (pre-extracted)

Scheduler.schedule() header — from vllm/v1/core/sched/scheduler.py (lines 329-370):
```python
def schedule(self) -> SchedulerOutput:
    # NOTE(woosuk) on the scheduling algorithm:
    # There's no "decoding phase" nor "prefill phase" in the scheduler.
    # Each request just has the num_computed_tokens and
    # num_tokens_with_spec. num_tokens_with_spec =
    # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
    # At each step, the scheduler tries to assign tokens to the requests
    # so that each request's num_computed_tokens can catch up its
    # num_tokens_with_spec. This is general enough to cover
    # chunked prefills, prefix caching, speculative decoding,
    # and the "jump decoding" optimization in the future.

    scheduled_new_reqs: list[Request] = []
    scheduled_resumed_reqs: list[Request] = []
    scheduled_running_reqs: list[Request] = []
    preempted_reqs: list[Request] = []

    req_to_new_blocks: dict[str, KVCacheBlocks] = {}
    num_scheduled_tokens: dict[str, int] = {}
    token_budget = self.max_num_scheduled_tokens
```

Scheduler running request loop — from vllm/v1/core/sched/scheduler.py (lines 370-410):
```python
    # First, schedule the RUNNING requests.
    req_index = 0
    while req_index < len(self.running) and token_budget > 0:
        request = self.running[req_index]
        num_new_tokens = (
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens
        )
        if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
            num_new_tokens = self.scheduler_config.long_prefill_token_threshold
        num_new_tokens = min(num_new_tokens, token_budget)
```

### Screens (5 screens)

**Screen 1: The Problem with Static Batching**
- Old way: collect N requests, process them all together, wait until the longest one finishes, then collect the next batch. Result: GPU often idle at end of batch waiting for stragglers.
- Visual: two flow diagrams side by side (use pattern cards instead of actual side-by-side):
  - Static: [Batch fills] → [All run] → [Wait for slowest] → [New batch]
  - Continuous: [Request joins mid-run] → [Request finishes early, slot freed] → [New request joins immediately]
- Callout: "Static batching can waste 30-50% of GPU capacity just waiting for the slowest request in each batch."

**Screen 2: Continuous Batching — Join and Leave Mid-Flight**
- Data flow animation: 5 actors: Waiting Queue → Scheduler → Running Batch → GPU → Output
- Show requests joining the running batch as slots open up, without waiting for a full batch reset
- Key concept: the "token budget" — each scheduler iteration has a max number of tokens it can process. Requests get tokens up to that budget.
- Code↔English translation: `schedule()` header showing the token_budget concept and the three request lists (new, resumed, running)

**Screen 3: Prefill vs. Decode — Two Very Different Operations**
- Plain English: "Prefill = processing your entire prompt at once (parallel, fast). Decode = generating one token at a time (sequential, slow). A long prompt means a big prefill job — which can starve other requests."
- Visual table (use badge-list style):
  - Prefill: processes all prompt tokens in parallel, high GPU utilization, happens once
  - Decode: generates one token per step, low GPU utilization per step, happens for every output token
- The chunked prefill insight: vLLM can split a long prefill across multiple iterations, so it doesn't block decode requests
- Code↔English translation: the `long_prefill_token_threshold` check in the scheduler — exactly how chunking is enforced

**Screen 4: When Memory Runs Out — Preemption**
- Scenario: 20 requests are running. A new long request arrives. No more KV cache blocks available.
- Three strategies (pattern cards):
  1. Preemption: evict a request (save its state, run it later)
  2. Recomputation: when a preempted request resumes, recompute its KV cache
  3. Chunked prefill: don't start new requests until current ones free space
- Group chat animation: Scheduler asks KVCacheManager for blocks → KVCacheManager says "out of memory" → Scheduler preempts lowest-priority running request → frees blocks → admits new request

**Screen 5: Interview Quiz**
- 4 questions: what continuous batching means, what happens during prefill vs decode, why chunked prefill helps, and what the scheduler does when memory is full

### Interactive Elements
- [x] **Code↔English translation** — `schedule()` header (token_budget, three request lists)
- [x] **Code↔English translation** — chunked prefill enforcement (long_prefill_token_threshold)
- [x] **Quiz** — 4 scenario questions focused on: static vs continuous batching, prefill vs decode, preemption
- [x] **Group chat animation** — Scheduler, KVCacheManager, RunningBatch. Show preemption flow.
- [x] **Data flow animation** — continuous batching lifecycle: request waiting → scheduled → running → finished → slot freed → new request admitted
- [x] **Glossary tooltips** — prefill, decode, token budget, preemption, iteration, batch, chunked prefill

### Reference Files
- `references/content-philosophy.md` — always
- `references/gotchas.md` — always
- `references/interactive-elements.md` → "Code↔English Translation Blocks", "Multiple-Choice Quizzes", "Group Chat Animation", "Message Flow/Data Flow Animation", "Callout Boxes", "Pattern/Feature Cards", "Glossary Tooltips"

### Connections
- **Previous module:** Module 2 explained PagedAttention and KV cache blocks. The scheduler uses KVCacheManager to allocate/free those blocks — now we see how.
- **Next module:** Module 4 (The Execution Engine) — what happens after the scheduler produces its output. The SchedulerOutput goes to GPUModelRunner.execute_model().
- **Tone/Style:** Teal accent. Background: module 3 uses --color-bg (off-white). Interview-prep framing at start.
