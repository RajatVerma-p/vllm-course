# Module 1: What is vLLM? (And Why Should You Care?)

### Teaching Arc
- **Metaphor:** An LLM without a serving framework is like a Formula 1 engine bolted to a shopping cart — powerful, but useless at scale. vLLM is the race car chassis.
- **Opening hook:** "You've probably called ChatGPT or Claude and gotten a response in seconds. Serving those models to millions of people simultaneously is an engineering feat — vLLM is one of the key systems that makes it possible."
- **Key insight:** The naive way to run an LLM (one request at a time, static memory) wastes 60-80% of GPU capacity. vLLM's core innovations reclaim that waste.
- **"Why should I care?" (interview angle):** Every ML systems role, MLOps role, and LLM infrastructure role will ask about inference serving. vLLM is the industry standard reference point. Knowing it cold sets you apart.

### Interview Questions This Module Answers
1. "What is vLLM and what problem does it solve?"
2. "What were the limitations of naive LLM serving before vLLM?"
3. "What is the high-level architecture of vLLM?"

### Code Snippets (pre-extracted)

Minimal usage — from vllm/entrypoints/llm.py (lines 440-490):
```python
def generate(
    self,
    prompts: PromptType | Sequence[PromptType],
    sampling_params: SamplingParams | Sequence[SamplingParams] | None = None,
    *,
    use_tqdm: bool | Callable[..., tqdm] = True,
    lora_request: Sequence[LoRARequest] | LoRARequest | None = None,
    priority: list[int] | None = None,
) -> list[RequestOutput]:
    """Generates the completions for the input prompts.

    This class automatically batches the given prompts, considering
    the memory constraint. For the best performance, put all of your prompts
    into a single list and pass it to this method.
    """
```

EngineCore.step() — from vllm/v1/engine/core.py (lines 425-454):
```python
def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
    """Schedule, execute, and make output."""
    if not self.scheduler.has_requests():
        return {}, False
    scheduler_output = self.scheduler.schedule()
    future = self.model_executor.execute_model(scheduler_output, non_block=True)
    grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
    with (
        self.log_error_detail(scheduler_output),
        self.log_iteration_details(scheduler_output),
    ):
        model_output = future.result()
        if model_output is None:
            model_output = self.model_executor.sample_tokens(grammar_output)
    self._process_aborts_queue()
    engine_core_outputs = self.scheduler.update_from_output(
        scheduler_output, model_output
    )
    return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

### Screens (4 screens)

**Screen 1: The Problem — LLMs Are Expensive to Serve**
- Open with the vibe-coder hook: "When you call an AI API and get tokens streaming back, there's a GPU server somewhere generating those tokens one at a time. How that server handles 10,000 simultaneous users is the problem vLLM solves."
- Visual: pattern cards showing the 3 problems with naive serving:
  - Static memory allocation (all GPU RAM pre-reserved per request, most wasted)
  - Sequential serving (one request at a time = terrible throughput)
  - No memory reuse (identical prompt prefixes recomputed every time)

**Screen 2: What vLLM Does — Three Core Innovations**
- Data flow animation: show 5 simultaneous requests being batched together and processed in one GPU pass
- Three innovations as numbered step cards:
  1. PagedAttention — memory pages instead of contiguous blocks (covered next module)
  2. Continuous Batching — mix new and ongoing requests in every GPU step
  3. Prefix Caching — reuse KV computations for repeated prompt prefixes

**Screen 3: The Cast of Characters (Architecture Overview)**
- Icon-label rows showing the 5 main actors:
  - API Server (FastAPI/OpenAI-compatible) — the front door
  - AsyncLLM / LLM entrypoint — your Python interface
  - EngineCore — the inner loop: schedule → execute → output
  - Scheduler — decides who gets GPU time and how much memory
  - GPUModelRunner — actually runs the transformer on the GPU
- Code↔English translation: the `step()` method showing the tight schedule-execute-output loop

**Screen 4: Interview Quiz**
- 3 scenario questions about why vLLM exists, what it improves over naive serving, and what the EngineCore's loop looks like

### Interactive Elements
- [x] **Code↔English translation** — `step()` method from EngineCore
- [x] **Quiz** — 3 questions, scenario style. Q1: naive serving waste (static allocation). Q2: which innovation helps with 1000 users sending the same system prompt. Q3: EngineCore loop order.
- [x] **Data flow animation** — 5 actors: User → API Server → AsyncLLM → EngineCore → GPUModelRunner → back
- [x] **Pattern cards** — the 3 naive serving problems
- [x] **Glossary tooltips** — GPU, inference, throughput, latency, token, KV cache (first mention), batch

### Reference Files
- `references/content-philosophy.md` — always
- `references/gotchas.md` — always
- `references/interactive-elements.md` → "Code↔English Translation Blocks", "Multiple-Choice Quizzes", "Message Flow / Data Flow Animation", "Pattern/Feature Cards", "Glossary Tooltips", "Numbered Step Cards"

### Connections
- **Previous module:** None — this is the opener
- **Next module:** PagedAttention & KV Cache — the first and most important innovation
- **Tone/Style:** Accent color is teal (#2A7B9B). Interview-prep framing: each module opens with "What interviewers ask about this." Actor naming: API Server, AsyncLLM, EngineCore, Scheduler, GPUModelRunner. Background: module 1 uses --color-bg (off-white).
