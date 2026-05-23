# Module 5: Advanced Techniques — Speculative Decoding, LoRA, Quantization

### Teaching Arc
- **Metaphor:** These advanced features are like special equipment a surgeon carries beyond the basic tools. You might not use all of them on every case, but knowing they exist — and when to reach for them — is what separates a junior from a senior.
- **Opening hook:** "You've now seen vLLM's core engine. But interviewers at AI companies will push further: 'How would you serve 50 different fine-tuned models simultaneously?' or 'How do you get 2x speedup without losing quality?' These are the advanced techniques that answer those questions."
- **Key insight:** Three advanced capabilities that come up constantly in LLM systems interviews: (1) speculative decoding for lower latency, (2) LoRA for multi-model serving, (3) quantization for memory reduction.
- **"Why should I care?" (interview angle):** These topics signal engineering depth. Any ML Systems Engineer or Applied Scientist role will expect you to know these exist and when to use them.

### Interview Questions This Module Answers
1. "What is speculative decoding? How does it achieve speedup?"
2. "What is the draft model in speculative decoding?"
3. "What is LoRA and how does vLLM serve multiple LoRA adapters?"
4. "What quantization formats does vLLM support? What are the tradeoffs?"
5. "What is structured output generation and how does vLLM handle it?"

### Code Snippets (pre-extracted)

Speculative decoding stats — from vllm/v1/spec_decode/metrics.py (lines 1-50):
```python
@dataclass
class SpecDecodingStats:
    """Per-step iteration decoding stats from scheduler.

    Each scheduler step, statistics on spec decoding performance are
    aggregated across requests by the scheduler and returned to the
    frontend in EngineCoreOutputs->SchedulerStats.
    """
    num_spec_tokens: int
    num_drafts: int = 0
    num_draft_tokens: int = 0
    num_accepted_tokens: int = 0
    num_accepted_tokens_per_pos: list[int] = field(default_factory=list)

    def observe_draft(self, num_draft_tokens: int, num_accepted_tokens: int):
        self.num_drafts += 1
```

LoRA model manager — from vllm/lora/model_manager.py (note: just show the class and key method names, no need for full code):
File: vllm/v1/engine/async_llm.py (lines 289-295):
```python
async def generate(
    self,
    prompt: PromptType,
    sampling_params: SamplingParams,
    request_id: str,
    lora_request: LoRARequest | None = None,
    priority: int = 0,
) -> AsyncGenerator[RequestOutput, None]:
```

### Screens (5 screens)

**Screen 1: Speculative Decoding — Draft Fast, Verify Accurately**
- The core insight: decode is slow (one token per step). What if a small fast "draft" model predicts the next 4-8 tokens, and the big model verifies them ALL in one forward pass?
- Numbered step cards:
  1. Draft model generates K candidate tokens quickly (e.g., EAGLE proposes 5 tokens)
  2. Target model (big model) verifies all K tokens in ONE forward pass
  3. If token N is correct, accept. If wrong, reject N and all after it.
  4. Either way, we advance by more than 1 token per big-model step
- The math: if 4/5 draft tokens are accepted on average, throughput is ~4x with identical output quality
- Code↔English translation: SpecDecodingStats — what `num_accepted_tokens` and `num_draft_tokens` mean

**Screen 2: Draft Model Methods in vLLM**
- Pattern cards showing the 4 speculative decoding strategies:
  - EAGLE: learns a small model that drafts using the target model's hidden states (most powerful)
  - n-gram: uses repetition patterns in the prompt (no extra model needed, free speedup for RAG)
  - DFlash: speculative attention using Flash attention tricks
  - Draft model: use any smaller compatible model as the drafter (e.g., Llama-3.2-1B drafts for Llama-3.1-70B)
- Callout: "For RAG workloads where context is repeated heavily, n-gram speculation is a free 1.5-2x speedup with zero extra model weight. A common interview follow-up."

**Screen 3: LoRA — Serving 100 Fine-Tunes as One Model**
- The business problem: you have 100 customers, each with a fine-tuned version of Llama. Naive approach: 100 GPU servers. LoRA approach: 1 GPU server.
- What LoRA is: instead of fine-tuning all weights, LoRA adds two small adapter matrices (A and B) to specific layers. The base model stays frozen; only the adapters change behavior.
- How vLLM handles it: loads base model once, loads LoRA adapters on-demand per request, batches requests from different adapters together
- Code↔English translation: AsyncLLM.generate() with lora_request parameter — the user-facing API for specifying which adapter to use

**Screen 4: Quantization — Smaller Weights, Same GPU**
- The problem: a 70B model at float16 needs ~140GB of GPU RAM. That's 2 A100s just for weights.
- Quantization reduces weight precision (e.g., to 4-bit integers), shrinking the model 2-4x with minimal quality loss
- Badge-list showing supported formats:
  - FP8: 8-bit float, minimal quality loss, natively supported on H100
  - GPTQ: 4-bit post-training quantization, very popular
  - AWQ: activation-aware weight quantization, better than GPTQ at same bit-width
  - GGUF: llama.cpp format, CPU-friendly
- Callout: "INT4 quantization lets you run a 70B model on a single A100 (80GB). This is a commonly asked systems design question: 'How would you serve a 70B model on limited hardware?'"

**Screen 5: Interview Quiz**
- 4 questions: speculative decoding acceptance rate math, when to use n-gram vs EAGLE, LoRA serving advantage, which quantization format for H100

### Interactive Elements
- [x] **Code↔English translation** — SpecDecodingStats dataclass (what the metrics mean)
- [x] **Code↔English translation** — AsyncLLM.generate() with lora_request
- [x] **Quiz** — 4 questions with scenario framing. Focus: spec decoding math, LoRA use case, quantization format choice
- [x] **Pattern cards** — 4 speculative decoding methods (EAGLE, n-gram, DFlash, Draft model)
- [x] **Badge list** — quantization formats with descriptions
- [x] **Glossary tooltips** — speculative decoding, draft model, acceptance rate, LoRA, adapter, fine-tuning, quantization, FP8, GPTQ, AWQ, bit-width, activation

### Reference Files
- `references/content-philosophy.md` — always
- `references/gotchas.md` — always
- `references/interactive-elements.md` → "Code↔English Translation Blocks", "Multiple-Choice Quizzes", "Pattern/Feature Cards", "Permission/Config Badges", "Callout Boxes", "Numbered Step Cards", "Glossary Tooltips"

### Connections
- **Previous module:** Module 4 showed how execute_model() works. Speculative decoding layers on top by having the draft model also call execute_model() before the target model verifies.
- **Next module:** Module 6 (Mock Interview) — brings it all together with realistic interview scenarios spanning everything covered.
- **Tone/Style:** Teal accent. Background: module 5 uses --color-bg (off-white). Interview-prep framing at start.
