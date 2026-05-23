# Module 2: PagedAttention & the KV Cache

### Teaching Arc
- **Metaphor:** Traditional LLM memory is like a hotel that pre-reserves a suite for every guest before they arrive — even if they only need a single room. PagedAttention is the hotel switching to an on-demand booking system: rooms (pages) are assigned only as guests actually need them, and freed the moment they check out.
- **Opening hook:** "Here's the thing nobody tells you: when an LLM generates text, it secretly saves a massive amount of scratch work so it doesn't have to redo computations. That scratch work is the KV cache — and how vLLM manages it is its most important innovation."
- **Key insight:** The KV cache stores the attention keys and values for every token a model has seen. In naive serving, this memory is allocated contiguously (like a fixed hotel room), causing 60-80% waste from fragmentation. PagedAttention stores it in non-contiguous pages — like virtual memory in an OS — achieving near-zero waste.
- **"Why should I care?" (interview angle):** "Explain PagedAttention" is THE most common vLLM interview question. If you can explain it with the OS virtual memory analogy and concrete numbers, you immediately stand out.

### Interview Questions This Module Answers
1. "What is the KV cache and why is it needed?"
2. "What is PagedAttention? How is it inspired by OS virtual memory?"
3. "What was wrong with static KV cache allocation?"
4. "What is a block in vLLM's memory management? What is the block size?"
5. "What is prefix caching and how does it work?"

### Code Snippets (pre-extracted)

KVCacheManager.get_computed_blocks — from vllm/v1/core/kv_cache_manager.py (lines 194-235):
```python
def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
    """Get the computed (cached) blocks for the request.
    Note that the computed blocks must be full."""
    if not self.enable_caching or request.skip_reading_prefix_cache:
        return self.empty_kv_cache_blocks, 0

    # NOTE: When all tokens hit the cache, we must recompute the last token
    # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
    max_cache_hit_length = request.num_tokens - 1
    computed_blocks, num_new_computed_tokens = (
        self.coordinator.find_longest_cache_hit(
            request.block_hashes, max_cache_hit_length
        )
    )
    return self.create_kv_cache_blocks(computed_blocks), num_new_computed_tokens
```

KVCacheBlocks dataclass — from vllm/v1/core/kv_cache_manager.py (lines 26-50):
```python
@dataclass
class KVCacheBlocks:
    """
    The allocation result of KVCacheManager, work as the interface between
    Scheduler and KVCacheManager, to hide KVCacheManager's internal data
    structure from the Scheduler.
    """
    blocks: tuple[Sequence[KVCacheBlock], ...]
    """
    `blocks[i][j]` refers to the i-th kv_cache_group
    and the j-th block of tokens.
    """
```

### Screens (5 screens)

**Screen 1: What is the KV Cache?**
- Plain English: "Every time the model processes a token, it computes two things — a Key and a Value for that token's attention. These get reused for every future token. Saving them avoids recomputing from scratch."
- Visual: numbered step cards showing:
  1. User sends prompt: "The cat sat on the"
  2. Model computes K,V for each of those 5 tokens
  3. Model stores K,V in KV cache
  4. When generating "mat", model looks up the stored K,V — no recomputation needed
- Callout: "The KV cache can be enormous — for a 70B parameter model serving a 2048-token context, a single request's KV cache can be 1-2 GB."

**Screen 2: The Old Way — Static Allocation (and Why it Failed)**
- Show the fragmentation problem visually: 4 requests allocated 2048 tokens each = 8GB reserved, but actual use is 200-800 tokens = 60%+ wasted
- Pattern cards showing the 3 failure modes:
  - Fragmentation: pre-reserved space mostly unused
  - No sharing: identical system prompts re-allocated for every request  
  - Memory limit: can only serve N requests = N × max_tokens GPU RAM

**Screen 3: PagedAttention — The OS Virtual Memory Trick**
- Lead with the metaphor: OS virtual memory maps virtual addresses to physical RAM pages non-contiguously; PagedAttention does exactly the same for KV cache blocks
- Visual architecture diagram: show "Block Table" mapping logical block IDs → physical GPU memory locations (non-contiguous!)
- Key numbers: default block size = 16 tokens. A 1000-token sequence uses ~63 blocks, only the last may be partially filled
- Code↔English translation: KVCacheBlocks dataclass — what the blocks tuple actually represents

**Screen 4: Prefix Caching — Reuse Across Requests**
- The system prompt problem: "If 1000 users send requests with the same 500-token system prompt, naive serving computes it 1000 times. Prefix caching computes it once."
- How it works: blocks are hashed by their token content. If two requests share the first N tokens, they share the same physical blocks
- Code↔English translation: `get_computed_blocks()` — how vLLM looks up cached blocks before scheduling new computation
- Callout: "In production, prefix caching often achieves 80%+ cache hit rates for chatbot workloads with fixed system prompts. This is a massive throughput multiplier."

**Screen 5: Interview Quiz**
- 4 questions covering: what KV stands for, why static allocation wastes memory, how many tokens a block holds, and a scenario about prefix caching benefit

### Interactive Elements
- [x] **Code↔English translation** — `get_computed_blocks()` method (how prefix cache lookup works)
- [x] **Code↔English translation** — `KVCacheBlocks` dataclass
- [x] **Quiz** — 4 questions, mix of scenario and architecture. Focus: static allocation waste, block size, prefix caching.
- [x] **Group chat animation** — actors: Request, KVCacheManager, BlockPool. Show a new request arriving: KVCacheManager checks block hashes → finds 3 cached blocks → allocates only 2 new blocks → tells Scheduler.
- [x] **Glossary tooltips** — attention, keys, values, block, fragmentation, virtual memory, hash, throughput

### Reference Files
- `references/content-philosophy.md` — always
- `references/gotchas.md` — always  
- `references/interactive-elements.md` → "Code↔English Translation Blocks", "Multiple-Choice Quizzes", "Group Chat Animation", "Callout Boxes", "Pattern/Feature Cards", "Numbered Step Cards", "Glossary Tooltips"

### Connections
- **Previous module:** Module 1 introduced vLLM and its 3 innovations. PagedAttention was listed as innovation #1 — this module goes deep on it.
- **Next module:** Module 3 (Scheduler & Continuous Batching) — explains how the scheduler uses KVCacheManager to decide which requests run. The `get_computed_blocks()` output flows directly into scheduler decisions.
- **Tone/Style:** Teal accent. Background: module 2 uses --color-bg-warm (slightly warmer). Interview-prep framing at start of module.
