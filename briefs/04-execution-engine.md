# Module 4: The Execution Engine — From Schedule to GPU

### Teaching Arc
- **Metaphor:** The scheduler is the air traffic controller — it decides which planes (requests) go where. The execution engine is the runway and the actual aircraft: once cleared, it executes the flight plan with absolute precision. The scheduler can't land planes; it just gives orders. The GPUModelRunner lands planes.
- **Opening hook:** "The scheduler knows what to run. But HOW does vLLM actually run a transformer model across millions of tokens, potentially on 8 GPUs simultaneously? That's the execution engine — and understanding it unlocks a whole class of systems design interview questions."
- **Key insight:** The execution path is: SchedulerOutput → Executor → Worker → GPUModelRunner.execute_model(). The model runner prepares a tight input batch tensor, runs the transformer forward pass, and returns logits that become new tokens.
- **"Why should I care?" (interview angle):** Questions about "how does vLLM use multiple GPUs?", "what is tensor parallelism?", and "what is CUDA graph capture?" all live here.

### Interview Questions This Module Answers
1. "Walk me through what happens from the moment the scheduler produces output to when new tokens are generated."
2. "How does vLLM support multiple GPUs? What is tensor parallelism?"
3. "What are CUDA graphs and why does vLLM use them?"
4. "What is the difference between tensor parallelism and pipeline parallelism?"
5. "How does vLLM handle distributed execution (Ray vs multiprocessing)?"

### Code Snippets (pre-extracted)

execute_model() opening — from vllm/v1/worker/gpu_model_runner.py (lines 3955-3995):
```python
def execute_model(
    self,
    scheduler_output: "SchedulerOutput",
    intermediate_tensors: IntermediateTensors | None = None,
) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
    if self.execute_model_state is not None:
        raise RuntimeError(
            "State error: sample_tokens() must be called "
            "after execute_model() returns None."
        )
    num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
    with (
        record_function_or_nullcontext("gpu_model_runner: preprocess"),
        self.synchronize_input_prep(),
    ):
        # Update persistent batch states.
        deferred_state_corrections_fn = self._update_states(scheduler_output)
```

EngineCore.step() full — from vllm/v1/engine/core.py (lines 425-454):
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

Multiproc executor parallelism — from vllm/v1/executor/multiproc_executor.py (lines 256-265):
```python
    tp_size = self.parallel_config.tensor_parallel_size
    pp_size = self.parallel_config.pipeline_parallel_size
    # Only returns ModelRunnerOutput from TP rank=0 and PP rank=-1
    # (the first TP worker of the last PP stage).
    # Assuming TP=8, PP=4, then the world_size=32
    # 0-7, PP rank 0
    # 8-15, PP rank 1
    # 16-23, PP rank 2
    # 24-31, PP rank 3
    # so world_size - tp_size = 32 - 8 = 24 should be PP rank = -1 (i.e. 3)
```

### Screens (5 screens)

**Screen 1: The Execution Path — From Output to Tokens**
- Numbered step cards:
  1. Scheduler produces SchedulerOutput (which requests run, how many tokens each gets, which KV blocks to use)
  2. Executor distributes work to Worker processes (one per GPU or GPU group)
  3. Worker calls GPUModelRunner.execute_model()
  4. Model runner builds input tensors and runs the transformer forward pass
  5. Logits → sampling → new token IDs
  6. Scheduler.update_from_output() advances each request's state
- Code↔English translation: `step()` method — the tight 6-line schedule→execute→output loop

**Screen 2: One GPU vs. Many GPUs — Parallelism Types**
- Pattern cards for the 3 parallelism modes:
  - Tensor Parallelism (TP): split each layer across N GPUs. Each GPU holds 1/N of every weight matrix. Fast communication needed between every layer.
  - Pipeline Parallelism (PP): split layers across GPUs like an assembly line. GPU 1 does layers 1-8, GPU 2 does layers 9-16, etc. Minimizes communication but adds latency.
  - Data Parallelism (DP): run multiple copies of the model, each handling different requests. Used for very high traffic.
- Code↔English translation: TP/PP rank math from multiproc_executor.py — how vLLM maps ranks to GPU assignments

**Screen 3: CUDA Graphs — Pre-Recording the GPU Program**
- The problem: every GPU kernel launch has overhead. For small decode batches (1-8 requests), this overhead dominates.
- The solution: CUDA graph capture. "The first time you run a batch of size N, vLLM records every GPU operation. Subsequent runs with size N replay the recording at near-zero launch overhead."
- Visual flow diagram: Warmup phase (record) → Production phase (replay)
- Callout: "CUDA graphs are why vLLM's decode throughput is dramatically better than naive PyTorch on small batches. This is a common follow-up question after explaining continuous batching."

**Screen 4: Async Scheduling — Overlapping Work**
- The insight: while the GPU is executing the current batch, the CPU can be scheduling the NEXT batch
- Data flow animation: SchedulerCore on CPU, GPUModelRunner on GPU — show them running concurrently (CPU scheduling step N+1 while GPU executes step N)
- The batch queue: vLLM maintains a small queue of pre-scheduled batches to keep the GPU from ever stalling waiting for the CPU

**Screen 5: Interview Quiz**
- 4 questions: step() loop order, tensor vs pipeline parallelism differences, what CUDA graphs do, and a scenario about choosing TP vs PP for a 70B model

### Interactive Elements
- [x] **Code↔English translation** — `step()` method (schedule → execute → update loop)
- [x] **Code↔English translation** — TP/PP rank assignment math
- [x] **Quiz** — 4 scenario questions covering execution path, parallelism choices, CUDA graphs
- [x] **Data flow animation** — 5 actors: Scheduler → Executor → Worker → GPUModelRunner → Sampler → back to Scheduler. Show async overlap.
- [x] **Pattern cards** — TP, PP, DP parallelism types
- [x] **Glossary tooltips** — executor, worker, forward pass, logits, sampling, CUDA graph, tensor parallelism, pipeline parallelism, rank, world_size

### Reference Files
- `references/content-philosophy.md` — always
- `references/gotchas.md` — always
- `references/interactive-elements.md` → "Code↔English Translation Blocks", "Multiple-Choice Quizzes", "Message Flow/Data Flow Animation", "Pattern/Feature Cards", "Callout Boxes", "Glossary Tooltips", "Numbered Step Cards"

### Connections
- **Previous module:** Module 3 (Scheduler) produces the SchedulerOutput that is this module's starting input. The connection is explicit: `scheduler_output = self.scheduler.schedule()`.
- **Next module:** Module 5 (Advanced Techniques: speculative decoding, structured output, LoRA). These features layer on top of the execution engine covered here.
- **Tone/Style:** Teal accent. Background: module 4 uses --color-bg-warm. Interview-prep framing at start.
