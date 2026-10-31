# Qwen3.8 Flash-Next + DFlash2 prompt alignment research

**Date:** 2026-10-31  
**Target:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`  
**Drafter:** `incoai/Qwen3.8-Flash-Next-DFlash2`  
**Runtime:** Splash on Apple Silicon, single-user chat

## Executive conclusion

The highest-confidence recipe for normal chat is:

1. Render a normal `messages` array with the target tokenizer's canonical
   ChatML template. Do not send a hand-written raw prompt to the model and do
   not put ChatML delimiters inside message content.
2. Disable thinking in the template/request (`reasoning_effort: "none"`, or
   `chat_template_kwargs.enable_thinking: false`). Keep one short, stable
   system message asking for a direct final answer. `/no_think` is a useful
   fallback only when the serving template does not expose the hard switch.
3. Start with Qwen's published non-thinking sampling recipe:
   `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`,
   `presence_penalty=1.5`, `frequency_penalty=0`, and
   `repetition_penalty=1.0`.
4. A/B that against an acceptance-maximizing arm with
   `temperature=0`, `top_p=1`, `top_k=0`, `min_p=0`, and all penalties
   neutral. The greedy arm is deterministic and will usually accept more
   draft tokens, but it is not automatically the best conversational setting.
5. Stop only on the target's native end-of-turn/end-of-text tokens:
   `<|im_end|>` and `<|endoftext|>` in the current Splash Qwen format.
   Do not use `<think>` or `</think>` as a general stop string.

This should be treated as a measured hypothesis, not a guarantee of 75--80%
acceptance. The public DFlash2 Qwen3.8-27B results report mean acceptance
length, not Splash's `accepted_draft_tokens / drafted_tokens` percentage, and
the local Flash-Next evidence currently ranges from 41.12% on a high-entropy
alphabet prompt to about 78--80% compute-ready expert-cache hits on coding
workloads. Those are different metrics. The 75--80% draft-acceptance target
needs an interleaved prompt/sampler benchmark on this exact target, drafter,
and block size.

## Evidence and metric definitions

### What the published sources establish

- Qwen3.8 is thinking by default, supports per-request thinking control, and
  recommends `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`,
  `presence_penalty=1.5`, and `repetition_penalty=1.0` for instruct/non-thinking
  use. Qwen also warns that larger presence penalties can cause language
  mixing or a small quality decrease. See the [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices).
- The Qwen documentation describes a hard switch through
  `enable_thinking=False` and a soft `/no_think` switch. The most recent
  switch wins in a multi-turn conversation. See the [Qwen quickstart](https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html).
- DFlash extracts target hidden features during target prefill/verification and
  injects the fused feature into every draft layer's KV path. The drafter is
  therefore conditioned on the target's exact rendered token history, not just
  on the visible words. See the [DFlash paper](https://arxiv.org/abs/2602.06036).
- DFlash2 adds coherent path selection and two-tap dynamic convolution. Inco's
  Qwen3.8-27B table reports mean acceptance length 4.80 with block size 8;
  the table explicitly says acceptance length includes the verifier's next
  token. It does not establish a 75--80% raw draft-token rate for Flash-Next.
  See [DFlash 2: Keep Drafting Parallel](https://inco.ai/blog/dflash2/).
- The exact Flash-Next GGUF card says the target has 512 routed experts per
  layer and 10 active experts per token, and its `IQ2_XS` build is a GGUF
  quantization. See the [ISTA-DASLab model card](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF).
- The released [Flash-Next DFlash2 GGUF card](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF)
  says the drafter consumes the target's four hyper-connection streams as a
  mean. Splash's local descriptor enforces this as
  `target_hidden_reduction: "stream_mean"`; no prompt adjustment can repair a
  mismatched hidden-state reduction.

### Use one acceptance metric

For Splash, report all of the following separately:

```text
raw_draft_acceptance = accepted_draft_tokens / drafted_tokens
mean_accepted_draft_tokens_per_cycle = sum(accepted_draft_tokens) / cycles
mean_acceptance_length = (sum(accepted_draft_tokens) + bonus_tokens) / cycles
```

`mean_acceptance_length` is the metric used by the DFlash paper/blog and
includes the verifier's bonus token. Splash's local telemetry in
`spec/splash-dflash-50tps-100cache/evidence/t4-target-scoring.md` reports 44
accepted out of 107 drafted tokens (41.12%) for an alphabet prompt. The same
evidence reports a 72.66% simulated acceptance rate, which is not a live
normal-chat result. Do not use expert-cache hit rate as a proxy for draft
acceptance.

For the current Splash execution contract, the local runtime declares eight
verify rows, seven proposal tokens, and a fixed physical DFlash graph:
`/private/tmp/splash-t10a-slot-trace/runtime/model/Model.hpp:598-607` and
`/private/tmp/splash-t10a-slot-trace/runtime/model/Runtime.cpp:3249-3252`.
Splash has no user-facing `--draft-tokens` flag in its server help; do not copy
the similarly named llama.cpp or NInfer flags into a Splash command line.

## Recommended prompt contract

### System message

Use one stable system message at the beginning of the conversation. Keep it
short enough that it does not become a second task specification on every
turn:

```text
You are a helpful conversational assistant. Answer directly with the final
answer only. Do not expose a reasoning trace or emit think tags. Be accurate,
natural, and concise; ask one brief clarification question only when it is
necessary.
```

The system message is a quality/control hint. The template/request switch is
the actual thinking control. Do not rely on a long anti-thinking prompt to
override a generation prompt that still opens `<think>`.

For a serving stack that supports the Qwen soft switch but not the hard switch,
append the exact `/no_think` marker to each user turn, preferably after the
question:

```text
Explain why the sky is blue in two paragraphs. /no_think
```

Do not use both a large anti-thinking essay and several contradictory
`/think`/`/no_think` markers. Every extra token changes the target hidden state
and the draft's conditioning input.

### Multi-turn history

- Store assistant `content` and `reasoning_content` as separate fields when
  thinking is enabled. In a no-thinking session, store answer text only.
- Do not replay `<think>...</think>` blocks into a no-thinking conversation.
- Do not switch thinking on and off in the same acceptance benchmark. A mode
  switch changes the assistant-history rendering and invalidates prefix/cache
  comparisons.
- Keep system text, tool schemas, and formatting instructions byte-stable
  across A/B runs. Vary one factor at a time.

The current REPL implementation in `bin/chat`/`bin/expert-cache` appends a
per-turn anti-thinking instruction and joins streamed reasoning/content into a
single `assistant_reply`. That is acceptable for the no-thinking arm, but it
should not be used as a mixed-mode quality baseline: a later thinking turn can
place reasoning text into `assistant.content` without the template's
`reasoning_content` field.

### Output style

For normal chat, prefer explicit task constraints that reduce answer entropy
without forcing a brittle format:

```text
Give the answer first, then at most three short supporting points. Use a code
block only when code is requested.
```

Avoid few-shot examples, hidden scratchpad instructions, verbose persona
profiles, and format grammars unless the application actually needs them.
They add token positions and branches that the drafter must predict. If JSON or
tool calls are required, benchmark them as a separate workload; their special
tokens and constrained decoding have a different acceptance distribution.

## Sampling recommendations

These are starting arms, ordered by conversational quality confidence rather
than by an unproven acceptance claim.

| Arm | Thinking | Temp | Top-p | Top-k | Min-p | Presence | Frequency | Repetition | Purpose |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Q0 | off | 0.0 | 1.0 | 0 | 0.0 | 0.0 | 0.0 | 1.0 | acceptance ceiling / deterministic A/B |
| Q1 | off | 0.7 | 0.8 | 20 | 0.0 | 1.5 | 0.0 | 1.0 | Qwen quality baseline |
| Q2 | off | 0.4 | 0.9 | 20 | 0.0 | 0.0 | 0.0 | 1.0 | lower-entropy compromise |
| Q3 | off | 0.7 | 0.8 | 20 | 0.0 | 0.0 | 0.0 | 1.0 | isolates presence-penalty cost |

Q1 is the recommended default for human chat because it follows Qwen's
published non-thinking recipe. Q0 and Q2 are experiments for the 75--80%
acceptance objective. Q3 is important because it tells us whether a high
presence penalty is reducing acceptance on this DFlash implementation.

### Penalties and exact speculative sampling

`presence_penalty`, `frequency_penalty`, `repetition_penalty`, temperature,
top-p, top-k, and min-p affect the selected distribution. For lossless sampled
speculation, the drafter and verifier must use the same effective policy, and
the verifier must perform the exact rejection-sampling correction. If Splash
only applies a penalty to target logits after draft selection, any nonzero
penalty can reduce acceptance even though final output remains lossless.

Therefore:

- Use Q1 for quality compatibility and measure it.
- Use Q0 or Q3 to isolate alignment from penalty behavior.
- Keep `frequency_penalty=0`, `repetition_penalty=1`, and `min_p=0` until
  there is evidence that a nonzero value improves the target workload.
- Do not raise `presence_penalty` above 1.5 to chase acceptance. Qwen warns of
  language mixing/quality loss, and it is not an alignment mechanism.
- Fix the seed for A/B tests. Report medians over interleaved A/B/A/B runs,
  not one stream.

### Stop tokens

Use only the model's native turn and end-of-text tokens. Splash's Qwen format
declares:

```text
<|im_end|>
<|endoftext|>
```

`<think>` and `</think>` are structure markers, not general chat stop tokens.
Stopping on them can truncate a literal code example or a model that emits an
unexpected reasoning marker. In no-thinking mode, the preferred fix is to make
the rendered generation prompt omit the opening think block; do not hide a
template mismatch with a stop string.

## ChatML delimiters versus raw prompt

### Canonical form

The target tokenizer should render the message array to the exact model
template, conceptually:

```text
<|im_start|>system
You are a helpful conversational assistant...
<|im_end|>
<|im_start|>user
Explain why the sky is blue. /no_think
<|im_end|>
<|im_start|>assistant
```

The exact final assistant suffix depends on the template's hard/soft thinking
option. The application should call `apply_chat_template` (or let Splash do
it), then tokenize exactly that result. It should not concatenate these tags
by hand unless it is implementing the tokenizer contract itself.

### Why the delimiters affect DFlash

The effect is not merely formatting:

1. ChatML delimiters are special-token IDs with learned role boundaries. Raw
   text changes the token IDs at the system/user/assistant transitions.
2. The role markers change absolute positions and every subsequent positional
   input. A raw prompt is therefore not equivalent to removing a few printable
   characters.
3. DFlash extracts target hidden rows during prefill and injects their fused
   representation into every draft layer. Any delimiter, whitespace, role, or
   assistant-suffix difference changes the feature vector the drafter sees.
4. The DFlash training procedure uses a clean prompt, clean response, and a
   verified-token anchor. The canonical assistant generation suffix establishes
   that anchor. A raw prompt that ends after user text can leave the target and
   drafter at a different learned boundary.
5. A manual raw prompt may still produce fluent text, but fluency does not
   prove draft/target alignment. It can lower first-position recall and cause
   suffix decay, especially at the end of the seven-token proposal block.

This is an inference from the DFlash conditioning design and Qwen's template
contract, not a published Flash-Next raw-vs-ChatML ablation. The ablation below
is required before claiming a causal percentage.

### Required delimiter ablation

Render the same 100 normal-chat prompts in four arms, with identical seed,
sampling, model, draft model, and cache state:

| Arm | Input form |
|---|---|
| T1 | canonical `messages` + `reasoning_effort=none` |
| T2 | canonical `messages` + compact anti-think system message |
| T3 | canonical `messages` + `/no_think` on the latest user turn |
| T4 | raw text with no ChatML delimiters (diagnostic only) |

Capture:

- exact rendered text and token IDs;
- target hidden-state cosine/MSE at every DFlash capture layer;
- per-position draft acceptance for positions 0..6;
- raw accepted/drafted percentage, mean acceptance length, TTFT, decode tg/s;
- final answer parity against the target-only greedy run for Q0;
- prompt token count and prefix-cache hit count.

Interleave arms (`T1 T2 T3 T4 T1 ...`) and reset the conversation between
prompts. T4 is expected to be worse or at least different; it is useful only to
prove that the canonical template is doing work.

## Concrete configurations

### Python: OpenAI-compatible Splash request

This uses the quality baseline Q1. For the acceptance-max arm, change only the
sampling values shown in the Q0 row above.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:18765/v1",
    api_key="EMPTY",
)

messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful conversational assistant. "
            "Answer directly with the final answer only. "
            "Do not expose a reasoning trace or emit think tags. "
            "Be accurate, natural, and concise."
        ),
    },
    {"role": "user", "content": "Explain why the sky is blue in two paragraphs."},
]

reply = client.chat.completions.create(
    model="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS",
    messages=messages,
    max_tokens=512,
    temperature=0.7,
    top_p=0.8,
    presence_penalty=1.5,
    frequency_penalty=0.0,
    stop=["<|im_end|>", "<|endoftext|>"],
    reasoning_effort="none",
    extra_body={
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {
            "enable_thinking": False,
            "preserve_thinking": False,
        },
    },
)
print(reply.choices[0].message.content)
```

If the client/framework rejects `reasoning_effort="none"`, retain
`chat_template_kwargs.enable_thinking=false` and use the server's documented
template switch. If it rejects `chat_template_kwargs`, send `/no_think` in the
latest user message and verify the rendered prompt before benchmarking.

### Ruby: `bin/chat` request body

`bin/chat` and `bin/expert-cache` share the REPL behavior. The current body at
`bin/chat:681-688` is greedy and omits top-p/top-k/penalty fields. This is the
drop-in Q1 body for the `Net::HTTP` request:

```ruby
NON_THINK_SYSTEM = <<~PROMPT.strip
  You are a helpful conversational assistant. Answer directly with the final answer only.
  Do not expose a reasoning trace or emit think tags. Be accurate, natural, and concise.
PROMPT

history = [{ "role" => "system", "content" => NON_THINK_SYSTEM }]
history << { "role" => "user", "content" => input }

body = {
  "model" => "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS",
  "messages" => history,
  "max_tokens" => 512,
  "temperature" => 0.7,
  "top_p" => 0.8,
  "top_k" => 20,
  "min_p" => 0.0,
  "presence_penalty" => 1.5,
  "frequency_penalty" => 0.0,
  "repetition_penalty" => 1.0,
  "stop" => ["<|im_end|>", "<|endoftext|>"],
  "reasoning_effort" => "none",
  "chat_template_kwargs" => {
    "enable_thinking" => false,
    "preserve_thinking" => false
  },
  "stream" => true
}
```

For the Q0 acceptance arm, set `temperature` to `0.0`, `top_p` to `1.0`,
`top_k` to `0`, and both penalties to `0.0`; keep the template controls and
stop list unchanged. Do not append the long per-turn anti-think text while
testing the compact-system arm; that would be a separate prompt variable.

### C++: minimal libcurl + nlohmann/json client

```cpp
#include <curl/curl.h>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

json body{
    {"model", "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS"},
    {"messages", json::array({
        json{{"role", "system"}, {"content",
              "Answer directly with the final answer only. "
              "Do not expose a reasoning trace or emit think tags."}},
        json{{"role", "user"}, {"content", "Explain why the sky is blue."}}
    })},
    {"max_tokens", 512},
    {"temperature", 0.7},
    {"top_p", 0.8},
    {"top_k", 20},
    {"min_p", 0.0},
    {"presence_penalty", 1.5},
    {"frequency_penalty", 0.0},
    {"repetition_penalty", 1.0},
    {"stop", json::array({"<|im_end|>", "<|endoftext|>"})},
    {"reasoning_effort", "none"},
    {"chat_template_kwargs", json{
        {"enable_thinking", false},
        {"preserve_thinking", false}
    }},
    {"stream", false}
};

CURL *curl = curl_easy_init();
std::string payload = body.dump();
curl_easy_setopt(curl, CURLOPT_URL,
                 "http://127.0.0.1:18765/v1/chat/completions");
curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
struct curl_slist *headers = nullptr;
headers = curl_slist_append(headers, "Content-Type: application/json");
curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
curl_easy_perform(curl);
curl_slist_free_all(headers);
curl_easy_cleanup(curl);
```

### Splash server launch

Splash automatically selects the family-matched DFlash2 drafter. Passing
`--draft-model` makes the selection explicit and is useful for a reproducible
experiment:

```bash
splash serve \
  --model 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS' \
  --draft-model 'incoai/Qwen3.8-Flash-Next-DFlash2' \
  --port 18765 \
  --max-context 8192 \
  --max-memory 16G \
  --expert-memory 8G \
  --ple-memory 32M \
  --kv-format int8 \
  --verify-rows all \
  --default-reasoning-effort none \
  --no-webui
```

`--default-reasoning-effort none` makes requests that omit an effort use the
non-thinking path. The request should still send the explicit template kwargs
in the A/B harness. `--verify-rows all` is the deterministic correctness arm;
it is not a prompt knob. `--max-memory`, `--expert-memory`, `--ple-memory`,
and `--kv-format` are the local Splash memory choices from the existing
benchmark setup.

The runtime's DFlash2 proposal/verify geometry is fixed at seven proposal rows
plus one anchor. Splash therefore has no equivalent of llama.cpp's
`--spec-draft-n-max` in this server command. If a future Splash release adds a
draft-length flag, tune it in a separate benchmark because changing the block
length changes both acceptance percentage and verification cost.

## Benchmark plan for the 75--80% target

Use 100--200 prompts, 20--40 tokens each at minimum, split evenly across:
normal factual chat, explanation, summarization, creative prose, translation,
short coding, and structured-but-not-grammar-constrained answers. Include
multi-turn prompts with a stable system message. Exclude tool calls and vision
from the first gate.

For each prompt, run Q0, Q1, Q2, and Q3 in interleaved order, with three
repetitions per arm and a fresh conversation per prompt. Record:

```text
prompt_tokens, generated_tokens, cycles
drafted_tokens, accepted_draft_tokens, bonus_tokens
raw_draft_acceptance, mean_acceptance_length
per_position_acceptance[0..6]
TTFT, decode_tok_per_s, expert_cache_hit_rate
output_hash_greedy_reference, output_hash_speculative
```

Pass gates should be:

- Q0 output is exactly identical to target-only greedy output.
- For sampled Q1/Q2/Q3, the speculative implementation's output distribution
  is verified against target-only sampling with the same seed policy; do not
  claim quality equivalence from a few matching strings.
- The chosen human-chat arm reaches the target raw acceptance percentage on
  the median and on each workload category, not only in aggregate.
- The chosen arm does not regress answer-quality ratings or repetition/error
  rates against Q1.
- Expert-cache hit rate and draft acceptance are reported as separate metrics.

The most useful diagnostic plot is conditional acceptance by draft position.
If position 0 is high but positions 4--6 collapse, investigate block length,
selector/suffix decay, and hidden-state capture before changing the prompt. If
all positions shift together when the system message or delimiter changes,
investigate template token IDs and target hidden-state capture. If acceptance
changes only with sampling parameters, investigate whether Splash applies the
same penalties and truncation to draft selection and target verification.

## Recommendations to implement first

1. Preserve canonical ChatML rendering and add a prompt-rendering debug mode
   that logs token IDs, generation-prompt suffix, and thinking options.
2. Add explicit request fields to the REPL for Q1 and Q0; do not encode the
   entire experiment in a user-visible anti-think suffix.
3. Keep one compact system prompt, answer-only assistant history, and
   `reasoning_effort="none"` for the normal-chat acceptance benchmark.
4. Add telemetry for raw draft acceptance and per-position acceptance. The
   current cache-hit telemetry cannot answer the DFlash prompt-alignment
   question.
5. Run the four-arm delimiter ablation and the four-arm sampling ablation
   before changing the prompt wording again.

## Sources and local evidence

- [Qwen3.8-27B official model card: API usage and best practices](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Qwen quickstart: hard and soft thinking switches](https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html)
- [DFlash paper](https://arxiv.org/abs/2602.06036)
- [Inco AI DFlash2 design and Qwen3.8 results](https://inco.ai/blog/dflash2/)
- [ISTA-DASLab Qwen3.8-Flash-Next GGUF card](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
- [Inco AI Qwen3.8-Flash-Next DFlash2 GGUF card](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF)
- Local Splash server options: `/private/tmp/splash-t10c-build/server-help.txt`
- Local Splash template/request handling: `/private/tmp/splash-t10a-slot-trace/server/chat_templates.py`,
  `/private/tmp/splash-t10a-slot-trace/server/api_shapes.py`,
  `/private/tmp/splash-t10a-slot-trace/server/frontend.py`
- Local Splash Qwen stop-token contract: `/private/tmp/splash-t10a-slot-trace/server/chat_format.py`
- Existing live acceptance receipt:
  `spec/splash-dflash-50tps-100cache/evidence/t4-target-scoring.md`
- Existing live cache/throughput receipt:
  `spec/splash-dflash-50tps-100cache/evidence/live-coding-results.md`
