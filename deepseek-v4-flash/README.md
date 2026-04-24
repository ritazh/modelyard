# deepseek-v4-flash

## Flags

| Flag | What it does |
| --- | --- |
| `deepseek-ai/DeepSeek-V4-Flash` | HF model id to load |
| `--served-model-name deepseek-ai/DeepSeek-V4-Flash` | Name clients pass as `"model": "..."` in API calls |
| `--trust-remote-code` | Allow the model's custom Python code from the HF repo to run |
| `--kv-cache-dtype fp8` | Store the KV cache in FP8 — roughly 2x smaller, fits longer context |
| `--block-size 256` | PagedAttention block size; KV is allocated in 256-token blocks |
| `--port 8000` | HTTP server port |
| `--data-parallel-size 4` | 4 engine replicas (one per GPU), each with full attention weights |
| `--enable-expert-parallel` | Shard MoE experts across the DP ranks instead of replicating them |
| `--tokenizer-mode deepseek_v4` | Use DeepSeek-V4's custom tokenizer path |
| `--reasoning-parser deepseek_v4` | Split reasoning/thinking tokens from the final answer using V4's format |
| `--tool-call-parser deepseek_v4` | Parse the model's tool-call syntax into structured `tool_calls` in the OpenAI API response |
| `--enable-auto-tool-choice` | Let the model decide when to call a tool vs. reply in plain text |
| `--max-model-len auto` | Pick the largest context the model config allows (1,048,576 here) |
| `--compilation-config cudagraph_mode:FULL_AND_PIECEWISE` | Capture CUDA graphs for both full-batch decode and piecewise prefill shapes |
| `--compilation-config custom_ops:["all"]` | Enable all fused custom ops (RMSNorm, quant fusions, etc.) for peak throughput |
| `--no-disable-hybrid-kv-cache-manager` | Keep the hybrid KV manager on (V4's CSA + HCA layers have different KV geometries) |
| `--disable-uvicorn-access-log` | Silence per-request HTTP access logs |
| `--gpu-memory-utilization 0.90` | Let vLLM use up to 90% of each GPU's VRAM for weights, KV, and workspace |

## Run the reasoning + tool-calling tests

`script.sh` exercises chain-of-thought reasoning and the full OpenAI tool-use loop against a running endpoint.

```sh
# 1. Port-forward to the vLLM service:
kubectl port-forward -n <namespace> pod/<pod-name> 8000:8000

# 2. Run the tests (defaults to http://127.0.0.1:8000):
./script.sh

# Override if your forward is on a different port:
BASE_URL=http://127.0.0.1:18000 ./script.sh
```

## Test results

| Test | What it proves | Result |
| --- | --- | --- |
| 1 (plain reasoning) | `--reasoning-parser deepseek_v4` without thinking mode | Reasoning stays in `content`, `.reasoning: null` — expected |
| 1b (reasoning with `chat_template_kwargs.thinking=true`) | V4's CoT mode emits the delimited think block and the parser splits it out | `.reasoning` populated with step-by-step work |
| 2 (auto tool_choice) | `--tool-call-parser deepseek_v4` + `--enable-auto-tool-choice` | `finish_reason: tool_calls`, clean JSON args |
| 3 (forced tool_choice by name) | Can pin a specific function | `tool_calls` populated even from an unrelated prompt (note: `finish_reason` comes back as `stop` instead of `tool_calls` — minor parser quirk, structured output is correct) |
| 4 (multi-turn with `role:"tool"` result) | Full OpenAI tool-use loop works end-to-end | Model produces natural-language summary from the tool result |

### Notes for real use

- **Pass `chat_template_kwargs: {"thinking": true}` whenever you want the reasoning split out.** Without it, the model still reasons but everything lands in `content`.
- **Bump `max_tokens` to 2k+ when thinking is enabled** — reasoning blocks eat tokens fast.
- **Don't rely on `finish_reason == "tool_calls"` with forced tool_choice.** The `deepseek_v4` parser sometimes returns `stop` even when `message.tool_calls` is populated — check the field directly.

