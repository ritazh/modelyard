#!/usr/bin/env bash
# Exercise reasoning + tool-calling on a running DeepSeek-V4-Flash vLLM endpoint.
# Each test prints:
#   Goal:    what feature is being exercised
#   Signal:  what in the response proves it worked
#   Prompt:  the input sent
#   Response: the fields you'd actually look at
#   Verdict: [PASS] / [FAIL] with the specific check that decided it
#
# Requires a port-forward to the vLLM service, e.g.:
#   kubectl port-forward -n <namespace> pod/<pod> 8000:8000
#
# Override BASE_URL or MODEL via env vars if needed:
#   BASE_URL=http://127.0.0.1:18000 ./script.sh

set -uo pipefail   # note: no -e so one failing test doesn't skip the rest

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-V4-Flash}"

RESULT_LOG="$(mktemp)"
trap 'rm -f "$RESULT_LOG"' EXIT

header() {
  local num="$1" title="$2" goal="$3" signal="$4"
  printf '\n========================================================================\n'
  printf 'TEST %s: %s\n' "$num" "$title"
  printf '  Goal   : %s\n' "$goal"
  printf '  Signal : %s\n' "$signal"
  printf '========================================================================\n'
}

# run_test <python_validator> <curl_args...>
# The validator reads JSON on stdin and prints human-readable analysis.
# It must print a final line starting with "[PASS]" or "[FAIL]" for tallying.
run_test() {
  local validator="$1"; shift
  local response http body
  response="$(curl -s -w '\n__HTTP__%{http_code}' "$@" || true)"
  http="${response##*__HTTP__}"
  body="${response%__HTTP__*}"

  if [[ "$http" != "200" ]]; then
    printf 'HTTP %s\nResponse: %s\n' "$http" "$body"
    printf '[FAIL] non-200 HTTP response\n' | tee -a "$RESULT_LOG"
    return
  fi

  local out
  out="$(printf '%s' "$body" | python3 -c "$validator")"
  printf '%s\n' "$out"
  printf '%s\n' "$out" | grep -E '^\[PASS\]|^\[FAIL\]' >> "$RESULT_LOG" || true
}

# -----------------------------------------------------------------------------
header 1 \
  "Plain reasoning (no thinking mode)" \
  "Confirm that WITHOUT chat_template_kwargs.thinking=true, DeepSeek's reasoning parser does NOT split out a .reasoning field — CoT stays inline in .content." \
  ".reasoning is null AND .content contains the step-by-step work."

echo 'Prompt: "If I have 37 apples and give away one third of them, then buy 12 more, how many do I have? Think step by step."'

run_test '
import json, sys
r = json.load(sys.stdin)
m = r["choices"][0]["message"]
finish = r["choices"][0]["finish_reason"]
reasoning = m.get("reasoning")
content = m.get("content") or ""
snippet = content[:120]
print()
print("Response:")
print(f"  finish_reason : {finish}")
print(f"  .reasoning    : {reasoning!r}")
print(f"  .content[:120]: {snippet!r}...")
print()
if reasoning is None and len(content) > 20:
    print("[PASS] .reasoning is null and .content has the CoT inline — parser correctly left CoT in content because thinking mode was off.")
else:
    print(f"[FAIL] expected reasoning=None and non-empty content; got reasoning={reasoning!r}, content_len={len(content)}")
' \
  "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\":\"user\",\"content\":\"If I have 37 apples and give away one third of them, then buy 12 more, how many do I have? Think step by step.\"}],
    \"max_tokens\": 400,
    \"temperature\": 0.0
  }"

# -----------------------------------------------------------------------------
header 1b \
  "Reasoning with thinking mode on" \
  "With chat_template_kwargs.thinking=true, DeepSeek emits delimited reasoning tokens; the parser must split them into .reasoning and the final answer into .content." \
  "Both .reasoning AND .content are non-empty AND finish_reason=='stop' (not 'length')."

echo 'Prompt: "If I have 37 apples and give away one third of them, then buy 12 more, how many do I have?"'
echo '(chat_template_kwargs: {"thinking": true})'

run_test '
import json, sys
r = json.load(sys.stdin)
m = r["choices"][0]["message"]
finish = r["choices"][0]["finish_reason"]
reasoning = m.get("reasoning") or ""
content = m.get("content") or ""
usage = r.get("usage", {})
ct = usage.get("completion_tokens")
rlen = len(reasoning)
clen = len(content)
rhead = reasoning[:160]
print()
print("Response:")
print(f"  finish_reason         : {finish}")
print(f"  completion_tokens     : {ct}")
print(f"  .reasoning length     : {rlen} chars")
print(f"  .reasoning[:160]      : {rhead!r}...")
print(f"  .content              : {content}")
print()
checks = [
    ("reasoning populated",       rlen > 50),
    ("content populated (answer)", clen > 10),
    ("finish_reason=stop",        finish == "stop"),
]
failed = [name for name, ok in checks if not ok]
if not failed:
    print("[PASS] reasoning parser split CoT into .reasoning, final answer landed in .content, and the model concluded within the token budget.")
else:
    print(f"[FAIL] checks not met: {failed}")
' \
  "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\":\"user\",\"content\":\"If I have 37 apples and give away one third of them, then buy 12 more, how many do I have?\"}],
    \"max_tokens\": 4000,
    \"temperature\": 0.0,
    \"chat_template_kwargs\": {\"thinking\": true}
  }"

# -----------------------------------------------------------------------------
header 2 \
  "Tool call — auto tool_choice" \
  "With --enable-auto-tool-choice, when the user asks something tool-relevant the model should pick the right function and emit structured tool_calls." \
  "finish_reason=='tool_calls' AND tool_calls[0].function.name=='get_weather' AND parsed arguments contain city=='Tokyo'."

echo 'Prompt: "What is the weather in Tokyo right now?"'
echo 'Tools offered: [get_weather(city, unit)]'
echo 'tool_choice: "auto"'

run_test '
import json, sys
r = json.load(sys.stdin)
m = r["choices"][0]["message"]
finish = r["choices"][0]["finish_reason"]
content = m.get("content")
calls = m.get("tool_calls") or []
calls_str = json.dumps(calls, indent=2)
print()
print("Response:")
print(f"  finish_reason : {finish}")
print(f"  content       : {content!r}")
print(f"  tool_calls    : {calls_str}")
print()
if not calls:
    print("[FAIL] no tool_calls returned — model did not invoke the tool")
else:
    name = calls[0]["function"]["name"]
    try:
        args = json.loads(calls[0]["function"]["arguments"])
    except Exception:
        args = None
    city = args.get("city") if isinstance(args, dict) else None
    city_l = (city or "").lower()
    checks = [
        ("finish_reason=tool_calls", finish == "tool_calls"),
        ("function name=get_weather", name == "get_weather"),
        ("arguments is valid JSON",   isinstance(args, dict)),
        ("args.city~=tokyo",          city_l == "tokyo"),
    ]
    failed = [n for n, ok in checks if not ok]
    if not failed:
        print("[PASS] model auto-selected get_weather with city=Tokyo; finish_reason flipped to tool_calls as expected.")
    else:
        print(f"[FAIL] checks not met: {failed}")
' \
  "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\":\"user\",\"content\":\"What is the weather in Tokyo right now?\"}],
    \"tools\": [{
      \"type\": \"function\",
      \"function\": {
        \"name\": \"get_weather\",
        \"description\": \"Return the current weather for a given city.\",
        \"parameters\": {
          \"type\": \"object\",
          \"properties\": {
            \"city\": {\"type\":\"string\",\"description\":\"City name\"},
            \"unit\": {\"type\":\"string\",\"enum\":[\"celsius\",\"fahrenheit\"],\"default\":\"celsius\"}
          },
          \"required\": [\"city\"]
        }
      }
    }],
    \"tool_choice\": \"auto\",
    \"max_tokens\": 256,
    \"temperature\": 0.0
  }"

# -----------------------------------------------------------------------------
header 3 \
  "Forced tool_choice" \
  "Pinning tool_choice to a named function must force that function to be called, even when the user prompt has no obvious connection to it." \
  "tool_calls has one entry AND tool_calls[0].function.name=='get_weather' (the forced function)."

echo 'Prompt: "Hi there, just saying hello."  <-- no weather context at all'
echo 'tool_choice: {"type":"function","function":{"name":"get_weather"}}'
echo '(Known quirk: deepseek_v4 parser returns finish_reason="stop" for forced calls — we intentionally check .tool_calls, not finish_reason)'

run_test '
import json, sys
r = json.load(sys.stdin)
m = r["choices"][0]["message"]
finish = r["choices"][0]["finish_reason"]
calls = m.get("tool_calls") or []
calls_str = json.dumps(calls, indent=2)
names = [c["function"]["name"] for c in calls]
print()
print("Response:")
print(f"  finish_reason : {finish}   (known quirk: may be \"stop\" even though a tool was called)")
print(f"  tool_calls    : {calls_str}")
print()
if len(calls) == 1 and names[0] == "get_weather":
    try:
        args = json.loads(calls[0]["function"]["arguments"])
        city = args.get("city")
    except Exception:
        city = None
    print("[PASS] forced function was invoked exactly once, as specified by tool_choice.")
    print(f"       Note: model hallucinated city={city!r} because the prompt had no location — expected behavior when a tool is forced with no grounding context.")
else:
    ncalls = len(calls)
    print(f"[FAIL] expected exactly one get_weather call; got {ncalls} call(s) with names={names}")
' \
  "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\":\"user\",\"content\":\"Hi there, just saying hello.\"}],
    \"tools\": [{
      \"type\": \"function\",
      \"function\": {
        \"name\": \"get_weather\",
        \"description\": \"Return the current weather for a given city.\",
        \"parameters\": {\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}
      }
    }],
    \"tool_choice\": {\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}},
    \"max_tokens\": 128,
    \"temperature\": 0.0
  }"

# -----------------------------------------------------------------------------
header 4 \
  "Multi-turn tool-use loop" \
  "After a tool is called, the caller sends the tool's output back as a role:'tool' message. The model should consume that result and produce a natural-language final answer — no new tool_calls." \
  "finish_reason=='stop' AND tool_calls is empty AND .content mentions values from the synthetic tool result ('Tokyo', '18', 'rain')."

echo 'History:'
echo '  user      : "What is the weather in Tokyo right now?"'
echo '  assistant : (tool_call: get_weather(city=Tokyo))'
echo '  tool      : {"city":"Tokyo","temp_c":18,"conditions":"light rain"}'
echo 'Expecting: assistant summarizes the tool result in plain English.'

run_test '
import json, sys
r = json.load(sys.stdin)
m = r["choices"][0]["message"]
finish = r["choices"][0]["finish_reason"]
content = m.get("content") or ""
calls = m.get("tool_calls") or []
lower = content.lower()
print()
print("Response:")
print(f"  finish_reason : {finish}")
print(f"  tool_calls    : {calls}")
print(f"  .content      : {content}")
print()
checks = [
    ("finish_reason=stop",          finish == "stop"),
    ("no new tool_calls",           len(calls) == 0),
    ("content mentions Tokyo",      "tokyo" in lower),
    ("content mentions 18",         "18" in content),
    ("content mentions rain/light", ("rain" in lower) or ("light" in lower)),
]
failed = [n for n, ok in checks if not ok]
if not failed:
    print("[PASS] model consumed the synthetic tool result and produced a grounded natural-language answer — full tool-use loop works end-to-end.")
else:
    print(f"[FAIL] checks not met: {failed}")
' \
  "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [
      {\"role\":\"user\",\"content\":\"What is the weather in Tokyo right now?\"},
      {\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Tokyo\\\"}\"}}]},
      {\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"{\\\"city\\\":\\\"Tokyo\\\",\\\"temp_c\\\":18,\\\"conditions\\\":\\\"light rain\\\"}\"}
    ],
    \"tools\": [{
      \"type\": \"function\",
      \"function\": {
        \"name\": \"get_weather\",
        \"description\": \"Return the current weather for a given city.\",
        \"parameters\": {\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}
      }
    }],
    \"max_tokens\": 200,
    \"temperature\": 0.0
  }"

# -----------------------------------------------------------------------------
printf '\n========================================================================\n'
printf 'Summary\n'
printf '========================================================================\n'
passed=$(grep -c '^\[PASS\]' "$RESULT_LOG" || true)
failed=$(grep -c '^\[FAIL\]' "$RESULT_LOG" || true)
total=$((passed + failed))
printf '  %d / %d passed\n' "$passed" "$total"
if [[ "$failed" -gt 0 ]]; then
  printf '\nFailed checks:\n'
  grep '^\[FAIL\]' "$RESULT_LOG"
  exit 1
fi
