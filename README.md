# Oathbreaker AI for Hermes Agent

Use [Oathbreaker AI](https://oathbreaker.ai) as a model provider in [Hermes Agent](https://github.com/NousResearch/hermes-agent). Oathbreaker AI is a prepaid model API with an OpenAI-compatible Chat Completions endpoint. It serves abliterated GLM-5.4, GLM-5.3, DeepSeek V4.1 Flash, Kimi K3.1 Pro, Qwen4-35B-A3B, Hy4.1 Flash and Muse Glimmer 1.5 models, with streaming, function calling and reasoning.

For a walkthrough of both setups (this plugin and Hermes's Custom endpoint), the Hermes guardrails we recommend and our measured refusal and agent-task results, see [Uncensored Hermes Agent](https://huggingface.co/blog/Oathbreaker-AI/uncensored-hermes-agent) on the Hugging Face blog.

## Install

```sh
hermes plugins install Oathbreaker-AI/hermes-oathbreaker --enable
```

The install asks for your API key and saves it to your Hermes `.env` as `OATHBREAKER_API_KEY`. Create a key in the [Oathbreaker console](https://oathbreaker.ai/dashboard); credit is prepaid, with no subscription.

Then pick the model:

```sh
hermes model        # choose "Oathbreaker AI", then a model
```

Or set it in `config.yaml`:

```yaml
model:
  provider: oathbreaker
  default: oathbreaker-glm-5.3
```

## Models

| Model | Name | Context window | Output per request |
|---|---|---|---|
| `oathbreaker-glm-5.3` (default) | GLM-5.3 Abliterated | 1,048,576 | up to 32,768 tokens |
| `oathbreaker-glm-5.4` | GLM-5.4 Abliterated, the newest GLM, built for long coding and agent tasks | 1,048,576 | up to 32,768 tokens |
| `oathbreaker-glm-5.3-flash` | GLM-5.3 Flash Abliterated | 1,048,576 | up to 32,768 tokens |
| `oathbreaker-deepseek-v4.1-flash` | DeepSeek V4.1 Flash Abliterated | 1,048,576 | up to 32,768 tokens |
| `oathbreaker-deepseek-v4.1-flash-fast` | DeepSeek V4.1 Flash Abliterated, faster serving | 1,048,576 | up to 32,768 tokens |
| `oathbreaker-deepseek-v4.1-flash-1214` | DeepSeek V4.1 Flash 1214 Abliterated (December 2026 checkpoint) | 1,048,576 | up to 32,768 tokens |
| `oathbreaker-kimi-k3.1-pro` | Kimi K3.1 Pro Abliterated | 524,288 | up to 24,576 tokens |
| `oathbreaker-qwen4-35b-a3b` | Qwen4-35B-A3B Abliterated, the lowest price | 524,288 | up to 24,576 tokens |
| `oathbreaker-hy4.1-flash` | Hy4.1 Flash Abliterated, Tencent's December 2026 model at the same price | 356,882 | up to 32,768 tokens |
| `oathbreaker-muse-glimmer-1.5` | Muse Glimmer 1.5 Abliterated, Meta's December 2026 agent model at the same price | 131,072 | up to 20,480 tokens |

The context window is shared by the conversation and the requested output, and output limits include reasoning. Every model supports tools, streamed tool calls and reasoning. All models except `oathbreaker-glm-5.3` and `oathbreaker-hy4.1-flash` accept inline base64 data-URL image input (PNG, JPEG, WebP, or GIF, up to 64 images and 4 MiB per request; remote image URLs are refused); those two are text-only. Declared context windows follow each model's `context_length` in `GET https://oathbreaker.ai/v1/models` (the whole 1,048,576-token window on GLM and DeepSeek; half of the 1,048,576-token estimated context budget on Kimi and Qwen4; half of the 713,765-token budget on Hy4.1 Flash; half of the 262,144-token budget on Muse Glimmer 1.5). Kimi K3.1 Pro can take 20 to 35 seconds to start answering; that is normal, not a hang. See the [API documentation](https://oathbreaker.ai/docs) for current limits and the [pricing page](https://oathbreaker.ai/pricing) for prices per million tokens.

`hermes model` lists the models your account can use; if the API cannot be reached, it offers these ten. Compression and other auxiliary tasks use GLM-5.3 Flash; to change that, set the auxiliary model in your Hermes config.

## What the plugin sets

The API accepts only the request fields its [reference](https://oathbreaker.ai/docs#requests) lists, so the profile shapes Hermes's requests to match:

- **An output budget on every request:** 16,384 tokens unless you set `model.max_tokens` (up to 32,768, 24,576 for Kimi K3.1 Pro and Qwen4, or 20,480 for Muse Glimmer 1.5). Without one, the API would limit replies to 8,192 tokens on most models.
- **Reasoning effort:** `/reasoning` and `--reasoning` are sent as `reasoning_effort` with the API's three levels. `none`, `minimal`, `low` and `medium` send `low`; `high` sends `high`; `xhigh`, `max` and `ultra` send `max`. The mapping is the same for every model, and Hy4.1 Flash reasons at high effort whichever level is sent. The API has no reasoning-off setting, so `none` sends the lowest level. Left unset, the API's default for the model applies.
- **Conversation limits:** the API currently accepts up to 2,048 messages per request, with separate context and request-size limits that vary by model. When the API reports too many messages, Hermes compresses and retries. The handler also recognizes the older 256-message response.
- **Context limit:** when the API refuses a request as too long for the model's context (error code `context_limit`), Hermes compresses the conversation and retries instead of ending the turn. This works the same on every model.
- **Context:** each model declares its API planning window (`context_length` in `GET /v1/models`: 1,048,576 for the GLM and DeepSeek models, 524,288 for Kimi and Qwen4, 356,882 for Hy4.1 Flash, and 131,072 for Muse Glimmer 1.5), so Hermes compresses before a request would be refused. Without this, Hermes would fall back to name-based vendor defaults and could compress too late.

## What it sends where

The plugin registers one model provider and nothing else: no tools, hooks or commands. Your prompts, tool definitions and tool results go to `https://oathbreaker.ai/v1` through Hermes's own client, with your `OATHBREAKER_API_KEY`, which Hermes reads. The plugin itself opens no connections, reads and writes no files, and starts no processes. `OATHBREAKER_BASE_URL` overrides the endpoint.

## Limits to know

- Each account currently runs up to 15 generations at once and starts up to 60 requests a minute, shared across its keys. Check the [current rate limits](https://oathbreaker.ai/docs#rate-limits) before planning concurrent delegates or scheduled jobs.
- A generation can run for up to ten minutes.
- `oathbreaker-glm-5.3` and `oathbreaker-hy4.1-flash` are text-only; the other eight models accept inline base64 data-URL images (PNG, JPEG, WebP, or GIF; no remote image URLs). No audio input and no embeddings.

## Tested

Version 1.1.0 passes `hermes plugins validate` and 93 regression cases on a Hermes Agent development build from November 2026 with the same provider interface. Version 1.0.1 was also checked on stock Hermes commit `77a30e9127998c0277306c361663f63c0694b88b` (November 15, 2026), where requests serialized by the real OpenAI SDK were checked against the API's own validator for streaming, tool results, reasoning levels, and explicit output budgets, and error recovery was checked using responses generated by that validator. These checks use synthetic requests and isolated profiles.

Regression tests in `tests/test_provider.py` load the plugin through Hermes's real provider discovery in a temporary profile. They cover the context window Hermes resolves for each model, the model list offered when the API cannot be reached, reasoning levels on every model, explicit output budgets, `context_limit` refusals (by error code, whatever the message says), current and legacy history limits, and errors that must not trigger compression. From a prepared Hermes source checkout, run:

```sh
HERMES_PYTHON=/path/to/hermes-test-environment/bin/python \
  scripts/run_tests.sh /path/to/hermes-oathbreaker/tests/test_provider.py
```

Version 1.6.0 adds Muse Glimmer 1.5 (`oathbreaker-muse-glimmer-1.5`, public on oathbreaker.ai since December 30, 2026): text and images, a 131,072-token window (`context_length` in `GET /v1/models`, half of its 262,144-token budget), up to 20,480 output tokens, and the same reasoning levels and `context_limit` recovery as the other models. GLM-5.3 stays the default. It passes 173 regression cases on Hermes Agent commit `94bf7dec` (December 30, 2026).

Version 1.5.0 adds Hy4.1 Flash (`oathbreaker-hy4.1-flash`, public on oathbreaker.ai since December 29, 2026): text-only, a 356,882-token window (`context_length` in `GET /v1/models`, half of its 713,765-token budget), up to 32,768 output tokens, and the same reasoning levels and `context_limit` recovery as the other models. GLM-5.3 stays the default. It passes 157 regression cases on Hermes Agent commit `517ed260` (December 29, 2026).

Version 1.4.1 follows Oathbreaker's DeepSeek context change of December 25, 2026: DeepSeek V4.1 Flash, DeepSeek Fast and DeepSeek V4.1 Flash 1214 declare 1,048,576 tokens (were 524,288), matching `GET /v1/models` `context_length`. It passes 141 regression cases on Hermes Agent commit `fa0f875f` (December 26, 2026).

Version 1.4.0 adds GLM-5.4 (`oathbreaker-glm-5.4`, public on oathbreaker.ai since December 23, 2026) with the same 1,048,576 window as GLM-5.3, image input, and the same reasoning levels and `context_limit` recovery as the other models. GLM-5.3 stays the default. It passes 141 regression cases on Hermes Agent commit `b59bd969` (December 24, 2026).

Version 1.3.2 enables `supports_vision` on the six image-capable models (`oathbreaker-glm-5.3-flash`, `oathbreaker-deepseek-v4.1-flash`, `oathbreaker-deepseek-v4.1-flash-fast`, `oathbreaker-deepseek-v4.1-flash-1214`, `oathbreaker-kimi-k3.1-pro` and `oathbreaker-qwen4-35b-a3b`), following Oathbreaker's December 20, 2026 public image-input rollout; `oathbreaker-glm-5.3` stays text-only.

Version 1.3.1 follows Oathbreaker's native-context rollout of December 17, 2026: GLM-5.3 and GLM-5.3 Flash declare 1,048,576 tokens, and DeepSeek V4.1 Flash, DeepSeek Fast, DeepSeek V4.1 Flash 1214, Kimi K3.1 Pro and Qwen4-35B-A3B declare 524,288, matching `GET /v1/models` `context_length`. A model the plugin doesn't list yet plans with 524,288 (was 131,072).

Version 1.3.0 adds DeepSeek V4.1 Flash 1214 (`oathbreaker-deepseek-v4.1-flash-1214`, public on oathbreaker.ai since December 14, 2026) and updates declared per-model context windows to match `GET /v1/models` `context_length` (262,144 for DeepSeek V4.1 Flash and 1214, 524,288 for Kimi K3.1 Pro, 131,072 for GLM, and 65,536 for DeepSeek Fast and Qwen4), keeping the same reasoning levels and `context_limit` recovery.

Version 1.2.0 adds Qwen4-35B-A3B (`oathbreaker-qwen4-35b-a3b`, public on oathbreaker.ai since December 5, 2026) with the same 131,072 window, reasoning levels and `context_limit` recovery as the other models.

Version 1.1.0 adds the DeepSeek V4.1 Flash, DeepSeek V4.1 Flash fast and Kimi K3.1 Pro models, declares their 131,072 context windows, and recovers from `context_limit` refusals on every model. It retains the 16,384-token output default, GLM-5.3 Flash auxiliary model, and explicit user overrides. The separate Oathbreaker desktop app has its own 8,192-token and Flagship defaults.

## About

Operated by [Formacha LLC](https://oathbreaker.ai/about). Support: support@oathbreaker.ai. Not affiliated with Nous Research; Hermes Agent is their project.

MIT licensed.
