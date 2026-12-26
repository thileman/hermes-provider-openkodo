# OpenKodo provider plugin for Hermes Agent

Connects Hermes to [OpenKodo](https://openkodo.ai) with only an API key. The
plugin registers the `openkodo` provider profile in Hermes' provider registry,
so the endpoint (`https://api.openkodo.ai/v1`) is built in and no custom
endpoint or `model.base_url` configuration is required.

## Requirements

- Hermes Agent with model-provider plugin discovery (`kind: model-provider`
  in `plugin.yaml`; this is supported by current Hermes releases).
- An OpenKodo API key from **Console → API keys** (format `ok_live_...`).

## Install

```sh
hermes plugins install thileman/hermes-provider-openkodo --enable
```

Start a new Hermes session after installation.

## Configure (no manual endpoint)

Set `OPENKODO_API_KEY` in `~/.hermes/.env`, then run `hermes model` and select OpenKodo.

## What the profile does

- Registers `openkodo` (alias `open-kodo`) with `hermes auth`, the provider
  picker, `hermes model`, and runtime provider resolution.
- Uses the OpenAI-compatible Chat Completions route at
  `POST https://api.openkodo.ai/v1/chat/completions`.
- Reads `GET https://api.openkodo.ai/v1/models` for the live catalog, keeping
  only tool-capable chat models in the picker (video/image rows are filtered
  out).
- Caches each model's `context_length` so context-window resolution works
  without manually setting a context length.
- Maps Hermes reasoning controls to OpenKodo's top-level `reasoning_effort`,
  clamped to the model's published `reasoning_efforts`; disabled reasoning
  sends the documented `{"thinking": {"type": "disabled"}}` field.

## Verification

Useful read-only checks:

```bash
hermes auth status openkodo
hermes doctor
```

A configured provider should resolve to `provider: openkodo`,
`base_url: https://api.openkodo.ai/v1`, and `api_mode: chat_completions`.

## Limitations

- Only the OpenAI Chat Completions surface is registered. OpenKodo also
  serves OpenAI Responses and Anthropic Messages, but this profile does not
  route Hermes to those surfaces.
- No usage/quota integration (`/api/plugin/usage`) is implemented.
- Plan/model access is enforced upstream: calls to models outside your plan
  return HTTP 403, and exhausted plans return HTTP 402. The plugin does not
  hide plan-gated models from the published catalog.
- `fallback_models` is a static offline list; the live `/v1/models` catalog is
  authoritative when reachable.
- No authenticated inference was tested during plugin creation (no OpenKodo
  key was available in this environment). The public `/v1/models` endpoint and
  a local fixture server were used to verify catalog parsing and routing.
