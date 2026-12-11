# Settings for the best answers (Qwen4-35B-A3B)

Qwen4's chat template takes a reasoning effort of `off`, `low`, `high` or `xhigh`. In our tests, plain `high`
often made the model close its thinking at once on counting questions and guess. Asking for `xhigh` fixed most
of those cases and lifted the code score. It does not change the speed per token; hard questions take longer
only because the model writes more thinking.

## How to set it

1. **API:** send `"reasoning_effort": "xhigh"` in the request.
2. **Or the system prompt:** add the line `Reasoning effort is set to xhigh.`
3. **Turning thinking off:** `"enable_thinking": false` (top-level or inside `chat_template_kwargs`; an explicit `chat_template_kwargs.enable_thinking` wins if both are sent) or `"reasoning_effort": "off"`. For a whole server, `XEN_DEFAULT_THINKING=off` (or `--default-thinking off`) turns it off for every request that does not ask; `low`, `high` or `xhigh` sets the effort of a request that names none.
4. **Server default in this fork:** `XEN_EFFORT_RAISE=1` (or `--effort-raise 1`) raises `high` and an unset effort
   to `xhigh`, the same rule Qwen3.8's template applies; `medium` stays `high`; `low` and `off` are kept.
   `scripts/b70/serve-1card.sh` and `serve-2card.sh` turn it on, together with `XEN_THINKING_BUDGET=8192`: a reasoning
   block that runs past 8,192 tokens is closed so the model answers (a request's own `thinking_token_budget` wins).
   Set either to 0 for the official behaviour.
5. **Thinking loops:** use Qwen's sampling (`temperature 0.6`, `top_p 0.95`, `top_k 20`); loops show up mostly at
   very low or zero temperature. The 8,192 budget stops a loop from running for minutes.

## What we measured

Same model and weights, 2x Arc Pro B70, our question bank (105 questions x 3 runs = 315) and 36 coding tasks
with hidden tests (x 3 = 108), temperature 0.6. Run-to-run noise on the bank is about 5.

| Setting | Bank (/315) | Code (/108) | Rows that skipped thinking |
|---|---:|---:|---:|
| `high` | 261 | 96 | 13 (9 of them wrong, all counting) |
| `xhigh` | 260 | 101 | 6-9 |
| `xhigh` + thinking budget 8,192 | 265 | 102 | 6-9 |
| `xhigh`, temperature 1.0 (model card) | 261 | 96 | - |

- The clearest gain is on code (+5 to +6 of 108) and on counting questions that `high` used to guess.
- A thinking budget of 8,192 helped a little (265 / 102), and it is now the serve scripts' default. With no budget
  (`XEN_THINKING_BUDGET=0`) answers are never cut short, but a reasoning loop can run until `max_tokens`.
- Temperature 1.0 vs 0.6 made no measurable difference.
