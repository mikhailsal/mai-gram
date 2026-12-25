# Configuration

All settings are loaded from environment variables or a `.env` file.

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `TELEGRAM_BOT_TOKEN` | Legacy | - | Primary bot token (ignored if `config/bots.toml` exists) |
| `TELEGRAM_BOT_TOKEN_2` | Legacy | - | Second bot token (ignored if `config/bots.toml` exists) |
| `TELEGRAM_BOT_TOKEN_3` | Legacy | - | Third bot token (ignored if `config/bots.toml` exists) |
| `OPENROUTER_API_KEY` | Yes | - | OpenRouter API key |
| `OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api/v1` | API base URL |
| `LLM_MODEL` | No | `openai/gpt-4o-mini` | Default model |
| `DATABASE_URL` | No | `sqlite+aiosqlite:///./data/mai_gram.db` | Database URL |
| `MEMORY_DATA_DIR` | No | `./data` | Base directory for wiki files and companion data |
| `WIKI_CONTEXT_LIMIT` | No | `20` | Max wiki entries in context |
| `SHORT_TERM_LIMIT` | No | `50` | Recent messages in context |
| `TOOL_MAX_ITERATIONS` | No | `5` | Max tool-calling rounds per response |
| `ALLOWED_USERS` | No | - | Comma-separated Telegram user IDs (global fallback) |
| `LOG_LEVEL` | No | `INFO` | Logging level |
| `DEBUG` | No | `false` | Debug mode |

## Multi-Bot Setup (config/bots.toml)

For running multiple bots with per-bot restrictions, create
`config/bots.toml` (gitignored for security):

```bash
cp config/bots.toml.example config/bots.toml
```

When `config/bots.toml` exists, legacy `TELEGRAM_BOT_TOKEN*` env vars
are ignored. See `README.md` for the full format.

`config/bots.toml` is read once at startup. Under Docker the `config/`
directory is bind-mounted, so editing it on the server takes effect with a
`docker compose restart mai-gram` — no image rebuild required.

Set `rich_drafts = true` in a test bot's `[[bots]]` entry to try formatted
previews and rich final answers in private chats. The preview shows the
template's visible answer field or the plain answer. JSON templates wait for
a complete object. Stop is available while the bot shows a thinking indicator
or streams a preview. Pressing it closes the model stream. The last acknowledged
answer preview becomes a permanent reply with the usual history controls after
Telegram confirms publication. Stopping at the thinking indicator adds no reply.
Cut confirms the change in a separate message so the rich reply keeps its
formatting and buttons.

The setting defaults to `false`. In private topic mode, drafts and rich replies
target the source topic when Telegram provides its thread ID. Groups, private
topics with no known thread ID, unsupported formatting such as raw HTML or
Markdown media, and answers with visible reasoning or auxiliary template
sections use ordinary final delivery. A completed answer also uses ordinary
delivery if Telegram explicitly rejects the rich send. If Telegram may have
accepted the final send before the connection failed, the bot does not send it
again.

## Self-Managed Context

A chat with a self-managed context works like
[Microsoft FreeHand](https://github.com/microsoft/FreeHand): the model gets its
context as a file, `/context/transcript.json`, and a `bash` tool. It can delete,
shorten or reorganize anything in the file, and the next request sends the
edited version. Strong models benefit most; weaker ones do better with the
ordinary context.

Set the mode for new chats in the bot's `[[bots]]` entry:

| `self_managed_context` | New chats |
|------------------------|-----------|
| `"off"` (default) | Ordinary context |
| `"ask"` | `/start` asks who manages the context; guest and imported chats stay ordinary |
| `"on"` | Always self-managed, including guest and imported chats |

The choice is stored with the chat. To change it, `/reset` the chat and create
it again. In the console, add `--self-managed-context` to `--start`.

How it works:

- After every model turn the bot loads the file if it changed, appends the calls
  and results of that turn, and adds a `[harness]` line with the context size,
  tokens, cost and elapsed time.
- A file that cannot be parsed is ignored, and the model is told why. If the
  provider rejects an edited transcript, the bot restores the last accepted one,
  adds the error text and repeats the request. An edit counts as accepted as soon
  as the answer to it begins; after that it is not undone.
- The system prompt is not in the file. The stored chat history does not change,
  so the model can still find deleted messages with its search tools.
- If the context outgrows `max_context_tokens`, the bot drops the oldest items
  and leaves a note. This is a last resort; the model is expected to act first.
  With `max_context_tokens = 0` there is no such limit, and an untidy context can
  grow, and cost more per request, until the provider rejects it.
- **Regenerate** starts from the context the answer had. The bot keeps this
  context for the last 25 to 50 answers. For an older answer it falls back to an
  earlier stored context or to the full history. **Cut** is off in these chats:
  only the model decides what leaves its context.
- If the provider refuses an image, for example because the model takes only
  text, the bot replaces the images with their file paths and repeats the
  request. It starts with the images the provider has not taken before. The files
  stay in `/images`.
- `/reset` puts the model's files and the user's images into its backup, up to
  256 MB of each. Directories nested deeper than 50 levels are left out.
- `TOOL_MAX_ITERATIONS` (default 5) limits the tool calls per message. Raise it
  if the model needs more steps to tidy up.

The shell runs in [bubblewrap](https://github.com/containers/bubblewrap)
(`apt install bubblewrap`). It has no network, cannot see the bot's files,
environment or other chats, and can write only to `/context`. All commands of one
answer share 300 seconds. A command may start up to 128 processes, and one file
may take up to 32 MB. The total size of `/context` and the total memory (files in
`/tmp` use memory too) are not limited, so let strangers use such a bot only on a
host where that is acceptable.

If the sandbox does not work on the host, new chats get the ordinary context, the
log says why, and existing self-managed chats report a failed `bash` call instead
of running it unprotected. Docker needs an extra setting, see
[deploy.md](deploy.md#self-managed-context-in-docker).

## Data Directory Layout

The `MEMORY_DATA_DIR` (default `./data`) contains all per-companion
data:

```
data/
├── mai_gram.db                              # SQLite database
├── <chat_id>/
│   ├── wiki/
│   │   ├── 9999_human_name.md               # Wiki entry (importance_key.md)
│   │   ├── 7000_first_conversation.md
│   │   └── changelog.jsonl                  # Wiki change log
│   ├── context/transcript.json              # Self-managed context, written by the model
│   └── context-state/                       # Its checkpoints, images and long outputs
├── debug_logs/<chat_id>/                    # LLM call logs (--debug mode)
└── .console_state.json                      # mai-chat last-used chat ID
```

**Important:** The `.md` files in `wiki/` are the source of truth for
the knowledge base — not the database. If the database is lost, the wiki
can be fully rebuilt from the files using `mai-chat --repair-wiki`. See
[DEVELOPMENT.md](DEVELOPMENT.md#wiki-knowledge-base-architecture) for
details.

## Model Registry

Edit `config/models.toml` to control which models users can select.
Each `[models."<key>"]` section defines one selectable model:

```toml
[models]
default = "openai/gpt-4o-mini"

[models."openai/gpt-4o"]
title = "GPT-4o"

[models."openai/gpt-4o-mini"]
title = "GPT-4o Mini"
temperature = 0.7

[models."google/gemini-2.5-flash"]
title = "Gemini 2.5 Flash"
reasoning.effort = "medium"
provider.order = ["Google AI Studio"]
```

Per-model meta-keys (not sent to the LLM API):

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `true` | Show this model in the `/start` selection UI |
| `title` | string | derived from key | Custom display label (e.g. `"Gemini Flash @high"`) |
| `id` | string | section key | Real OpenRouter model ID when the key is an alias |

All other keys (`temperature`, `reasoning.effort`, `provider.order`, etc.)
are merged into the OpenRouter request body as parameter overrides.

To register the same model with different parameter presets, use a unique
alias key and point `id` to the real model:

```toml
[models."flash-creative"]
id = "google/gemini-2.5-flash"
title = "Gemini Flash (creative)"
temperature = 1.5

[models."flash-precise"]
id = "google/gemini-2.5-flash"
title = "Gemini Flash (precise)"
reasoning.effort = "high"
temperature = 0.2
```

Changes to `config/models.toml` are picked up automatically without
restarting (mtime-based polling every 2 seconds).

## System Prompt Templates

Place `.txt` or `.md` files in the `prompts/` directory. During `/start`,
users see these as selectable options alongside "Custom (type your own)".

### Per-Prompt Configuration (TOML)

Each prompt template can have a companion `.toml` file with the same
base name (e.g. `coder.txt` + `coder.toml`). This TOML file controls
display defaults and tool availability for chats using that prompt.

```toml
# prompts/coder.toml
[display]
show_reasoning = true
show_tool_calls = true
send_datetime = false

[tools]
# disabled = ["wiki_search"]   # blacklist specific tools

[mcp_servers]
# disabled = ["messages"]      # blacklist MCP server groups
```

Available settings:

| Section | Key | Type | Description |
|---------|-----|------|-------------|
| `[display]` | `show_reasoning` | bool | Show LLM reasoning to the user (default: true) |
| `[display]` | `show_tool_calls` | bool | Show tool call messages (default: true) |
| `[display]` | `send_datetime` | bool | Include timestamps in messages sent to the LLM |
| `[tools]` | `enabled` | list | Whitelist — only these tools are available |
| `[tools]` | `disabled` | list | Blacklist — these tools are hidden |
| `[mcp_servers]` | `enabled` | list | Whitelist for MCP server groups (`messages`, `wiki`) |
| `[mcp_servers]` | `disabled` | list | Blacklist for MCP server groups |

When both `enabled` and `disabled` are set, `enabled` takes precedence.
Per-prompt config overrides global config when present. Users can still
toggle display settings at runtime with `/reasoning` and `/toolcalls`.

### Bundled Prompt Templates

| Template | Description |
|----------|-------------|
| `default` | General-purpose AI companion with full tool access |
| `coder` | Programming assistant with reasoning and tool calls visible |
| `creative` | Creative writing — message history search disabled |
| `independent` | Companion mode — reasoning and tool calls hidden |
| `english-teacher` | Language learning via translation exercises with wiki-based progress tracking |

## LLM Timeout Configuration

The LLM client uses granular timeouts to protect against hung upstream
providers:

| Phase | Timeout | What it means |
|-------|---------|---------------|
| Connect | 10s | TCP connection to the API server |
| Read | 45s | Waiting for first token or between bytes |
| Write | 10s | Sending the request body |
| Pool | 10s | Waiting for a free connection |

If the upstream provider accepts the connection but never responds, the
request fails after **45 seconds** and is retried (up to 3 total
attempts). This prevents the old scenario where a hung provider could
block the bot for 2+ minutes.

## Dialogue Import

mai-gram can import conversation history from other AI tools in two ways:

### Via Telegram (`/import` command)

1. Send `/import` to the bot
2. Select an LLM model from the inline keyboard
3. Upload a `.json` file with the conversation
4. Messages are replayed into the chat with formatting and rate limiting

### Via CLI

```bash
mai-chat -c test-demo --import-json path/to/messages.json
```

### Supported Formats

- **OpenAI chat format**: `[{role, content, timestamp?, reasoning?, tool_calls?}]`
- **AI Proxy v2 request JSON**: automatically detected and converted

Imported messages receive synthetic timestamps (not the original dates)
and are marked as imported — the AI sees `[imported, real date unknown]`
instead of potentially misleading original timestamps.

## Custom OpenRouter URL

Set `OPENROUTER_BASE_URL` to route API calls through a local proxy:

```bash
OPENROUTER_BASE_URL=http://localhost:8080/v1
```
