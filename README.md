# Summary Bot

A Slack bot that summarises what has happened in a channel since its last summary in Nigerian Pidgin, using a Llama model served by Groq.

## What it does

Type a slash command in a channel and the bot reads the messages posted since its previous summary, asks the model for a short, light-hearted recap, and posts that recap in the channel for everyone. The first time it runs in a channel there is no previous summary, so it starts from the most recent messages it can fetch (up to 1,000).

| Command | What it does |
| --- | --- |
| `/gist` | Summarises the channel's messages since the bot's last post there. Takes no arguments. |
| `/summarize` | An alias for `/gist`; it calls the same handler and behaves identically. |

For either command:

- The person who ran it gets a private confirmation that the request was received.
- Thread replies are included, placed directly after the message they reply to.
- The summary is posted as a normal channel message. If there is an earlier summary, the new one starts with a link back to it.
- Long conversations are split into chunks of roughly 5,000 tokens. The first chunk's summary is the channel message; each later chunk is summarised with the previous summary as context and posted as a reply in that message's thread.
- If there is nothing new, the bot tells the requester privately instead of calling the model. Errors are also reported privately to the requester.
- Only one summary runs per channel at a time. A second request while one is in progress gets a private "still processing" message.

## How it works

- **Slash command.** Slack delivers `/gist` or `/summarize` over a Socket Mode WebSocket, so the bot needs no public URL. The handler acknowledges straight away and starts the work as a background `asyncio` task.
- **Fetch history.** The bot finds its own most recent message in the channel (`conversations.history`, looking at up to 1,000 messages), then pages through everything from that point on, 200 messages at a time up to a cap of 1,000. Replies for each thread are fetched concurrently with `conversations.replies`, and the bot's own messages are removed.
- **Format.** User IDs, both authors and @mentions inside messages, are resolved to display names with `users.info` (cached in memory), and the messages become a plain `name: text` transcript, split into chunks.
- **Prompt the model.** Each chunk is sent to `llama-3.1-8b-instant` on Groq through the OpenAI Python SDK pointed at Groq's OpenAI-compatible endpoint (temperature 0.7, 30-second timeout, up to 3 retries). The call runs in a worker thread so the bot keeps responding to other commands while it waits.
- **Post the summary.** The result is posted with `chat.postMessage`, with a permalink to the previous summary from `chat.getPermalink`.

## Built with

- Python
- Slack Bolt for Python (async app, Socket Mode)
- Groq, called through the OpenAI Python SDK
- python-dotenv

## Setup

### 1. Create a Slack app

1. Create an app at <https://api.slack.com/apps> ("From scratch") in your workspace.
2. Under **OAuth & Permissions**, add these bot token scopes:

   | Scope | Needed for |
   | --- | --- |
   | `commands` | Receiving the slash commands |
   | `chat:write` | Posting summaries and private confirmations |
   | `channels:history` | Reading messages and threads in public channels |
   | `groups:history` | Reading messages and threads in private channels (only if you use it there) |
   | `users:read` | Looking up display names |

3. Under **Socket Mode**, enable Socket Mode.
4. Under **Basic Information → App-Level Tokens**, create a token with the `connections:write` scope. This is your `SLACK_APP_TOKEN` (starts with `xapp-`).
5. Under **Slash Commands**, create `/gist` and `/summarize`. With Socket Mode enabled, no request URL is needed.
6. Install the app to the workspace and copy the **Bot User OAuth Token** (starts with `xoxb-`). Copy the **Signing Secret** from **Basic Information**.
7. Invite the bot to each channel you want it to summarise: `/invite @your-bot-name`.

### 2. Get a Groq API key

Create a key at <https://console.groq.com/keys>.

### 3. Create a `.env` file

In the project root (`.env` is already in `.gitignore`):

```
SLACK_BOT_TOKEN=xoxb-your-bot-token
SLACK_SIGNING_SECRET=your-signing-secret
SLACK_APP_TOKEN=xapp-your-app-level-token
GROQ_API_KEY=your-groq-api-key
```

### 4. Install and run

Requires Python 3.9 or later.

```
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The bot stays connected for as long as the process runs.

## Limitations and what I'd improve

- **No automated tests.** An earlier version shipped with a renamed variable that broke posting and a type check that silently dropped thread replies; both went unnoticed because nothing exercised the code. I would add tests around message fetching, chunking and `process_gist` with a mocked Slack client.
- **The starting point is inferred, and history is capped.** The bot works out where to start by finding its own most recent message among the channel's latest 1,000, and nothing is stored between runs. At most 1,000 messages are summarised per request; if more are waiting, the oldest are left out. I would store the last summarised timestamp per channel and raise or remove the cap.
- **No handling for Slack rate limits, and state is in memory.** Thread replies are all requested at once with no backoff, and a thread whose fetch fails is skipped without telling the user. The "one summary per channel" guard and the name cache live in the process, so the bot can only run as a single instance. I would add retry with backoff and move the Groq call to the SDK's async client.

## Credits

Built with [sshdopey](https://github.com/sshdopey).
