# Multilingual Saudi + TurnB/ScanB Voice Assistant

A container-ready Python voice assistant for Arabic, English, and Malayalam. Its browser interface captures the user's microphone with WebRTC, shows live voice state, and plays synthesized speech in the browser. The original Windows terminal interface remains available for local use.

GPT Live Transcribe is the browser speech-to-text engine. The terminal client retains Azure Speech recognition as an automatic fallback, while Azure Speech handles text-to-speech for both clients. A history-aware router sends Saudi-related questions to the existing Saudi assistant and TurnB/ScanB questions to a strictly grounded company RAG path. Saudi answers can use intelligent web search; company answers use only approved Azure AI Search evidence.

## Architecture

```text
Browser microphone
  -> WebRTC media connection negotiated by the Python backend
  -> Azure OpenAI gpt-live-transcribe
  -> transcript events return to the browser data channel
  -> transcript-script language selection (Arabic / English / Malayalam)
  -> per-browser, in-memory conversation history in the container
  -> LLM route + query planner
       -> Saudi path: Azure OpenAI Responses API + model-routed web_search
       -> TurnB/ScanB path:
            -> simple question: one hybrid search
            -> advisory/complex question: standalone + up to four parallel subqueries
            -> BM25 + text-embedding-3-large vector k=50
            -> semantic relevance + weighted RRF + evidence diversity -> top 10
            -> evidence-only Azure OpenAI answer (no web search)
  -> streaming answer in the user's language
  -> Azure Speech MP3 text-to-speech
  -> browser speaker
  -> automatically resume listening

React browser UI
  <- live state and answer events from FastAPI
  -> Start / End session controls

Azure Container Apps (Sweden Central)
  -> Linux AMD64, CPU-only
  -> 1 vCPU / 2 GiB, exactly one always-on replica
  -> HTTPS ingress on container port 8000
```

The production image is a multi-stage build: Node 22 builds the React frontend, then the static bundle is copied into `python:3.11-slim-bookworm`. It intentionally excludes Alpine, CUDA/GPU layers, and full Ubuntu images. Azure keys remain server-side; the browser receives only the WebRTC session response it needs.

The GPT Live session is given the language hints `ar`, `en`, and `ml`, a Saudi-oriented transcription prompt, and low transcription delay. The application selects the answer and TTS locale from the dominant script in the latest transcript. This transcript-based choice also corrects occasional mismatches in recognizer language metadata:

- `ar-SA` — Arabic, using `ar-SA-ZariyahNeural`
- `en-US` — English, using `en-US-SerenaMultilingualNeural` with the `friendly` speaking style
- `ml-IN` — Malayalam, using `ml-IN-SobhanaNeural`

## Requirements

You need:

1. An Azure OpenAI/Foundry resource with a `gpt-live-transcribe` deployment, key, and resource endpoint.
2. An Azure Speech resource and its key plus endpoint (or region), for TTS and STT fallback.
3. A separate or shared Azure OpenAI resource with a Responses-compatible answer-model deployment and web search enabled.
4. For TurnB/ScanB RAG, an Azure AI Search Basic service with one replica, one partition, and semantic ranker enabled.
5. A `text-embedding-3-large` deployment in the answer-model Azure OpenAI resource.
6. Approved, customer-facing TurnB and ScanB documents normalized to UTF-8 Markdown or text.
7. A modern browser with microphone permission. Hosted browser access requires HTTPS, which Container Apps ingress provides.
8. Node.js 22 with npm for local frontend builds, or Docker/ACR Build for the complete container build.

The GPT Live deployment can belong to a different Azure resource than the answer model, so the application keeps their endpoints and keys separate. Do not place keys in source code or commit `.env`.

## Install

Open PowerShell in this folder and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
```

Or install manually:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm install
npm run build
```

## Configure

Copy `.env.example` to `.env`, then fill in the credentials:

```dotenv
# Azure OpenAI GPT Live — primary STT
TRANSCRIPTION_PROVIDER=azure_openai
AZURE_TRANSCRIPTION_API_KEY=...
AZURE_TRANSCRIPTION_ENDPOINT=https://your-gpt-live-resource.cognitiveservices.azure.com
AZURE_TRANSCRIPTION_DEPLOYMENT=gpt-live-transcribe
OPENAI_TRANSCRIPTION_DELAY=low

# Azure Speech — TTS and automatic STT fallback
SPEECH_KEY=...
SPEECH_ENDPOINT=https://your-speech-resource.cognitiveservices.azure.com

# Azure-hosted LLM and intelligent web search
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-openai-resource.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-5.6-sol
AZURE_OPENAI_ROUTER_API_KEY= # optional; blank reuses the main resource key
AZURE_OPENAI_ROUTER_ENDPOINT=https://your-openai-resource.openai.azure.com
AZURE_OPENAI_ROUTER_DEPLOYMENT=gpt-5.6-luna

# TurnB / ScanB RAG
COMPANY_RAG_ENABLED=1
AZURE_SEARCH_ENDPOINT=https://your-search-service.search.windows.net
AZURE_SEARCH_INDEX=turnb-knowledge
AZURE_SEARCH_API_KEY=... # read-only query key
AZURE_SEARCH_SEMANTIC_CONFIGURATION=turnb-semantic
AZURE_SEARCH_VECTOR_DIMENSIONS=3072
AZURE_SEARCH_VECTOR_K=50
COMPANY_RAG_TOP_K=10
COMPANY_MIN_SEMANTIC_SCORE=1.0
COMPANY_MAX_SUBQUERIES=4
COMPANY_SEARCH_FILTER=status eq 'published' and audience eq 'customer-facing'
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-large

WEB_SEARCH_COUNTRY=SA
WEB_SEARCH_CITY=Riyadh
WEB_SEARCH_REGION=Riyadh
WEB_SEARCH_TIMEZONE=Asia/Riyadh
```

`SPEECH_REGION` can be used instead of `SPEECH_ENDPOINT`. Keep both Azure deployment settings equal to their actual deployment names.

Keep `COMPANY_RAG_ENABLED=0` until Search exists and approved documents have been uploaded. The application remains on its original Saudi path while this flag is disabled. The runtime uses a read-only Search query key; never put a Search admin key in `.env`.

If the Azure GPT Live configuration is missing or its connection fails, the program reports the issue and switches that session to Azure Speech STT. To deliberately use only Azure Speech, set `TRANSCRIPTION_PROVIDER=azure_speech`. A direct OpenAI alternative remains supported with `TRANSCRIPTION_PROVIDER=openai`, `OPENAI_API_KEY`, and `OPENAI_TRANSCRIPTION_MODEL`.

The preceding fallback options apply to the terminal client. The container browser path requires `TRANSCRIPTION_PROVIDER=azure_openai` because browser microphone transport uses Azure OpenAI Realtime WebRTC.

Optional transcription tuning:

```dotenv
OPENAI_TRANSCRIPTION_PROMPT=A voice assistant conversation in Saudi Arabia. Speakers may use Saudi Arabic, English, Malayalam, or switch between those languages. Preserve these spellings: TurnB, ScanB, LEAP, MBS, Mohammed bin Salman, and Vision 2030.
OPENAI_TRANSCRIPTION_KEYWORDS=TurnB,ScanB,LEAP,MBS,Mohammed bin Salman,Vision 2030
LOCAL_VAD_RMS_THRESHOLD=450
VISUALIZER_RMS_THRESHOLD=180
LOCAL_VAD_SILENCE_MS=700
```

## Deploy to Azure Container Apps

The checked-in deployment creates these resources in `swedencentral` by default:

- Azure Container Registry Basic, with admin credentials disabled
- a user-assigned managed identity with `AcrPull` (no registry password in the app)
- one Container Apps managed environment
- one externally accessible Container App with 1 vCPU, 2 GiB RAM, `minReplicas: 1`, and `maxReplicas: 1`

Sign in, then build the Linux AMD64 image in ACR and deploy it:

```powershell
az login
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\deploy_container_app.ps1 `
  -SubscriptionId "your-subscription-id" `
  -ResourceGroup "your-resource-group" `
  -RegistryName "yourgloballyuniqueacrname"
```

Add `-EnableCompanyRag` when Azure AI Search is configured and the approved index has been populated. The script imports credentials from the ignored `.env`, validates required settings, performs a remote `linux/amd64` build from the multi-stage `Dockerfile`, deploys `infra/container-app.bicep`, and prints the HTTPS application URL. The resource group is created in Sweden Central if it does not already exist.

You can inspect the deployed service without exposing secrets:

```powershell
az containerapp show `
  --name voice-reply `
  --resource-group "your-resource-group" `
  --query "{url:properties.configuration.ingress.fqdn,cpu:properties.template.containers[0].resources.cpu,memory:properties.template.containers[0].resources.memory,min:properties.template.scale.minReplicas,max:properties.template.scale.maxReplicas}" `
  --output table
```

The app exposes `/health/live` for process liveness and `/health/ready` for configuration readiness. Container Apps uses both probes. If the site will be public beyond a controlled demo, put authentication and request-rate controls in front of it before increasing `maxReplicas`.

## Build and recreate TurnB/ScanB Search

The checked-in index schema and scripts make the Search service disposable. Azure AI Search itself cannot be paused: a Basic service is billed while it exists, even when no questions are being asked. Deleting only the Search service stops that fixed service charge. Keep the local schema, source documents, manifest, and vector snapshot so the same index can be restored later.

### First build

1. Sign in with Azure CLI and provision Basic with exactly one replica and one partition:

```powershell
az login
.\scripts\deploy_search.ps1 `
  -SubscriptionId "your-subscription-id" `
  -ResourceGroup "your-existing-resource-group" `
  -ServiceName "your-globally-unique-search-name" `
  -Location "centralindia"
```

The script enables the standard semantic-ranker plan so the system does not stop after the free 1,000 semantic queries. This is a semantic-feature billing setting; the Search service SKU remains **Basic**. Pass `-SemanticSearchPlan free` during a small test if a hard 1,000 semantic-query monthly cap is acceptable.

2. Put only approved `.md` or `.txt` files in `knowledge/source/`. Copy `knowledge/manifest.example.json` to the ignored `knowledge/manifest.json`, then replace every placeholder and classify every document. No TurnB or ScanB facts are prefilled.

3. Retrieve an admin key temporarily, build embeddings, save the deterministic snapshot, and upload:

```powershell
$env:TURNB_SEARCH_ADMIN_KEY = az search service admin-key list `
  --resource-group "your-existing-resource-group" `
  --search-service-name "your-globally-unique-search-name" `
  --query primaryKey `
  --output tsv

.\.venv\Scripts\python.exe .\scripts\index_company_knowledge.py `
  --search-key $env:TURNB_SEARCH_ADMIN_KEY

Remove-Item Env:TURNB_SEARCH_ADMIN_KEY
```

The generated `knowledge/processed/turnb-chunks.jsonl` contains both approved text and embeddings. It is ignored by Git because it can contain confidential material. Back it up securely. Once `.env` contains the read-only query key printed by the deployment script, set `COMPANY_RAG_ENABLED=1` and run the application.

4. Before a demo, copy `knowledge/golden_queries.example.json` to the ignored `knowledge/golden_queries.json`, replace its placeholder document IDs, and add representative questions from real users. Run the quality gate:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate_company_retrieval.py
```

It fails on a wrong route or when any expected company document is missing from the final top 10. Tune `COMPANY_MIN_SEMANTIC_SCORE` against this set; `1.0` is a conservative starting value, not a universal guarantee.

### Delete after testing

The guarded delete script checks that both the schema and a non-empty vector snapshot exist, shows the exact resource ID, and requires the exact service name before deleting. It deletes the Search service only, not its resource group, Azure OpenAI deployment, Speech resource, or local files.

```powershell
.\scripts\destroy_search.ps1 `
  -SubscriptionId "your-subscription-id" `
  -ResourceGroup "your-existing-resource-group" `
  -ServiceName "your-globally-unique-search-name"
```

Set `COMPANY_RAG_ENABLED=0` while the service does not exist.

### Recreate later without embedding again

Run `deploy_search.ps1` again. When the saved snapshot exists locally, the deployment script automatically restores it into the new index without calling the embedding model. Update the endpoint and printed read-only query key in `.env` afterward. To restore the snapshot manually instead, use:

```powershell
$env:TURNB_SEARCH_ADMIN_KEY = az search service admin-key list `
  --resource-group "your-existing-resource-group" `
  --search-service-name "your-new-or-recreated-search-name" `
  --query primaryKey `
  --output tsv

.\.venv\Scripts\python.exe .\scripts\index_company_knowledge.py `
  --reuse-snapshot `
  --search-endpoint "https://your-new-or-recreated-search-name.search.windows.net" `
  --search-key $env:TURNB_SEARCH_ADMIN_KEY

Remove-Item Env:TURNB_SEARCH_ADMIN_KEY
```

This restore reuses the exact 3,072-dimension vectors and does not call the embedding model. Rebuild the snapshot only when approved source text, metadata, the embedding deployment, or vector dimensions change.

## Run

### Browser interface

Launch the interactive browser interface:

```powershell
.\start_gui.ps1
```

Select **Start** once and speak naturally. The session keeps listening after every answer until it is ended. The central visual indicates what the assistant is doing:

The compact subtitle beneath the state title shows the recognized speech in its original English, Arabic, or Malayalam script, then follows the assistant's actual TTS playback using word timing when available. On the hosted browser path, a long synthesized sentence is divided into compact two-line pages and advanced in proportion to the audio, so every spoken section becomes visible without crowding the interface.

- **Listening** — the green wave remains flat in silence and responds to real microphone activity.
- **Processing** — a blue animation shows that the response is being prepared.
- **Searching** — a violet animation appears when current information is being checked.
- **Speaking** — an amber waveform moves while Azure Speech plays the answer.

Select **End session** to immediately stop listening, cancel any response that is still being generated, stop active speech playback, and clear the temporary memory while leaving the interface open. The next Start begins a completely fresh session. Closing or refreshing the tab ends that browser session and clears its server-side memory; it does not stop the shared container.

### Terminal interface

```powershell
.\.venv\Scripts\python.exe app.py
```

Press Enter once, wait for `Session started`, and speak. Pause naturally to submit the utterance. The terminal displays which transcription provider is active. The recognizer is paused while the assistant speaks, preventing it from hearing its own output, and resumes afterward without another key press.

The assistant answers directly in a natural conversational style. Each reply follows the language of the latest utterance—English, Arabic, or Malayalam—regardless of languages used earlier in the conversation. It changes language only when that latest utterance explicitly asks, for example, “say that in English,” “in Arabic,” or “in Malayalam”; the answer language and Azure TTS voice switch together for that turn. It does not append unsolicited offers or menus of possible follow-ups. For a TurnB advisory request, it asks only the highest-value missing question when that information is genuinely needed, then stops discovery as soon as the supplied context is sufficient.

Press `Q` while listening to end the active session. During an answer, `Q` takes effect after playback. Ending a session clears all temporary conversation memory.

## Test

All protocol construction, speech gating, transcript language selection, fallback behavior, response parsing, memory, streaming, and TTS queue tests run without cloud credentials:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm run build
```

## Behavior and limitations

- Every non-greeting turn is classified with conversation context. Saudi-related questions use the Saudi path. TurnB, ScanB, “your company,” “your product,” and contextual company-advisory questions use the company path. Mixed questions prefer the company path so company claims remain grounded.
- Greeting-only utterances such as “hi,” “namaskaram,” “مرحبا,” and “السلام عليكم” use a deterministic local response before routing. This avoids both model calls and starts TTS immediately; greetings followed by a real request still use the normal routed path.
- Personal introductions are handled as ordinary social conversation: the assistant acknowledges the person and any stated event context instead of offering to rewrite their words unless rewriting was explicitly requested.
- The event deployment is anchored to LEAP 2026 / LEAP x DeepFest 2026 at **RECC Malham**. “Near me” and “nearby” mean that venue; live recommendations are searched from that anchor, raw coordinates are never spoken, and the similarly named exhibition centre on King Abdullah Road is explicitly excluded. Broad questions such as “Tell me about this event” receive a deterministic 40–50-word LEAP 2026 introduction; further event detail is given only when explicitly requested and is capped at 70 words. Participant-roster answers use current web information and always mention professionally that we are also at LEAP 2026 showcasing ScanB, our retail suite.
- Substantive Saudi-route answers target 40–60 spoken words. Greetings, acknowledgements, the fixed out-of-scope response, and brief clarification questions remain naturally shorter and are not padded.
- GPT Live receives `TurnB`, `ScanB`, `LEAP`, `MBS`, `Mohammed bin Salman`, and `Vision 2030` as permanent keyword hints with Saudi-domain context. The backend repairs clear phonetic variants directly and uses the surrounding sentence to disambiguate transcripts such as `turn by` or `scan both` before routing and conversation-memory storage; ordinary navigation and document-scanning instructions remain unchanged.
- TurnB/ScanB retrieval is application-managed agentic retrieval: the planner rewrites contextual questions and decomposes complex advisory questions into a standalone query plus at most four focused subqueries. Each search combines BM25 and a `text-embedding-3-large` vector query (`k=50`), applies Azure semantic ranking, drops candidates below the configurable semantic-score floor, and fetches a 20-candidate fusion pool. Each chunk's strongest semantic relevance remains the primary final-ranking signal, with weighted reciprocal-rank fusion adding a smaller cross-query-support bonus. Exact duplicate removal and section-aware evidence diversity then produce the final top 10 evidence chunks.
- Simple company questions use one search to limit latency and cost. Advisory questions can use multiple parallel searches and adaptive customer discovery: zero questions when the request already contains enough business context, otherwise one brief high-value question at a time, with a hard maximum of three across the session. The limit is not a target; the assistant stops immediately when it can retrieve a useful grounded answer. Company name is optional, the business problem is prioritized, and role is requested only when it would materially change the recommendation.
- Explicit scope questions such as “What all can you help me with?” receive an immediate brief response covering Saudi Arabia, TurnB, ScanB, and business challenges without invoking routing, retrieval, or answer generation. Once an advisory request has sufficient context, the grounded answer is shaped as a compact practical plan with no more than three relevant actions and one sensible starting point.
- Broad introductions such as “What is TurnB?” use one consistent, high-level spoken positioning sentence instead of a service or technology catalogue. Specific capabilities, methodologies, statistics, examples, and case studies stay out of the answer until the visitor explicitly asks for that kind of detail; even an explicit capability answer starts with no more than three plain-language groups.
- Company generation has no web-search tool. It can use only retrieved, published, customer-facing evidence and user-provided context. If no acceptable evidence is retrieved, a deterministic localized “not enough information” reply bypasses the answer model entirely. If evidence is partial or conflicting, the grounded prompt says so instead of inventing capabilities, prices, customers, ROI, performance, certifications, compatibility, or timelines.
- The company implementation uses an application-owned planner rather than Azure AI Search's native Knowledge Agent API. This preserves the exact Saudi/company split, explicit top-10 evidence, and current Responses/TTS streaming pipeline while still providing agentic query decomposition.
- Local speech gating waits for speech, includes short leading audio, and explicitly commits after a natural pause. It reduces unnecessary audio upload and avoids asking the transcription service to identify continuous room silence.
- The browser client uses one WebRTC connection for each active session. The terminal client uses one persistent WebSocket and retains its Azure Speech STT fallback.
- The hosted browser path does not fall back to a server microphone because a container has no access to the user's audio devices. Azure TTS is used by both clients.
- Language selection is deterministic from the returned script because GPT Live Transcribe does not provide detected-language metadata. For heavily code-switched text, the dominant Arabic, Latin, or Malayalam script selects one voice for the full answer.
- Web search uses `tool_choice="auto"` with one tool call per response. The model searches current or changeable topics such as Saudi news, laws, weather, prices, schedules, and public officials; it skips greetings and ordinary memory-based follow-ups. Research is instructed to use no more than four distinct websites, and locally collected source metadata is capped at four sources.
- Known non-fatal Pydantic serializer warnings caused by newer Azure web-search response objects are suppressed; other Python and SDK warnings remain visible.
- The company/Saudi router uses `AZURE_OPENAI_ROUTER_DEPLOYMENT` (`gpt-5.6-luna`) with reasoning disabled. Its endpoint and optional dedicated key come from `AZURE_OPENAI_ROUTER_ENDPOINT` and `AZURE_OPENAI_ROUTER_API_KEY`; a blank router key reuses the main Azure OpenAI client. Both response paths use `AZURE_OPENAI_DEPLOYMENT` (`gpt-5.6-sol`) with Azure priority processing; public web-search answers use no reasoning, while company/Saudi answers use low reasoning.
- The Luna router, public/web answer rules, and company-answer grounding rules use versioned GPT-5.6 explicit prompt-cache keys and a 30-minute cache TTL. Each static developer-rules block ends at an explicit cache breakpoint; the current question, conversation history, resolved company subject, and retrieved company evidence remain after that breakpoint and are never part of the reusable rules prefix.
- `search_context_size="low"`, a 1,600-token response ceiling, streaming text, and sentence-by-sentence TTS balance answer quality with perceived latency.
- The most recent 15 successful turns are kept only in process memory and isolated by browser session ID. Ending or leaving the browser session, `Q` in terminal mode, or process exit clears them.
- Barge-in is not enabled: microphone capture is paused while the assistant speaks.

## Troubleshooting

- **GPT Live 401/403:** check `AZURE_TRANSCRIPTION_API_KEY` against the resource named by `AZURE_TRANSCRIPTION_ENDPOINT`; the key for another Azure OpenAI resource will not work.
- **GPT Live 404:** use the resource-level endpoint from Azure's Keys and Endpoint page and the exact `AZURE_TRANSCRIPTION_DEPLOYMENT` name. The browser uses `/openai/v1/realtime/calls`; the terminal uses `/openai/v1/realtime?intent=transcription`.
- **No microphone input:** allow microphone access for the HTTPS application origin and select the intended browser input device. For terminal mode, confirm the Windows default microphone.
- **Too sensitive or not sensitive enough:** increase or decrease `LOCAL_VAD_RMS_THRESHOLD`. Adjust `LOCAL_VAD_SILENCE_MS` if turns commit too quickly or slowly.
- **Azure OpenAI 401/403:** recheck the Azure endpoint/key and confirm web search is enabled.
- **Deployment not found:** `AZURE_OPENAI_DEPLOYMENT` and `AZURE_OPENAI_ROUTER_DEPLOYMENT` must be Azure deployment names, not only underlying model names.
- **Detailed errors:** set `VOICE_DEMO_DEBUG=1`, rerun, and inspect the traceback without sharing credentials.

## References

- [OpenAI Realtime transcription](https://developers.openai.com/api/docs/guides/realtime-transcription)
- [OpenAI Realtime WebSocket](https://developers.openai.com/api/docs/guides/realtime-websocket)
- [Azure OpenAI Realtime WebSocket and transcription](https://learn.microsoft.com/azure/foundry/openai/how-to/realtime-audio-websockets)
- [Azure Responses API web search](https://learn.microsoft.com/azure/foundry/openai/how-to/web-search)
- [Azure Speech language and voice support](https://learn.microsoft.com/azure/ai-services/speech-service/language-support?tabs=stt-tts)
