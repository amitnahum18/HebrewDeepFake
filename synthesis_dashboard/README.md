# Hebrew synthesis dashboard

[מדריך הפעלה בעברית לענף OpenAI](SETUP_OPENAI_HE.md)

From the repository root, install dependencies with `python -m pip install -r requirements-dashboard.txt`. Run `python -m synthesis_dashboard.server --port 8765` and open `http://127.0.0.1:8765/`. A fresh checkout loads the included [OpenAI pairing queue](openai_pairing_manifest.csv). It contains 87 test requests, 29 per model, with their assigned voices and exact Hebrew transcripts.

If available, the local full pilot manifest takes precedence. To explicitly select a manifest, pass `--manifest PATH_TO_PAIRING_CSV`. When switching manifests after starting a dataset, pass a separate `--data-dir` so the original dataset and budget ledger stay intact. The OpenAI queue supplies the text for synthesis. Listening to authentic recordings also requires the local real-audio package and the full pairing manifest.

Copy `.env.example` to `.env` and fill `OPENAI_API_KEY` for the OpenAI queue. Set `OPENROUTER_API_KEY` only if using an OpenRouter model in the full pilot. The dashboard reloads the file without a restart. For `gpt-realtime-mini`, also set `OPENAI_REALTIME_MINI_AUDIO_USD_PER_MILLION` to the verified legacy audio output rate for your account. The other models are available independently.

The queue is for research on Hebrew synthetic-speech detection. Its transcript excerpts are from [ivrit.ai Crowd Recital](https://huggingface.co/datasets/ivrit-ai/crowd-recital) under the [ivrit.ai v2 license](https://www.ivrit.ai/en/license/). The [pairing explorer](https://amitnahum18.github.io/HebrewDeepFake/) includes source attribution for each excerpt. The queue contains no audio files or source-recording identifiers.

The local $10 guard reserves funds before every request, serializes paid requests, and retains the reservation when a provider does not report a charge. OpenRouter reported cost, Realtime token-derived cost and Speech estimates are shown separately. This is an application limit for its own ledger. Provider adjustments, external key activity, and models without a provider-side output cap can cause actual charges to differ. Use provider-side spend controls where available.

Start with one clip per model to verify the route. Generated files enter the review queue before approval. Stop pauses dispatch after the in-flight request. Failed or rejected clips require an explicit retry, with at most two attempts per pair. A transport interruption can still be billable.

The manifest records the approval basis. An individual review and a batch approval requested by the dataset owner are recorded separately. Batch approval marks the take accepted and leaves transcript listening verification unconfirmed. The original audio, WAV derivative, sidecar and billing record remain on disk.

`synthetic_dataset/` contains the following.

- `dataset.sqlite3` is the authoritative dataset, attempt ledger, and review state.
- `pairing_input.csv` is the pinned input. `manifest.csv` lists every pair, paths, durations, hashes, and review status.
- `billing.csv` contains every attempt. Amounts in integer columns are in millionths of a dollar, and USD display columns are included.
- `<provider>/<model>/<split>/<pair_id>/take-<id>/` holds source audio, normalized 16 kHz mono WAV, and a JSON sidecar. Paths in the exported synthetic manifest are relative to the dataset folder. Real audio paths are relative to the original workspace.

The dashboard is served on loopback and uses stock voices. API keys, raw audio, and the database are local.
