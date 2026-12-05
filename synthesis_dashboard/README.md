# Hebrew synthesis dashboard

From the repository root, install dependencies with `python -m pip install -r requirements-dashboard.txt`. Run `python -m synthesis_dashboard.server --port 8765 --manifest PATH_TO_PAIRING_CSV` and open `http://127.0.0.1:8765/`. The CSV is the local pilot pairing export. Provide it separately when setting up a fresh checkout. Listening to real clips also requires the local real-audio package in the workspace.

Copy `.env.example` to `.env` and fill `OPENROUTER_API_KEY` and `OPENAI_API_KEY` locally. The dashboard reloads the file without a restart. For `gpt-realtime-mini`, also set `OPENAI_REALTIME_MINI_AUDIO_USD_PER_MILLION` to the verified legacy audio output rate for your account. The other models are available independently.

The local $10 guard reserves funds before every request, serializes paid requests, and retains the reservation when a provider does not report a charge. OpenRouter reported cost, Realtime token-derived cost and Speech estimates are shown separately. This is an application limit for its own ledger. Provider adjustments, external key activity, and models without a provider-side output cap can cause actual charges to differ. Use provider-side spend controls where available.

Start with one clip per model to verify the route. Generated files enter the review queue before approval. Stop pauses dispatch after the in-flight request. Failed or rejected clips require an explicit retry, with at most two attempts per pair. A transport interruption can still be billable.

The manifest records the approval basis. An individual review and a batch approval requested by the dataset owner are recorded separately. Batch approval marks the take accepted and leaves transcript listening verification unconfirmed. The original audio, WAV derivative, sidecar and billing record remain on disk.

`synthetic_dataset/` contains the following.

- `dataset.sqlite3` is the authoritative dataset, attempt ledger, and review state.
- `pairing_input.csv` is the pinned input. `manifest.csv` lists every pair, paths, durations, hashes, and review status.
- `billing.csv` contains every attempt. Amounts in integer columns are in millionths of a dollar, and USD display columns are included.
- `<provider>/<model>/<split>/<pair_id>/take-<id>/` holds source audio, normalized 16 kHz mono WAV, and a JSON sidecar. Paths in the exported synthetic manifest are relative to the dataset folder. Real audio paths are relative to the original workspace.

The dashboard is served on loopback and uses stock voices. API keys, raw audio, and the database are local.
