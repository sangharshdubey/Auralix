# Deploy Auralix Online: Cloudflare Pages + Official Kaggle API (No Tunnels)

This setup gives you a **permanent public HTTPS website link** for the full Auralix 3D Studio UI — **100% Kaggle ToS-safe** (zero `ngrok`, zero `cloudflared` tunnels inside Kaggle, zero risk to your Kaggle account).

## Architecture

```text
Browser (Any Phone / PC)
   │  HTTPS
   ▼
Cloudflare Pages (web/dist)        <-- Free static HTTPS hosting (webcam & phone gyro work!)
   │  REST + WebSocket (VITE_API_BASE_URL)
   ▼
Lightweight API Relay (Dockerfile.relay on Render / Fly.io / Railway)
   │  Official Kaggle REST/CLI API (KAGGLE_API_TOKEN or KAGGLE_USERNAME + KAGGLE_KEY)
   ▼
Private Kaggle GPU Batch Notebook  <-- Runs exact same Auralix engine (htdemucs_6s + PANNs)
```

> **Honest Tradeoffs:**
> - Zero tunnels and zero Kaggle ToS risk.
> - **Kaggle T4 GPU queues can take 5+ minutes** (and Kaggle CPU fallback works reliably when queues are busy).
> - API Relay needs persistent/writable disk for uploaded songs, cached stems, and `results.csv` (or expect ephemeral files to reset on free-tier container restarts).

---

## Step 1 — Deploy the Lightweight API Relay (`Dockerfile.relay`)
Deploy this repository to **Render**, **Fly.io**, or **Railway** using `Dockerfile.relay` (CPU-only, no PyTorch/CUDA bloat — installs `.[api,cloud]`, `ffmpeg`, and downloads the MIT KEMAR SOFA HRTF automatically):

1. Set **Dockerfile Path** to `Dockerfile.relay`.
2. Add **server environment secrets** (never commit them, never put them in `web/`):
   - Either `KAGGLE_API_TOKEN` (modern `KGAT_...` token), **or**
   - `KAGGLE_USERNAME` + `KAGGLE_KEY`.
3. Copy your deployed HTTPS API URL (e.g. `https://auralix-relay.onrender.com`).
4. Verify `GET https://auralix-relay.onrender.com/api/health` and `GET .../api/cloud/status` return `ok` / `configured: true`.

---

## Step 2 — Deploy the Frontend to Cloudflare Pages
1. Go to **Cloudflare Dashboard → Workers & Pages → Create → Pages → Connect to Git**.
2. Select **`sangharshdubey/Auralix`** (`main` branch).
3. Configure build settings:
   - **Root directory:** `web`
   - **Build command:** `npm run build`
   - **Build output directory:** `dist`
4. Add environment variable:
   - **`VITE_API_BASE_URL`** = `https://auralix-relay.onrender.com` *(your Step 1 URL, no trailing slash)*
5. Click **Save and Deploy**. Cloudflare gives you a permanent HTTPS link like `https://auralix.pages.dev`.

Because Cloudflare Pages serves over **HTTPS**, both **MediaPipe webcam head tracking** and **mobile gyroscope (`/?mode=gyro&song=<song_id>`)** work natively on phones and desktops.

---

## Step 3 — Using Cloud Mode on the Website
1. Open your Cloudflare Pages URL.
2. Upload a song.
3. Toggle **Cloud Mode (Kaggle)** ON in the left panel before clicking **Separate**.
4. The API relay packages the song + engine code into private Kaggle datasets, waits for them to be ready, dispatches the private Kaggle batch notebook via the official Kaggle API, verifies SHA-256 checksums, downloads the separated stems, and loads them into the 3D Studio.

---

## Local Development Unchanged
Leave `VITE_API_BASE_URL` unset (or blank) locally — Vite's proxy (`web/vite.config.ts`) continues forwarding `/api` and `/ws` straight to `http://127.0.0.1:8000`.
