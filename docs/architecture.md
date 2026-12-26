# Auralix — System Architecture & DSP Math

## 1. Block Diagram

```mermaid
flowchart LR
    subgraph Input["Input Audio"]
        A["Stereo / Mono Track<br/>(WAV, FLAC, MP3, OGG, M4A)"]
    end

    subgraph AI["AI Upmixing (Python)"]
        B["Validation +<br/>30s Preview Slice"]
        C["Demucs htdemucs<br/>(CUDA / CPU fallback)"]
        D["SHA-256 Disk Cache"]
        E["Stem Analyzer<br/>(RMS, M/S Width, Centroid)"]
        F["Initial 3D Placement<br/>(auralix-scene JSON)"]
    end

    subgraph DSP["Reference Spatial Engine (Python)"]
        G["Coords + Inverse<br/>Head Rotation"]
        H["MIT KEMAR SOFA<br/>IDW / Nearest Lookup"]
        I["Overlap-Add FFT Conv<br/>+ 1/d + Air Absorption"]
        J["Room Simulation<br/>(Early Refl + Damped IR)"]
        K["Peak Normalization<br/>& 24-bit WAV Export"]
    end

    subgraph API["API Layer (FastAPI)"]
        L["REST Endpoints"]
        M["WebSocket Hub<br/>(/ws/song_id)"]
    end

    subgraph Web["Interactive Web UI (React + TS)"]
        N["3D Stage<br/>(react-three-fiber)"]
        O["Web Audio Engine<br/>(Browser HRTF + A/B)"]
        P["MediaPipe Face Landmarker<br/>/ Phone Gyro + One Euro"]
        Q["Blind A/B Eval<br/>(CSV + Summary Chart)"]
    end

    A --> B --> C --> D --> E --> F
    D --> L
    F --> L
    L --> G --> H --> I --> J --> K
    C -. "progress %" .-> M
    M <--> N
    L <--> O
    D --> O
    P --> O
    P -. "yaw/pitch/roll" .-> M
    K --> Q
```

---

## 2. Coordinate Convention & Custom Object Format (`auralix-scene` v1.0)

### Coordinate Frame
Auralix uses a single, right-handed listener-centric frame shared identically across Python (`auralix/engine/coords.py`), Three.js (`Stage3D.tsx`), Web Audio (`webAudioEngine.ts`), and SOFA `SimpleFreeFieldHRIR`:

| Axis | Direction | Spherical Angle |
| :--- | :--- | :--- |
| **`-Z`** | Forward (nose direction) | `azimuth = 0°`, `elevation = 0°` |
| **`-X`** | Listener's Left | `azimuth = +90°`, `elevation = 0°` |
| **`+X`** | Listener's Right | `azimuth = -90°`, `elevation = 0°` |
| **`+Y`** | Directly Up | `elevation = +90°` |
| **`+Z`** | Directly Behind | `azimuth = +180°`, `elevation = 0°` |

### JSON Schema Example
```json
{
  "format": "auralix-scene",
  "version": "1.0",
  "name": "AI Upmix — track.mp3",
  "hrtf": "mit_kemar",
  "sample_rate": 44100,
  "room": {
    "enabled": true,
    "size": 0.45,
    "damping": 0.5,
    "wet_mix": 0.22
  },
  "objects": [
    {
      "id": "vocals",
      "name": "Vocals",
      "position": { "x": 0.0, "y": 0.34, "z": -1.56 },
      "gain": 1.08,
      "size": 0.18,
      "mute": false,
      "solo": false,
      "color": "#FFB347"
    }
  ]
}
```

Field definitions:
- `id`: unique object identifier (`vocals`, `drums`, `bass`, `guitar`, `piano`, `ambience`, or named residual layers like `mid_synth_1`, `high_percussion`)
- `position`: Cartesian meters (`x, y, z`) around the listener origin
- `gain`: linear amplitude multiplier (`0.0–4.0`)
- `size`: apparent source spread (`0.0` = point source, `1.0` = wide 3-source horizontal cluster up to `±25°`)
- `room`: `enabled`, `size` (`0–1`), `damping` (`0–1`), `wet_mix` (`0–1`)

---

## 3. Plain-Language Explanation of the Core DSP Math

### 3.1 Cartesian to Spherical Angles
Given an object at $(x, y, z)$:
- Distance: $d = \sqrt{x^2 + y^2 + z^2}$
- Horizontal radius: $r = \sqrt{x^2 + z^2}$
- Azimuth: $\theta = \operatorname{atan2}(-x, -z)$ (returns `0°` front, `+90°` left, `-90°` right)
- Elevation: $\phi = \operatorname{atan2}(y, r)$

### 3.2 HRTF Lookup & Inverse-Distance Weighted Interpolation
A **Head-Related Impulse Response (HRIR)** pair $(h_L[n], h_R[n])$ captures how a listener's head, torso, and outer ears filter sound arriving from direction $(\theta, \phi)$ — naturally encoding Interaural Time Difference (**ITD**), Interaural Level Difference (**ILD**), and spectral pinna notches.

To prevent angle wrap-around bugs near `±180°`, every SOFA measurement angle is converted to a 3D unit vector on the sphere and indexed with a `cKDTree`. For any query direction, `idw` mode blends the `k=4` nearest HRIR pairs weighted by inverse squared chord distance:
$$w_i = \frac{1}{d_i^2 + \varepsilon}, \quad \hat{w}_i = \frac{w_i}{\sum_j w_j}, \quad h = \sum_i \hat{w}_i h_i$$

### 3.3 Overlap-Add FFT Convolution
Linear convolution of a mono stem $x[n]$ with an HRIR $h[n]$ simulates listening to that sound from a specific 3D point:
$$y[n] = (x * h)[n] = \sum_k x[k]\,h[n - k]$$
Instead of $O(N \cdot M)$ time-domain multiplies, Auralix splits $x[n]$ into blocks (default `2048` samples), computes fast convolution per block using `scipy.signal.fftconvolve`, and **adds** the overlapping `(M - 1)` tail samples onto the start of the next block. This produces identical output to full-track convolution while staying structurally ready for streaming.

### 3.4 Distance Attenuation & Air Absorption
- **Inverse-distance law:** amplitude drops with $g = d_{\text{ref}} / \max(d, d_{\min})$ (doubling distance cuts amplitude in half, `-6 dB`).
- **Air absorption:** higher frequencies lose energy faster over distance, modeled with a 2nd-order Butterworth low-pass filter whose cutoff drops logarithmically from `18 kHz` (near) to `3 kHz` (far).

### 3.5 Room Acoustics (Early Reflections + Reverb)
A synthetic stereo Room Impulse Response combines:
1. **6 first-order image-source reflections** (left, right, front, back, ceiling, floor) delayed by travel time $t = d / 343\text{ m/s}$ with small interaural offsets for width.
2. **Diffuse exponentially decaying tail** scaled by $e^{-6.908 t / \text{RT}_{60}}$ (since $-\ln(0.001) \approx 6.908$ defines a 60 dB decay) passed through a one-pole damping low-pass filter.

### 3.6 Head-Tracking Inverse Rotation & One Euro Filter
If your head turns by $3\times 3$ rotation matrix $R_{\text{head}}$ (yaw → pitch → roll), every stationary object in the room rotates relative to your ears by the **inverse** (transpose):
$$\mathbf{p}_{\text{listener}} = R_{\text{head}}^T\,\mathbf{p}_{\text{world}}$$
Turning your head `90°` left moves a front (`-Z`) vocalist to your right ear (`+X`).

Before applying rotation, angles pass through a **One Euro Filter**, which dynamically adjusts its cutoff frequency based on angular speed ($f_c = f_{\min} + \beta |\dot{x}|$) — keeping the audio image rock-steady when still and snappy when you turn fast.
