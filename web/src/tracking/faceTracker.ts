import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';

export interface RawEulerPose {
  yaw: number;   // degrees, + = looking left
  pitch: number; // degrees, + = looking up
  roll: number;  // degrees, + = tilt right
}

// Primary: exact version-matched local WASM binaries copied from @mediapipe/tasks-vision@1.5.0.
// Fallback: matching 1.5.0 CDN URL.
const LOCAL_WASM_PATH = '/mediapipe/wasm';
const CDN_WASM_PATH = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm';
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

/**
 * Extract yaw, pitch, and roll (degrees) from MediaPipe's column-major 4x4
 * facial transformation matrix.
 *
 * Matrix layout (column-major):
 *   [ m0 m4 m8  m12 ]
 *   [ m1 m5 m9  m13 ]
 *   [ m2 m6 m10 m14 ]
 *   [ m3 m7 m11 m15 ]
 */
export function extractEulerFromMatrix(m: Float32Array | number[]): RawEulerPose {
  const sy = Math.sqrt(m[0] * m[0] + m[1] * m[1]);
  const singular = sy < 1e-6;

  let pitchRad: number;
  let yawRad: number;
  let rollRad: number;

  if (!singular) {
    pitchRad = Math.atan2(m[6], m[10]);
    yawRad = Math.atan2(-m[2], sy);
    rollRad = Math.atan2(m[1], m[0]);
  } else {
    pitchRad = Math.atan2(-m[9], m[5]);
    yawRad = Math.atan2(-m[2], sy);
    rollRad = 0;
  }

  const radToDeg = 180 / Math.PI;
  // Negate yaw so turning left produces +yaw (matching Auralix head-tracking convention)
  return {
    yaw: -yawRad * radToDeg,
    pitch: pitchRad * radToDeg,
    roll: rollRad * radToDeg,
  };
}

async function resolveVisionTasks() {
  try {
    return await FilesetResolver.forVisionTasks(LOCAL_WASM_PATH);
  } catch {
    return FilesetResolver.forVisionTasks(CDN_WASM_PATH);
  }
}

export class WebcamFaceTracker {
  private landmarker: FaceLandmarker | null = null;
  private stream: MediaStream | null = null;
  private rafId: number | null = null;
  private lastVideoTime = -1;
  private running = false;
  private runId = 0;

  async start(
    videoEl: HTMLVideoElement,
    onPose: (pose: RawEulerPose | null, latencyMs: number) => void,
    onStatus: (status: 'starting' | 'locked' | 'no-face' | 'error', message?: string) => void
  ): Promise<void> {
    this.stop();
    const myRunId = ++this.runId;
    onStatus('starting', 'Requesting webcam access...');

    if (!navigator.mediaDevices?.getUserMedia) {
      onStatus('error', 'No webcam API available. Continue without head tracking.');
      return;
    }

    let acquiredStream: MediaStream;
    try {
      acquiredStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 320 }, height: { ideal: 240 }, facingMode: 'user' },
        audio: false,
      });
    } catch {
      if (myRunId !== this.runId) return;
      onStatus('error', 'Webcam unavailable or permission denied. Audio continues without tracking.');
      return;
    }

    // Guard against user clicking Off/Gyro while permission prompt was open
    if (myRunId !== this.runId) {
      acquiredStream.getTracks().forEach((t) => t.stop());
      return;
    }

    this.stream = acquiredStream;
    videoEl.srcObject = acquiredStream;
    await videoEl.play().catch(() => undefined);
    if (myRunId !== this.runId) {
      this.stopStream();
      return;
    }

    onStatus('starting', 'Loading MediaPipe Face Landmarker...');
    try {
      if (!this.landmarker) {
        const vision = await resolveVisionTasks();
        if (myRunId !== this.runId) return;
        this.landmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: MODEL_URL,
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFacialTransformationMatrixes: true,
        });
      }
    } catch {
      if (myRunId !== this.runId) return;
      // Retry on CPU delegate if WebGL delegate fails
      try {
        const vision = await resolveVisionTasks();
        if (myRunId !== this.runId) return;
        this.landmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: 'CPU' },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFacialTransformationMatrixes: true,
        });
      } catch {
        if (myRunId !== this.runId) return;
        this.stop();
        onStatus('error', 'Could not load MediaPipe model (offline or blocked CDN).');
        return;
      }
    }

    if (myRunId !== this.runId || !this.landmarker) return;

    this.running = true;
    this.lastVideoTime = -1;

    const tick = () => {
      if (!this.running || myRunId !== this.runId || !this.landmarker) return;
      this.rafId = requestAnimationFrame(tick);

      if (
        videoEl.readyState < 2 ||
        videoEl.videoWidth === 0 ||
        videoEl.videoHeight === 0 ||
        videoEl.currentTime === this.lastVideoTime
      ) {
        return;
      }
      this.lastVideoTime = videoEl.currentTime;

      try {
        const t0 = performance.now();
        const result = this.landmarker.detectForVideo(videoEl, t0);
        const dtMs = performance.now() - t0;

        const matrix = result.facialTransformationMatrixes?.[0]?.data;
        if (matrix && matrix.length >= 16) {
          onStatus('locked');
          onPose(extractEulerFromMatrix(matrix), dtMs);
        } else {
          onStatus('no-face', 'Center your face in the camera');
          onPose(null, dtMs);
        }
      } catch {
        // Ignore transient MediaPipe frame decode hiccups without breaking UI
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private stopStream(): void {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
  }

  stop(): void {
    this.runId++;
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.stopStream();
  }
}
