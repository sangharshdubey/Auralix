"""Tests for ITU-R BS.2076 ADM XML export and FastAPI download endpoint."""

from __future__ import annotations

import io
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from auralix.ai.separator import STAGE1_STEM_NAMES
from auralix.api.app import create_app
from auralix.engine.adm_export import scene_to_adm_xml
from auralix.engine.scene import AudioObject, AuralixScene, Keyframe, Vec3

NS = {"adm": "urn:ebu:metadata-schema:ebuCore_2016"}


def _fake_separator(stereo_audio, sample_rate, model_name, segment_seconds, requested_device, progress_cb):
    progress_cb(50.0, "Stage 1/3: Separating test stems...")
    return {name: (stereo_audio * 0.16).astype(np.float32) for name in STAGE1_STEM_NAMES}, "cpu"


def _fake_tagger(audio, sample_rate):
    return [("Synthesizer", 0.65)]


def _make_wav_bytes(duration_s: float = 1.5, sr: int = 44100) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    data = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)], axis=1)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV")
    return buf.getvalue()


def test_scene_to_adm_xml_structure_and_keyframes() -> None:
    scene = AuralixScene(
        name="ADM Test Scene",
        mode="film",
        objects=[
            AudioObject(
                id="vocals",
                name="Vocals",
                kind="object",
                position=Vec3(x=0.0, y=0.2, z=-1.5),
                gain=1.0,
                size=0.18,
            ),
            AudioObject(
                id="synth",
                name="Synth Pad",
                kind="object",
                position=Vec3(x=-1.5, y=0.4, z=1.0),
                gain=0.85,
                size=0.6,
                keyframes=[
                    Keyframe(time_s=0.0, x=-1.2, y=0.2, z=-1.0),
                    Keyframe(time_s=4.0, x=-1.8, y=0.6, z=0.4),
                    Keyframe(time_s=8.0, x=-1.0, y=0.3, z=1.2),
                ],
            ),
            AudioObject(
                id="ambience",
                name="Ambience",
                kind="bed",
                position=Vec3(x=0.0, y=1.0, z=2.2),
                gain=0.5,
                size=0.95,
            ),
        ],
    )

    xml_str = scene_to_adm_xml(scene, duration_s=12.0)
    root = ET.fromstring(xml_str)

    fmt_ext = root.find(".//adm:audioFormatExtended", NS)
    assert fmt_ext is not None
    assert fmt_ext.attrib.get("version") == "ITU-R_BS.2076-2"

    assert len(root.findall(".//adm:audioProgramme", NS)) == 1
    assert len(root.findall(".//adm:audioContent", NS)) == 1
    assert len(root.findall(".//adm:audioObject", NS)) == 3
    pack_formats = root.findall(".//adm:audioPackFormat", NS)
    channel_formats = root.findall(".//adm:audioChannelFormat", NS)
    assert len(pack_formats) == 3
    assert len(channel_formats) == 3

    # Verify bed vs object ADM type definitions
    pack_types = {p.attrib["audioPackFormatName"]: p.attrib["typeDefinition"] for p in pack_formats}
    assert pack_types["Vocals"] == "Objects"
    assert pack_types["Ambience"] == "DirectSpeakers"

    # Keyframed synth emits 3 audioBlockFormat nodes; static vocals emits 1
    blocks_by_name = {
        cf.attrib["audioChannelFormatName"]: cf.findall("adm:audioBlockFormat", NS)
        for cf in channel_formats
    }
    assert len(blocks_by_name["Vocals"]) == 1
    assert len(blocks_by_name["Synth Pad"]) == 3


def test_adm_xml_api_endpoint(tmp_path: Path) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        cache_dir=tmp_path / "cache",
        eval_dir=tmp_path / "eval",
        separator_backend=_fake_separator,
        tagger_fn=_fake_tagger,
    )
    client = TestClient(app)

    upload = client.post("/api/songs/upload", files={"file": ("demo.wav", _make_wav_bytes(), "audio/wav")})
    assert upload.status_code == 201
    song_id = upload.json()["song_id"]

    # Before separation, no scene exists yet -> 404
    missing = client.get(f"/api/songs/{song_id}/scene/adm.xml")
    assert missing.status_code == 404

    sep = client.post(f"/api/songs/{song_id}/separate?preview=true")
    assert sep.status_code == 202
    job_id = sep.json()["job_id"]

    deadline = time.time() + 10.0
    while time.time() < deadline:
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in ("done", "error"):
            assert st["status"] == "done"
            break
        time.sleep(0.05)

    adm_resp = client.get(f"/api/songs/{song_id}/scene/adm.xml")
    assert adm_resp.status_code == 200
    assert "xml" in adm_resp.headers["content-type"]
    root = ET.fromstring(adm_resp.text)
    assert root.find(".//adm:audioProgramme", NS) is not None
    assert len(root.findall(".//adm:audioObject", NS)) >= 1
    assert len(root.findall(".//adm:audioBlockFormat", NS)) >= 1


def test_adm_xml_inserts_front_midpoint_for_180_deg_move() -> None:
    """Exact 180-deg left->right keyframes emit a front (0 deg) midpoint matching WAV export."""
    scene = AuralixScene(
        name="180 Arc ADM Test",
        objects=[
            AudioObject(
                id="tone",
                name="Tone",
                position={"x": 0.0, "y": 0.0, "z": -1.0},
                keyframes=[
                    Keyframe(time_s=0.0, x=-1.0, y=0.0, z=0.0),
                    Keyframe(time_s=2.0, x=1.0, y=0.0, z=0.0),
                ],
            )
        ],
    )
    xml_text = scene_to_adm_xml(scene, duration_s=2.0)
    root = ET.fromstring(xml_text)
    blocks = root.findall(".//adm:audioChannelFormat/adm:audioBlockFormat", NS)
    assert len(blocks) == 3

    def _pos(block: ET.Element) -> dict[str, float]:
        return {
            p.attrib["coordinate"]: float(p.text or "0")
            for p in block.findall("adm:position", NS)
        }

    p0, p_mid, p1 = _pos(blocks[0]), _pos(blocks[1]), _pos(blocks[2])
    assert p0["azimuth"] == pytest.approx(90.0, abs=0.1)
    assert p_mid["azimuth"] == pytest.approx(0.0, abs=0.1)
    assert p_mid["distance"] == pytest.approx(1.0, abs=0.01)
    assert p1["azimuth"] == pytest.approx(-90.0, abs=0.1)
    assert blocks[1].attrib["rtime"] == "00:00:01.00000"
