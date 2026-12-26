"""Open ITU-R BS.2076 Audio Definition Model (ADM) XML metadata exporter.

Produces a clean, standards-compliant ``axml`` XML document describing the
Auralix scene (``audioProgramme``, ``audioContent``, ``audioObject``,
``audioPackFormat``, ``audioChannelFormat``, and time-coded ``audioBlockFormat``
positions) so scenes can be inspected by open spatial audio tools.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from xml.dom import minidom

from auralix.engine.coords import cartesian_to_spherical
from auralix.engine.scene import AuralixScene


def _fmt_timecode(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60.0
    return f"{hrs:02d}:{mins:02d}:{secs:08.5f}"


def scene_to_adm_xml(scene: AuralixScene, duration_s: float = 30.0) -> str:
    """Serialize an ``AuralixScene`` to pretty-printed ITU-R BS.2076 ADM XML."""
    root = ET.Element(
        "ebuCoreMain",
        attrib={
            "xmlns": "urn:ebu:metadata-schema:ebuCore_2016",
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        },
    )
    core_meta = ET.SubElement(root, "coreMetadata")
    fmt = ET.SubElement(core_meta, "format")
    fmt_ext = ET.SubElement(fmt, "audioFormatExtended", attrib={"version": "ITU-R_BS.2076-2"})

    prog = ET.SubElement(
        fmt_ext,
        "audioProgramme",
        attrib={
            "audioProgrammeID": "APR_1001",
            "audioProgrammeName": scene.name,
            "start": "00:00:00.00000",
            "end": _fmt_timecode(max(0.1, float(duration_s))),
        },
    )
    content_id = "ACO_1001"
    ET.SubElement(prog, "audioContentIDRef").text = content_id

    content = ET.SubElement(
        fmt_ext,
        "audioContent",
        attrib={"audioContentID": content_id, "audioContentName": f"{scene.mode.title()} Mix"},
    )
    ET.SubElement(content, "dialogue", attrib={"nonDialogueContentKind": "0"}).text = (
        "1" if scene.mode in ("podcast", "film") else "0"
    )

    for idx, obj in enumerate(scene.objects, start=1):
        ao_id = f"AO_{1000 + idx}"
        apf_id = f"AP_0003{idx:04x}"
        acf_id = f"AC_0003{idx:04x}"
        atu_id = f"ATU_{idx:08x}"

        ET.SubElement(content, "audioObjectIDRef").text = ao_id

        ao = ET.SubElement(
            fmt_ext,
            "audioObject",
            attrib={
                "audioObjectID": ao_id,
                "audioObjectName": obj.name,
                "start": "00:00:00.00000",
                "duration": _fmt_timecode(max(0.1, float(duration_s))),
            },
        )
        ET.SubElement(ao, "gain", attrib={"gainUnit": "linear"}).text = f"{obj.gain:.4f}"
        ET.SubElement(ao, "audioPackFormatIDRef").text = apf_id
        ET.SubElement(ao, "audioTrackUIDRef").text = atu_id

        type_label = "DirectSpeakers" if obj.kind == "bed" else "Objects"
        type_def = "0001" if obj.kind == "bed" else "0003"
        apf = ET.SubElement(
            fmt_ext,
            "audioPackFormat",
            attrib={
                "audioPackFormatID": apf_id,
                "audioPackFormatName": obj.name,
                "typeDefinition": type_label,
                "typeLabel": type_def,
            },
        )
        ET.SubElement(apf, "audioChannelFormatIDRef").text = acf_id

        acf = ET.SubElement(
            fmt_ext,
            "audioChannelFormat",
            attrib={
                "audioChannelFormatID": acf_id,
                "audioChannelFormatName": obj.name,
                "typeDefinition": type_label,
                "typeLabel": type_def,
            },
        )

        # Write keyframed blocks when present, otherwise one static block
        if obj.keyframes:
            kfs = sorted(obj.keyframes, key=lambda k: k.time_s)
            for b_idx, kf in enumerate(kfs, start=1):
                end_t = kfs[b_idx].time_s if b_idx < len(kfs) else max(kf.time_s + 0.1, float(duration_s))
                sph = cartesian_to_spherical(kf.x, kf.y, kf.z)
                abf = ET.SubElement(
                    acf,
                    "audioBlockFormat",
                    attrib={
                        "audioBlockFormatID": f"AB_0003{idx:04x}_{b_idx:08x}",
                        "rtime": _fmt_timecode(kf.time_s),
                        "duration": _fmt_timecode(max(0.01, end_t - kf.time_s)),
                    },
                )
                ET.SubElement(abf, "position", attrib={"coordinate": "azimuth"}).text = f"{sph.azimuth_deg:.2f}"
                ET.SubElement(abf, "position", attrib={"coordinate": "elevation"}).text = f"{sph.elevation_deg:.2f}"
                ET.SubElement(abf, "position", attrib={"coordinate": "distance"}).text = f"{sph.distance_m:.3f}"
                ET.SubElement(abf, "width").text = f"{obj.size * 100:.1f}"
        else:
            sph = cartesian_to_spherical(obj.position.x, obj.position.y, obj.position.z)
            abf = ET.SubElement(
                acf,
                "audioBlockFormat",
                attrib={
                    "audioBlockFormatID": f"AB_0003{idx:04x}_00000001",
                    "rtime": "00:00:00.00000",
                    "duration": _fmt_timecode(max(0.1, float(duration_s))),
                },
            )
            ET.SubElement(abf, "position", attrib={"coordinate": "azimuth"}).text = f"{sph.azimuth_deg:.2f}"
            ET.SubElement(abf, "position", attrib={"coordinate": "elevation"}).text = f"{sph.elevation_deg:.2f}"
            ET.SubElement(abf, "position", attrib={"coordinate": "distance"}).text = f"{sph.distance_m:.3f}"
            ET.SubElement(abf, "width").text = f"{obj.size * 100:.1f}"

    raw_xml = ET.tostring(root, encoding="utf-8")
    return minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
