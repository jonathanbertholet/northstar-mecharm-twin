"""Convert the supplied triangle COLLADA assets to MuJoCo-readable OBJ parts.

Scene-node and instance-node transforms and diffuse colours are retained. The
URDF supplies mesh scale, so COLLADA's millimetre unit is not applied twice.
Texture maps and CAD optical materials are not reproduced.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def convert_collada(source: Path, destination: Path) -> list[dict]:
    destination.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(source.read_bytes() + b"northstar-collada-v1").hexdigest()
    manifest_path = destination / f"{source.stem}.json"
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text())
        if cached["signature"] == signature and all((destination / p["file"]).exists() for p in cached["parts"]):
            return cached["parts"]

    root = ET.parse(source).getroot()
    ids = {e.get("id"): e for e in root.iter() if e.get("id")}
    parts = []

    def color(material_id):
        material = ids.get(material_id)
        if material is not None:
            effect = material.find("c:instance_effect", NS)
            if effect is not None:
                diffuse = ids[effect.get("url")[1:]].find(".//c:diffuse/c:color", NS)
                if diffuse is not None:
                    return [float(v) for v in diffuse.text.split()]
        return [0.75, 0.77, 0.8, 1]

    def transform_node(node, parent_matrix, stack):
        identity = node.get("id", str(id(node)))
        if identity in stack:
            raise ValueError(f"Cyclic COLLADA scene in {source}")
        matrix = parent_matrix.copy()
        for element in node:
            tag = element.tag.rsplit("}", 1)[-1]
            if tag not in ("matrix", "translate", "rotate", "scale"):
                continue
            values = np.fromstring(element.text, sep=" ")
            local = np.eye(4)
            if tag == "matrix":
                local = values.reshape(4, 4)
            elif tag == "translate":
                local[:3, 3] = values
            elif tag == "scale":
                local[:3, :3] = np.diag(values)
            else:
                axis = values[:3] / np.linalg.norm(values[:3])
                angle = np.radians(values[3])
                x, y, z = axis
                skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                local[:3, :3] += np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew
            matrix = matrix @ local
        for instance in node.findall("c:instance_geometry", NS):
            geometry = ids[instance.get("url")[1:]]
            mesh = geometry.find("c:mesh", NS)
            bindings = {m.get("symbol"): m.get("target")[1:] for m in instance.findall(".//c:instance_material", NS)}
            if mesh.find("c:polylist", NS) is not None or mesh.find("c:polygons", NS) is not None:
                raise ValueError(f"Expected triangulated source geometry: {source}")
            for primitive in mesh.findall("c:triangles", NS):
                inputs = primitive.findall("c:input", NS)
                vertex_input = next(i for i in inputs if i.get("semantic") == "VERTEX")
                vertices_node = ids[vertex_input.get("source")[1:]]
                positions_input = next(i for i in vertices_node.findall("c:input", NS) if i.get("semantic") == "POSITION")
                positions_source = ids[positions_input.get("source")[1:]]
                accessor = positions_source.find("c:technique_common/c:accessor", NS)
                raw = np.fromstring(ids[accessor.get("source")[1:]].text, sep=" ")
                stride = int(accessor.get("stride", "1"))
                start = int(accessor.get("offset", "0"))
                count = int(accessor.get("count"))
                points = raw[start:start + count * stride].reshape(count, stride)[:, :3]
                points = points @ matrix[:3, :3].T + matrix[:3, 3]
                indices = np.fromstring(primitive.find("c:p", NS).text, sep=" ", dtype=int)
                index_stride = max(int(i.get("offset", "0")) for i in inputs) + 1
                faces = indices.reshape(-1, index_stride)[:, int(vertex_input.get("offset", "0"))].reshape(-1, 3)
                if np.linalg.det(matrix[:3, :3]) < 0:
                    faces = faces[:, ::-1]
                filename = f"{source.stem}_{len(parts):03d}.obj"
                with (destination / filename).open("w") as output:
                    output.write(f"# Converted from {source.name}; coordinates in source mesh units\n")
                    for point in points:
                        output.write("v " + " ".join(f"{v:.10g}" for v in point) + "\n")
                    for face in faces + 1:
                        output.write("f " + " ".join(map(str, face)) + "\n")
                parts.append({"file": filename, "rgba": color(bindings.get(primitive.get("material")))})
        for child in node.findall("c:node", NS):
            transform_node(child, matrix, stack | {identity})
        for instance in node.findall("c:instance_node", NS):
            transform_node(ids[instance.get("url")[1:]], matrix, stack | {identity})

    scene = root.find("c:scene/c:instance_visual_scene", NS)
    for node in ids[scene.get("url")[1:]].findall("c:node", NS):
        transform_node(node, np.eye(4), set())
    if not parts:
        raise ValueError(f"No mesh instances in {source}")
    manifest_path.write_text(json.dumps({"signature": signature, "source": str(source), "parts": parts}, indent=2) + "\n")
    return parts
