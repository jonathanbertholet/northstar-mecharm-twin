"""Build a sourced robot and an explicitly approximate, editable station."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from . import photo_station
from .assets import convert_collada

WORKSPACE = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent
SOURCE = PACKAGE / "robot_assets"
OUTPUT = WORKSPACE / "data/mecharm_twin"
JOINT_KEYS = [f"joint{i}.pos" for i in range(1, 7)]
JOINT_NAMES = ["joint1_to_base", "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3", "joint5_to_joint4", "joint6_to_joint5"]


def fmt(values):
    return " ".join(f"{float(v):.10g}" for v in values)


def load_station(path=None):
    config = json.loads(Path(path or PACKAGE / "station.json").read_text(encoding="utf-8"))
    if config["fps"] != 30 or (config["camera"]["height"], config["camera"]["width"]) != (480, 640):
        raise ValueError("The linked dataset expects 30 Hz and 640×480 images")
    if config["camera"]["name"] != "standing_cam":
        raise ValueError("The linked dataset camera is named standing_cam")
    limits = np.asarray(config["joint_limits_deg"], dtype=float)
    offsets = np.asarray(config["joint_zero_offsets_deg"], dtype=float)
    if limits.shape != (6, 2) or offsets.shape != (6,) or not np.isfinite(limits).all() or not np.isfinite(offsets).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Provide six finite joint limits and zero offsets")
    if config["control"]["mode"] not in ("adapter", "direct"):
        raise ValueError("control.mode must be adapter or direct")
    if config["target_basket"] not in {b["name"] for b in config["baskets"]}:
        raise ValueError("target_basket must identify a basket")
    if not any(f["kind"] == "apple" for f in config["fruits"]):
        raise ValueError("The harvesting task needs at least one apple")
    contents = config.get("basket_contents")
    if contents:
        if contents.get("max_per_basket", 1) not in (1, 2):
            raise ValueError("Each crate has one or two supported preload positions")
        if not 0 <= contents["probability_per_basket"] <= 1:
            raise ValueError("probability_per_basket must be between zero and one")
        names = [entry["basket"] for entry in contents["examples"]]
        if len(set(names)) != len(names) or not set(names) <= {b["name"] for b in config["baskets"]}:
            raise ValueError("Each preload entry must identify a distinct existing basket")
    return config


def camera_axes(position, target, up=(0, 0, 1)):
    # MuJoCo cameras look along local -Z; local +Y is image up.
    backward = np.asarray(position, float) - np.asarray(target, float)
    backward /= np.linalg.norm(backward)
    right = np.cross(up, backward)
    right /= np.linalg.norm(right)
    return np.concatenate([right, np.cross(backward, right)])


def build_scene(config, output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    urdf_path = SOURCE / "mecharm_270_m5.urdf"
    robot = ET.parse(urdf_path).getroot()
    links = {e.get("name"): e for e in robot.findall("link")}
    children = {}
    for joint in robot.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    root = ET.Element("mujoco", model="MechArm270 / procedural apple-picking station")
    ET.SubElement(root, "compiler", angle="radian", eulerseq="XYZ", autolimits="true", inertiafromgeom="false", fusestatic="false")
    ET.SubElement(root, "option", timestep=str(config["timestep_s"]), integrator="implicitfast", gravity="0 0 -9.81", iterations="80")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    ET.SubElement(visual, "headlight", ambient="0.4 0.4 0.4", diffuse="0.6 0.6 0.6", specular="0.15 0.15 0.15")
    ET.SubElement(root, "statistic", center="0 -0.05 0.16", extent="0.7")
    default = ET.SubElement(root, "default")
    dynamics = config["dynamics"]
    ET.SubElement(default, "joint", damping=str(dynamics["joint_damping"]), armature=str(dynamics["joint_armature"]))
    ET.SubElement(default, "geom", friction=fmt(dynamics["fruit_friction"]), solref="0.01 1", solimp="0.95 0.99 0.001")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "texture", name="sky", type="skybox", builtin="gradient", rgb1="0.6 0.7 0.8", rgb2="0.91 0.93 0.95", width="512", height="2048")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", name="key_light", pos="0.1 -0.3 1", dir="0 0 -1", diffuse=".46 .46 .46")
    ET.SubElement(world, "light", name="fill_light", pos="-0.4 0.3 0.6", diffuse=".48 .48 .48", castshadow="false")
    table = config["table"]
    ET.SubElement(world, "geom", name="table", type="box", pos=fmt(table["position_m"]),
                  euler=fmt((0, 0, np.radians(table.get("yaw_deg", 0)))), size=fmt(table["half_size_m"]),
                  rgba="0.87 0.86 0.83 1" if "mat" in config else "0.63 0.57 0.45 1", contype="2", conaffinity="5")
    if "mat" in config:
        photo_station.cutting_mat(world, assets, config["mat"])
    camera = config["camera"]
    camera_attrs = dict(name="standing_cam", pos=fmt(camera["position_m"]), xyaxes=fmt(camera_axes(camera["position_m"], camera["look_at_m"], camera.get("up_world", [0,0,1]))), resolution="640 480")
    if camera["intrinsics_fx_fy_cx_cy"] is None:
        camera_attrs["fovy"] = str(camera["fovy_deg"])
    else:
        fx, fy, cx, cy = camera["intrinsics_fx_fy_cx_cy"]
        camera_attrs.update(sensorsize="1 1", focalpixel=fmt([fx, fy]), principalpixel=fmt([319.5 - cx, 239.5 - cy]))
    ET.SubElement(world, "camera", **camera_attrs)
    for name, view in config.get("inspection_cameras", {}).items():
        axes = camera_axes(view["position_m"], view["look_at_m"], view["up_world"])
        ET.SubElement(world, "camera", name=name, pos=fmt(view["position_m"]), xyaxes=fmt(axes),
                      fovy=str(view["fovy_deg"]), resolution="1400 1050")
    source_hashes = {str(urdf_path.relative_to(WORKSPACE)): hashlib.sha256(urdf_path.read_bytes()).hexdigest()}

    def add_link(parent, name, joint=None):
        attrs = {"name": name}
        if joint is not None:
            origin = joint.find("origin")
            if origin is not None:
                attrs.update(pos=origin.get("xyz", "0 0 0"), euler=origin.get("rpy", "0 0 0"))
        if name == "pump_box" and "pump_box" in config:
            # This tethered enclosure can be placed independently of the arm.
            pump = config["pump_box"]
            parent = world
            attrs = {"name": name, "pos": fmt(pump["position_m"]),
                     "euler": fmt((0, np.pi, np.radians(pump["yaw_deg"])))}
        if name == "base" and "robot_base" in config:
            base = config["robot_base"]
            attrs.update(pos=fmt(base["position_m"]), euler=fmt((0,0,np.radians(base["yaw_deg"]))))
        body = ET.SubElement(parent, "body", **attrs)
        if joint is not None and joint.get("type") == "revolute":
            index = JOINT_NAMES.index(joint.get("name"))
            limits = np.radians(np.asarray(config["joint_limits_deg"][index]) + config["joint_zero_offsets_deg"][index])
            ET.SubElement(body, "joint", name=joint.get("name"), axis=joint.find("axis").get("xyz"), range=fmt(limits))
            mass = dynamics["link_masses_kg"][index]
            ET.SubElement(body, "inertial", pos="0 0 0", mass=str(mass), diaginertia=fmt([mass * 0.0025] * 3))
        if name == "pump_head":
            mass = dynamics["pump_head_mass_kg"]
            ET.SubElement(body, "inertial", pos="0 0 0", mass=str(mass), diaginertia=fmt([mass * 0.0004] * 3))
            ET.SubElement(body, "site", name="suction_tip", pos=fmt(config["suction"]["tip_position_in_pump_head_m"]), size="0.003", rgba="0 0 0 0")
            if "tether" in config:
                ET.SubElement(body, "site", name="hose_fitting", pos=fmt(config["tether"]["head_fitting_m"]),
                              size=".0001", rgba="0 0 0 0")
            if config.get("tool_tag"):
                ET.SubElement(assets, "texture", name="tool_print", type="2d", file=str(photo_station.ASSETS / "tool_tag.png"))
                ET.SubElement(assets, "material", name="tool_sticker", texture="tool_print", specular=".02")
                ET.SubElement(assets, "mesh", name="tool_label", file=str(photo_station.ASSETS / "tool_tag.obj"))
                ET.SubElement(body, "geom", name="tool_fiducial", type="mesh", mesh="tool_label",
                              material="tool_sticker", rgba="1 1 1 0", contype="0", conaffinity="0")
            ET.SubElement(body, "geom", name="suction_probe", type="sphere", pos=fmt(config["suction"]["tip_position_in_pump_head_m"]), size="0.003", rgba="0 0 0 0", contype="0", conaffinity="0", mass="0")
        for item in links[name].findall("visual"):
            mesh = item.find("geometry/mesh")
            source = SOURCE / "meshes" / Path(mesh.get("filename")).name
            source_hashes[str(source.relative_to(WORKSPACE))] = hashlib.sha256(source.read_bytes()).hexdigest()
            origin = item.find("origin")
            for i, part in enumerate(convert_collada(source, output / "meshes")):
                mesh_name = f"{name}_{i}"
                ET.SubElement(assets, "mesh", name=mesh_name, file=str((output / "meshes" / part["file"]).resolve()), scale=mesh.get("scale", "1 1 1"))
                pos = origin.get("xyz", "0 0 0")
                color = part["rgba"]
                if "pump_box" in config:
                    if name == "pump_box":
                        pos = "0 0 0"
                    color = {"base": (.20,.20,.21,1), "pump_box": (.88,.85,.77,1),
                             "pump_head": (.88,.85,.79,1)}.get(name, (.61,.61,.60,1))
                ET.SubElement(body, "geom", name=f"{mesh_name}_geom", type="mesh", mesh=mesh_name, pos=pos, euler=origin.get("rpy", "0 0 0"), rgba=fmt(color), contype="1", conaffinity="6", group="2", mass="0")
        for child in children.get(name, []):
            add_link(body, child.find("child").get("link"), child)
        if name == "base" and config.get("base_label"):
            ET.SubElement(assets, "texture", name="base_print", type="2d", file=str(photo_station.ASSETS / "base_label.png"))
            ET.SubElement(assets, "material", name="base_sticker", texture="base_print", specular=".03")
            ET.SubElement(assets, "mesh", name="label_shell", file=str(photo_station.ASSETS / "base_label.obj"))
            ET.SubElement(body, "geom", name="base_label", type="mesh", mesh="label_shell",
                          material="base_sticker", contype="0", conaffinity="0")

    add_link(world, "base")
    if "tether" in config:
        photo_station.pump_tether(root, world, config["tether"])
    tree = config["tree"]
    panel = tree.get("style") == "printed_panel"
    if panel:
        photo_station.printed_tree(world, assets, tree, config["fruits"])
    else:
        tree_body = ET.SubElement(world, "body", name="tree", pos=fmt(tree["position_m"]))
        ET.SubElement(tree_body, "geom", name="trunk", type="cylinder", pos=fmt([0, 0, tree["height_m"] / 2]), size=fmt([tree["trunk_radius_m"], tree["height_m"] / 2]), rgba="0.28 0.15 0.07 1", contype="2", conaffinity="5")
    equality = ET.SubElement(root, "equality")
    for fruit in photo_station.scene_fruits(config):
        name, kind = fruit["name"], fruit["kind"]
        position = np.asarray(fruit["position_m"])
        if not panel:
            branch_start = np.asarray(tree["position_m"]) + [0, 0, min(position[2] + 0.04, tree["height_m"])]
            fruit_top = fruit["radius_m"] * (1.6 if kind == "pear" else 1.0)
            branch_end = position + [0, 0, fruit_top + tree["branch_radius_m"]]
            ET.SubElement(tree_body, "geom", name=f"branch_{name}", type="capsule", fromto=fmt(np.r_[branch_start - tree["position_m"], branch_end - tree["position_m"]]), size=str(tree["branch_radius_m"]), rgba="0.3 0.18 0.07 1", contype="2", conaffinity="5")
            for i in range(tree["leaves_per_branch"]):
                fraction = (i + 1) / (tree["leaves_per_branch"] + 1)
                p = branch_start * (1 - fraction) + branch_end * fraction - tree["position_m"]
                p[0] += (-1) ** i * 0.018
                ET.SubElement(tree_body, "geom", name=f"leaf_{name}_{i}", type="ellipsoid", pos=fmt(p), size="0.025 0.011 0.002", euler=f"0 0 {i * 1.2}", rgba="0.13 0.4 0.09 1", contype="0", conaffinity="0")
        body = ET.SubElement(world, "body", name=name, pos=fmt(position))
        ET.SubElement(body, "freejoint", name=f"{name}_free")
        radius = fruit["radius_m"]
        inertia = 0.4 * fruit["mass_kg"] * radius ** 2
        ET.SubElement(body, "inertial", pos="0 0 0", mass=str(fruit["mass_kg"]), diaginertia=fmt([inertia] * 3))
        if panel:
            photo_station.toy_fruit(body, assets, fruit)
        else:
            geom_attrs = dict(name=f"{name}_surface", rgba=fmt(fruit["rgba"]), contype="4", conaffinity="7")
            if kind == "pear":
                ET.SubElement(body, "geom", type="ellipsoid", size=fmt([radius, radius, radius * 1.2]), **geom_attrs)
                ET.SubElement(body, "geom", name=f"{name}_neck", type="ellipsoid", pos=fmt([0, 0, radius]), size=fmt([radius * 0.6] * 3), rgba=fmt(fruit["rgba"]), contype="4", conaffinity="7")
            else:
                ET.SubElement(body, "geom", type="sphere", size=str(radius), **geom_attrs)
            ET.SubElement(body, "geom", name=f"{name}_stalk", type="capsule", fromto=fmt([0, 0, radius * 0.9, 0, 0, radius * 1.5]), size="0.002", rgba="0.22 0.12 0.04 1", contype="0", conaffinity="0")
        ET.SubElement(body, "site", name=f"{name}_stem", size="0.001", rgba="0 0 0 0")
        ET.SubElement(body, "site", name=f"{name}_grip", size="0.001", rgba="0 0 0 0")
        ET.SubElement(world, "site", name=f"{name}_anchor", pos=fmt(position), size="0.001", rgba="0 0 0 0")
        ET.SubElement(equality, "weld", name=f"stem_{name}", site1=f"{name}_stem", site2=f"{name}_anchor", active="true")
        ET.SubElement(equality, "weld", name=f"grip_{name}", site1="suction_tip", site2=f"{name}_grip", active="false", solref="0.01 1")
    for basket in config["baskets"]:
        name = basket["name"]
        body = ET.SubElement(world, "body", name=f"basket_{name}", pos=fmt(basket["position_m"]))
        if basket.get("style") == "slotted_crate":
            photo_station.slotted_crate(body, basket)
            continue
        x, y, z = basket["inner_half_size_m"]
        wall = basket["wall_m"]
        pieces = [("floor", [0, 0, wall / 2], [x + wall, y + wall, wall / 2]),
                  ("left", [-x - wall / 2, 0, z], [wall / 2, y + wall, z]),
                  ("right", [x + wall / 2, 0, z], [wall / 2, y + wall, z]),
                  ("front", [0, -y - wall / 2, z], [x, wall / 2, z]),
                  ("back", [0, y + wall / 2, z], [x, wall / 2, z])]
        for label, pos, size in pieces:
            ET.SubElement(body, "geom", name=f"basket_{name}_{label}", type="box", pos=fmt(pos), size=fmt(size), rgba=fmt(basket["rgba"]), contype="2", conaffinity="5")
    actuators = ET.SubElement(root, "actuator")
    for i, name in enumerate(JOINT_NAMES):
        limits = np.radians(np.asarray(config["joint_limits_deg"][i]) + config["joint_zero_offsets_deg"][i])
        torque = dynamics["torque_limits_nm"][i]
        ET.SubElement(actuators, "position", name=JOINT_KEYS[i], joint=name, kp=str(dynamics["kp"][i]), kv=str(dynamics["kv"][i]), ctrlrange=fmt(limits), forcerange=fmt([-torque, torque]))
    if panel:
        arm = np.radians(np.array(config["initial_joints_deg"]) + config["joint_zero_offsets_deg"])
        state = list(arm)
        for fruit in photo_station.scene_fruits(config):
            state.extend([*fruit["position_m"], 1, 0, 0, 0])
        ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="photo_station_empty",
                      qpos=fmt(state), ctrl=fmt(arm))
    ET.indent(root)
    path = output / "scene.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    if panel:
        for source in sorted(photo_station.ASSETS.iterdir()):
            source_hashes[str(source.relative_to(WORKSPACE))] = hashlib.sha256(source.read_bytes()).hexdigest()
    (output / "provenance.json").write_text(json.dumps({
        "calibration_status": config["calibration_status"],
        "source_sha256": source_hashes,
        "dataset_repo": "jonathanb582/set_clean_20261203_131039",
        "dataset_revision": "84fb01f73d81f5b30b9c0b4b5b0a14fbc5fcaeb5",
        "preserved": ["URDF joint frames and axes", "mesh vertices and scene transforms", "dataset feature order and image size"],
        "photo_fit": "simulation/mecharm/reference/photo_fit.json" if panel else None,
        "approximated": ["link mass distribution and inertia", "motor gains and torque", "convex-hull contacts and disabled robot self collision", "station geometry, base pose and fruit placements estimated from imagery", "visual cable routing, attachment and suction", "camera placement, optics and lighting"],
        "station": config
    }, indent=2) + "\n")
    return path
