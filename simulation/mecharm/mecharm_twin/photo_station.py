"""Geometry for the photographed tabletop picking game, in metres."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


ASSETS = Path(__file__).with_name("harvest_assets")


def vec(values):
    return " ".join(f"{n:.8g}" for n in values)


def box(parent, name, center, half_size, color, *, collision=True):
    return ET.SubElement(parent, "geom", name=name, type="box", pos=vec(center),
                         size=vec(half_size), rgba=vec(color),
                         contype="2" if collision else "0",
                         conaffinity="5" if collision else "0")


def printed_tree(world, assets, tree, fruits):
    x, y, z = tree["position_m"]
    sx, sy, sz = tree.get("stand_center_m", (x,y,z-tree["stand_height_m"]))
    height = tree["stand_height_m"]
    ET.SubElement(world, "geom", name="round_blue_stand", type="cylinder",
                  pos=vec((sx, sy, sz+height/2)), size=vec((tree["stand_radius_m"], height/2)),
                  rgba="0.20 0.49 0.77 1", contype="2", conaffinity="5")
    orientation = {"xyaxes": vec(tree["axes_xy"])} if "axes_xy" in tree else {"euler": vec((0,0,math.radians(tree["yaw_deg"])))}
    body = ET.SubElement(world, "body", name="tree", pos=vec((x,y,z)), **orientation)
    ET.SubElement(assets, "texture", name="panel_print", type="2d", file=str(ASSETS/"tree_print.png"))
    ET.SubElement(assets, "material", name="printed_face", texture="panel_print", specular=".06", shininess=".16")
    ET.SubElement(assets, "mesh", name="panel_shell", file=str(ASSETS/"tree_panel.obj"))
    ET.SubElement(body, "geom", name="printed_panel", type="mesh", mesh="panel_shell",
                  material="printed_face", contype="0", conaffinity="0")
    if "axes_xy" in tree:
        ex, ey = np.reshape(tree["axes_xy"], (2, 3))
        to_local = np.stack((ex, ey, np.cross(ex, ey)))
        for fruit in fruits:
            local = to_local @ (np.array(fruit["position_m"]) - [x, y, z])
            lx, ly, lz = local
            surface = -tree["panel_thickness_m"] / 2
            end = min(surface - .001, ly + fruit["radius_m"] * .77)
            ET.SubElement(body, "geom", name=fruit["name"] + "_mount", type="cylinder",
                          fromto=vec([lx, surface, lz, lx, end, lz]), size=".0022",
                          rgba=".48 .45 .35 1", contype="0", conaffinity="0")
    sections = tree["sections_z_left_right_m"]
    for i, (low, high) in enumerate(zip(sections, sections[1:])):
        z0,l0,r0 = low
        z1,l1,r1 = high
        # One convex trapezoid per horizontal strip preserves the open sides of the trunk.
        vertices = [(xx,yy,zz) for yy in (-tree["panel_thickness_m"]/2,tree["panel_thickness_m"]/2)
                    for zz,xx in ((z0,l0),(z0,r0),(z1,r1),(z1,l1))]
        mesh = f"panel_strip_{i}"
        ET.SubElement(assets, "mesh", name=mesh, vertex=vec(np.ravel(vertices)))
        ET.SubElement(body, "geom", name=mesh, type="mesh", mesh=mesh, rgba="0 0 0 0", group="3",
                      contype="2", conaffinity="5")


def cutting_mat(world, assets, mat):
    x,y,z = mat["center_m"]
    a,b,c = mat["half_size_m"]
    box(world,"mat_base",(x,y,z),(a,b,c),(.055,.078,.26,1))
    ET.SubElement(assets,"texture",name="ruler_grid",type="2d",file=str(ASSETS/"mat.png"))
    ET.SubElement(assets,"material",name="grid_ink",texture="ruler_grid",specular=".03")
    vertices = [(xx, yy, zz) for zz in (0,-.00015) for xx, yy in ((-a,-b),(a,-b),(a,b),(-a,b))]
    indices = "0 1 2 0 2 3 4 6 5 4 7 6 4 5 1 4 1 0 5 6 2 5 2 1 6 7 3 6 3 2 7 4 0 7 0 3"
    ET.SubElement(assets,"mesh",name="mat_face",vertex=vec(np.ravel(vertices)),
                  face=indices,texcoord="0 0 1 0 1 1 0 1 0 0 1 0 1 1 0 1",facetexcoord=indices)
    ET.SubElement(world,"geom",name="mat_print",type="mesh",mesh="mat_face",material="grid_ink",
                  pos=vec((x,y,z+c+.00004)),contype="0",conaffinity="0")


def slotted_crate(body, basket):
    x,y,h = basket["inner_half_size_m"]
    w = basket["wall_m"]
    col = basket["rgba"]
    name = basket["name"]
    box(body,name+"_floor",(0,0,w/2),(x+w,y+w,w/2),col)
    # Continuous lower wall and rim, with narrow vents and a central handhold in between.
    for side in (-1,1):
        for along_x in (True,False):
            half = x if along_x else y
            fixed = side*((y if along_x else x)+w/2)
            prefix = f"{name}_{'end' if along_x else 'side'}_{side}"
            def bar(label, start, end, lower, upper, depth=w):
                middle = (start+end)/2
                pos = (middle,fixed,(upper+lower)/2) if along_x else (fixed,middle,(upper+lower)/2)
                size = ((end-start)/2,depth/2,(upper-lower)/2) if along_x else (depth/2,(end-start)/2,(upper-lower)/2)
                box(body,prefix+label,pos,size,col)
            bar("_base",-half,half,0,h*.48)
            bar("_rim",-half-w/2,half+w/2,h*1.77,h*2,w*1.7)
            bar("_band",-half,half,h*.86,h*1.07,w*1.2)
            bar("_panel",-half*.62,half*.62,h*.45,h*1.18)
            for i,(l,r) in enumerate([(-1,-.93),(-.86,-.80),(-.73,-.67),(-.60,-.34),(.34,.60),(.67,.73),(.80,.86),(.93,1)]):
                bar(f"_rib{i}",half*l,half*r,h*.46,h*1.78)


def toy_fruit(body, assets, fruit):
    """Turn a tabletop toy profile around its axis, retaining a simple suction contact proxy."""
    kind = fruit["kind"]
    radius = fruit["radius_m"]
    name = fruit["name"]
    # (height, radius) normalized to the widest cross-section.
    profiles = {
        "apple":[(-.93,.03),(-.94,.52),(-.84,.77),(-.63,.93),(-.34,.99),
                 (.35,1),(.72,.93),(.9,.76),(.94,.53),(.87,.24),(.77,.03)],
        "pear":[(-1.23,.03),(-1.22,.55),(-1.12,.84),(-.9,.98),(-.64,1),
                (-.34,.93),(.15,.74),(.60,.59),(.95,.50),(1.14,.36),(1.2,.03)],
        "orange":[(-math.cos(t),max(.025,math.sin(t))) for t in np.linspace(0,math.pi,19)]
    }
    profile = profiles[kind]
    verts=[]; faces=[]; n=44
    for z,r in profile:
        for i in range(n):
            angle=2*math.pi*i/n
            bulge=(1+.025*math.cos(5*angle)*abs(z)) if kind=="apple" else 1
            verts.extend([radius*r*math.cos(angle)*bulge,radius*r*math.sin(angle)*bulge,radius*z])
    for j in range(len(profile)-1):
        for i in range(n):
            k=j*n+i; following=j*n+(i+1)%n
            faces.extend([k,following,following+n,k,following+n,k+n])
    for i in range(1,n-1):
        top=(len(profile)-1)*n
        faces.extend([0,i+1,i,top,top+i,top+i+1])
    mesh=name+"_toy"
    ET.SubElement(assets,"mesh",name=mesh,vertex=vec(verts),face=" ".join(map(str,faces)))
    frame=ET.SubElement(body,"frame",euler=vec((0,math.radians(fruit["tilt_deg"]),0)))
    # Surface is used directly for collision and suction distance.
    ET.SubElement(frame,"geom",name=name+"_surface",type="mesh",mesh=mesh,
                  rgba=vec(fruit["rgba"]),contype="4",conaffinity="7")
    cord=(.03,.30,.13,1) if kind=="orange" else (.055,.033,.019,1)
    start=np.array([0,0,profile[-1][0]])*radius
    pts=[start,start+radius*np.array([.04,0,.4]),start+radius*np.array([.30,-.04,.89]),
         start+radius*np.array([.44,.02,1.28])]
    for i,(p,q) in enumerate(zip(pts,pts[1:])):
        ET.SubElement(frame,"geom",name=f"{name}_cord_{i}",type="capsule",fromto=vec([*(start+(p-start)*fruit.get("cord_scale",1)),*(start+(q-start)*fruit.get("cord_scale",1))]),
                      size=".00072",rgba=vec(cord),contype="0",conaffinity="0")


def scene_fruits(config):
    """Allocate loose props separately so an episode can reuse the compiled model."""
    fruits = list(config["fruits"])
    settings = config.get("basket_contents", {})
    for i, item in enumerate(settings.get("examples", [])):
        for slot in range(settings.get("max_per_basket", 1)):
            # The base XML and unrandomized resets start with empty crates.
            pos = [1.5 + .12 * i, .12 * slot, -1]
            name = f"loose_{item['basket']}_{slot + 1}"
            fruits.append({**item, "name": name, "role": "preload", "slot": slot,
                           "tilt_deg": 0, "position_m": pos})
    return fruits


HOSE_SEGMENTS = 18


def hose_curve(bottom, fitting):
    """Approximate the photographed hanging tube by a smooth curve to the moving tool."""
    bottom, fitting = np.asarray(bottom), np.asarray(fitting)
    u = np.linspace(0, 1, HOSE_SEGMENTS + 1)[:, None]
    c1 = bottom + [-.016, -.010, -.010]
    c2 = fitting + [-.085, -.028, -.20]
    return (1-u)**3 * bottom + 3*(1-u)**2*u*c1 + 3*(1-u)*u**2*c2 + u**3*fitting


def pump_tether(root, world, settings):
    """The wire and air line are visual only. They apply no forces to the tool."""
    leads = np.array(settings["lead_path_m"])
    for j, color in enumerate(((.25,.13,.06,1), (.88,.30,.11,1), (.93,.75,.22,1), (.81,.80,.71,1))):
        offset = np.array([-.0006, .0007, .00035]) * j
        for i, (start, end) in enumerate(zip(leads, leads[1:])):
            ET.SubElement(world, "geom", name=f"pump_wire_{j}_{i}", type="capsule",
                          fromto=vec(np.r_[start+offset, end+offset]), size=".00057",
                          rgba=vec(color), contype="0", conaffinity="0")
    tendon = ET.SubElement(root, "tendon")
    line = ET.SubElement(tendon, "spatial", name="vacuum_hose", width=".00165", rgba=".78 .76 .71 .83")
    route = [*settings["hose_return_m"], *hose_curve(settings["low_point_m"], settings["reference_fitting_m"])[:-1]]
    for i, point in enumerate(route):
        name = f"hose_point_{i}"
        ET.SubElement(world, "site", name=name, pos=vec(point), size=".0001", rgba="0 0 0 0")
        ET.SubElement(line, "site", site=name)
    ET.SubElement(line, "site", site="hose_fitting")
