"""
Render four LPQC molecules in publication-quality 3-D using PyMOL.

Requirements:
  - pip install rdkit
  - PyMOL installed (conda install -c conda-forge pymol-open-source,
    or download from pymol.org)

Run with:  pymol -cq render_showcase_pymol.py
(or import this as a module inside the PyMOL GUI)
"""

import os
import sys

# This script runs inside PyMOL; import pymol API
try:
    from pymol import cmd
    PYMOL_AVAILABLE = True
except ImportError:
    PYMOL_AVAILABLE = False

from rdkit import Chem
from rdkit.Chem import AllChem

OUT_DIR = "lpqc_showcase_3d"
os.makedirs(OUT_DIR, exist_ok=True)

SHOWCASE = [
    ("Mol_A", "C#CC1=CC2(CO2)O1",        "2 rings, alkyne + epoxide"),
    ("Mol_B", "O=CC1=C2N1C21C=N1",       "3 rings, aldehyde + imine"),
    ("Mol_C", "C1OC12C1N2C12CO2",        "4 rings, fused N, O-heterocycle"),
    ("Mol_D", "N1C23C45C6N4C24C13C654",  "7 rings, fused diaza-cage"),
]

def smiles_to_sdf(smiles, sdf_path):
    """Convert SMILES to a 3-D SDF file via RDKit."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            return False
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    except Exception:
        pass
    writer = Chem.SDWriter(sdf_path)
    writer.write(mol)
    writer.close()
    return True

# Step 1: Generate SDF files via RDKit (run this part outside PyMOL too)
print("Step 1: Generating 3-D SDF files with RDKit...")
for label, smi, desc in SHOWCASE:
    sdf_path = os.path.join(OUT_DIR, f"{label}.sdf")
    if smiles_to_sdf(smi, sdf_path):
        print(f"  [{label}] OK -> {sdf_path}")
    else:
        print(f"  [{label}] FAILED")

# Step 2: PyMOL rendering (only runs if PyMOL is loaded)
if PYMOL_AVAILABLE:
    print("\nStep 2: Rendering with PyMOL...")
    for label, smi, desc in SHOWCASE:
        sdf_path = os.path.join(OUT_DIR, f"{label}.sdf")
        png_path = os.path.join(OUT_DIR, f"{label}.png")

        cmd.reinitialize()
        cmd.load(sdf_path, label)

        # Ball-and-stick representation
        cmd.show_as("sticks", label)
        cmd.show("spheres", label)
        cmd.set("sphere_scale", 0.25, label)
        cmd.set("stick_radius", 0.15, label)

        # Coloring: CPK style (C=gray, N=blue, O=red, H=white)
        cmd.color("gray70", f"{label} and elem C")
        cmd.color("blue", f"{label} and elem N")
        cmd.color("red", f"{label} and elem O")
        cmd.color("white", f"{label} and elem H")

        # Visual settings for publication quality
        cmd.bg_color("white")
        cmd.set("ray_opaque_background", "off")  # transparent background
        cmd.set("ambient", 0.3)
        cmd.set("specular", 0.5)
        cmd.set("shininess", 50)
        cmd.set("ray_shadows", 0)
        cmd.set("antialias", 2)

        cmd.orient(label)
        cmd.zoom(label, buffer=2.0)

        # Render at high resolution with ray tracing
        cmd.ray(800, 800)
        cmd.png(png_path, dpi=300)
        print(f"  [{label}] -> {png_path}")
    print("\nDone.")
else:
    print("\nPyMOL not loaded. Run this script with:")
    print("  pymol -cq render_showcase_pymol.py")