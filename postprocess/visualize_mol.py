"""
Render four LPQC-generated QM9 showcase molecules.
Saves both SVG (for paper) and PNG (for preview) per molecule,
plus a combined 4-panel figure.

Requirements: pip install rdkit pillow cairosvg
"""

from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Draw import rdMolDraw2D
import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# ---- Configuration ----------------------------------------------------------
OUT_DIR = "lpqc_showcase"
os.makedirs(OUT_DIR, exist_ok=True)

# (label, SMILES, short descriptor for caption)
SHOWCASE = [
       ("mol_a", "C#CC1=CC2(CO2)O1",      "2 rings, alkyne + epoxide"),
       ("mol_b", "O=CC1=C2N1C21C=N1",     "3 rings, aldehyde + imine"),
       ("mol_c", "C1OC12C1N2C12CO2",      "4 rings, fused N, O-heterocycle"),
       ("mol_d", "N1C23C45C6N4C24C13C654","7 rings, fused diaza-cage"),
   ]

# ---- Render single molecules -----------------------------------------------
def render_molecule(smiles, label, img_size=(400, 400)):
    """Render one molecule as SVG and PNG. Returns the mol object or None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"  [{label}] INVALID SMILES (RDKit rejected): {smiles}")
        return None

    # Try sanitization; some highly strained polycyclic structures will fail here
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        print(f"  [{label}] Sanitization failed: {e}")
        # Fall back to partial sanitization for display
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        try:
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^
                             Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        except Exception:
            pass

    # Generate 2D coordinates
    AllChem.Compute2DCoords(mol)

    # --- SVG output -----------------------------------------------------
    svg_path = os.path.join(OUT_DIR, f"{label}.svg")
    drawer = rdMolDraw2D.MolDraw2DSVG(img_size[0], img_size[1])
    opts = drawer.drawOptions()
    opts.bondLineWidth = 3              # thicker bonds
    #opts.atomLabelFontSize = 24
    opts.useBWAtomPalette = False       # color atoms (CPK)
    opts.padding = 0.1
    opts.baseFontSize = 0.8
    opts.minFontSize = 16
    opts.fixedBondLength = 50
    opts.addStereoAnnotation = False

    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    with open(svg_path, "w") as f:
        f.write(drawer.GetDrawingText())

    # --- PNG output for preview -----------------------------------------
    png_path = os.path.join(OUT_DIR, f"{label}.png")
    img = Draw.MolToImage(mol, size=img_size)
    img.save(png_path)

    n_heavy = mol.GetNumHeavyAtoms()
    n_rings = mol.GetRingInfo().NumRings()
    print(f"  [{label}] OK  heavy={n_heavy}  rings={n_rings}  -> {svg_path}, {png_path}")
    return mol


# ---- Main -----------------------------------------------------------------
print("Rendering individual molecules:")
mols = []
labels = []
for label, smi, desc in SHOWCASE:
    m = render_molecule(smi, label)
    if m is not None:
        mols.append(m)
        labels.append(f"{smi}\n{desc}")
    else:
        # Substitute a placeholder so the panel still works
        mols.append(Chem.MolFromSmiles("CC"))
        labels.append(f"{label}\n[FAILED]")

# ---- Combined 4-panel figure ----------------------------------------------
print("\nRendering combined 4-panel figure:")
combined_png = os.path.join(OUT_DIR, "showcase_grid.png")
combined_svg = os.path.join(OUT_DIR, "showcase_grid.svg")

# PNG grid via Draw.MolsToGridImage
grid_img = Draw.MolsToGridImage(
    mols,
    molsPerRow=4,
    subImgSize=(350, 350),
    legends=labels,
)
grid_img.save(combined_png)
print(f"  PNG grid: {combined_png}")

# SVG grid (manual layout because MolsToGridImage SVG support is limited)
panel_w, panel_h = 350, 380   # extra height for label
n_cols = 4
total_w = panel_w * n_cols
total_h = panel_h

drawer = rdMolDraw2D.MolDraw2DSVG(total_w, total_h, panel_w, panel_h)
drawer.drawOptions().bondLineWidth = 2
drawer.DrawMolecules(mols, legends=labels)
drawer.FinishDrawing()
with open(combined_svg, "w") as f:
    f.write(drawer.GetDrawingText())
print(f"  SVG grid: {combined_svg}")

print("\nDone. Files written to:", os.path.abspath(OUT_DIR))