import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402
from matplotlib import font_manager  # noqa: E402

# Arial or a font with the same widths
INSTALLED = {font.name for font in font_manager.fontManager.ttflist}
FONT = next((name for name in ("Arial", "Liberation Sans", "Arimo") if name in INSTALLED), "DejaVu Sans")
plt.rcParams.update({
    "font.family": FONT, "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
    "mathtext.cal": FONT,  # avoids a font warning
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})

LIGHT_GRAY, GRAY, DARK = "#A6A6A6", "#7F7F7F", "#3F3F3F"  # ITU-R formula, Deygout formula, solver
PURPLE, ROSE, TEAL = "#7A62C2", "#D58FC0", "#2E8B7A"      # QFN, PH-QFNO, CV-QFNO
NAVY, BLUE, SKY = "#22447E", "#3F6FB5", "#93B5E1"         # circuits with 600, 240, and 120 CNOT gates
ORANGE, BROWN = "#D0742F", "#7A4B1E"                      # FNO and dense networks, U-Net
GROUND, GROUND_LINE = "#D9C7A3", "#6B5330"
ERROR_BARS = {"elinewidth": 0.6, "capthick": 0.6}


class Page:  # panels are placed in inches
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.figure = plt.figure(figsize=(width, height))

    def panel(self, left, bottom, width, height, title=None):
        axes = self.figure.add_axes([left / self.width, bottom / self.height, width / self.width, height / self.height])
        if title:
            axes.set_title(f"({title})", loc="left", pad=3)
        return axes

    def save(self, file):
        file.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(file.with_suffix(".pdf"), dpi=400)
        self.figure.savefig(file.with_suffix(".png"), dpi=220)
        print("saved", file.with_suffix(".pdf"))
