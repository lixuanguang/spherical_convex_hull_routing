"""Export the whitepaper's results figures with pdfLaTeX and Poppler or Ghostscript."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = {
    "master_38m": "schr_maintrack_master_figure_whitepaper_a100",
    "ablations": "schr_ablation_heatmaps_whitepaper_a100",
    "scaling_ood": "schr_maintrack_scaling_ood_whitepaper_a100",
    "systems_crossover": "schr_followup_systems_crossover",
    "space_complexity": "schr_space_complexity_architecture",
    "invariance_comparison": "schr_invariance_comparison",
}


def main() -> None:
    source = (ROOT / "paper" / "schr_whitepaper.tex").read_text(encoding="utf-8")
    preamble, body = source.split(r"\begin{document}", 1)
    figures = re.findall(r"\\begin{figure}.*?\\end{figure}", body, re.DOTALL)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        for label, stem in FIGURES.items():
            (figure,) = [f for f in figures if rf"\label{{fig:{label}}}" in f]
            picture = figure[figure.index(r"\begin{tikzpicture}") : figure.index(r"\caption")]
            tex = (
                preamble
                + r"""
\usepackage[active,tightpage,pdftex]{preview}
\setlength{\PreviewBorder}{6pt}
\begin{document}
\begin{preview}
"""
                + picture
                + r"""
\end{preview}
\end{document}
"""
            )
            path = Path(directory) / stem
            path.with_suffix(".tex").write_text(tex, encoding="utf-8")
            build = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
                cwd=directory,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if build.returncode:
                raise RuntimeError(build.stdout[-2000:])
            if shutil.which("pdftoppm") is not None:
                subprocess.run(
                    ["pdftoppm", "-singlefile", "-png", "-r", "300", f"{stem}.pdf", stem],
                    cwd=directory,
                    check=True,
                )
            else:
                subprocess.run(
                    [
                        "gs",
                        "-q",
                        "-dNOPAUSE",
                        "-dBATCH",
                        "-dSAFER",
                        "-sDEVICE=png16m",
                        "-r300",
                        "-dTextAlphaBits=4",
                        "-dGraphicsAlphaBits=4",
                        f"-sOutputFile={stem}.png",
                        f"{stem}.pdf",
                    ],
                    cwd=directory,
                    check=True,
                )
            for suffix in (".pdf", ".png"):
                shutil.copyfile(path.with_suffix(suffix), results / (stem + suffix))


if __name__ == "__main__":
    main()
