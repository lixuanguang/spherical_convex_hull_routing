"""Export the whitepaper's results figures with pdfLaTeX and Poppler."""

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
            subprocess.run(
                ["pdftoppm", "-singlefile", "-png", "-r", "300", f"{stem}.pdf", stem],
                cwd=directory,
                check=True,
            )
            for suffix in (".pdf", ".png"):
                shutil.copyfile(path.with_suffix(suffix), results / (stem + suffix))


if __name__ == "__main__":
    main()
