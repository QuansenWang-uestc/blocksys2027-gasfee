"""Build manuscript/refs.bib from Crossref/DataCite BibTeX (manuscript/bibsrc/raw.bib).
Normalises unicode, turns arXiv @misc into entries with the published venue where it is known
(venue strings typed from the proceedings pages; arXiv id kept for verification)."""
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
s = (ROOT / "manuscript" / "bibsrc" / "raw.bib").read_text(encoding="utf8")
VENUE = {
    "romano2019cqr": ("inproceedings", "booktitle", "Advances in Neural Information Processing Systems 32 (NeurIPS)", "2019"),
    "gibbs2021aci": ("inproceedings", "booktitle", "Advances in Neural Information Processing Systems 34 (NeurIPS)", "2021"),
    "gibbs2024dtaci": ("article", "journal", "Journal of Machine Learning Research", "2024"),
    "angelopoulos2023pid": ("inproceedings", "booktitle", "Advances in Neural Information Processing Systems 36 (NeurIPS)", "2023"),
    "zaffran2022agaci": ("inproceedings", "booktitle", "Proceedings of the 39th International Conference on Machine Learning (ICML)", "2022"),
    "bhatnagar2023saocp": ("inproceedings", "booktitle", "Proceedings of the 40th International Conference on Machine Learning (ICML)", "2023"),
    "bastani2022mvp": ("inproceedings", "booktitle", "Advances in Neural Information Processing Systems 35 (NeurIPS)", "2022"),
    "xu2021enbpi": ("inproceedings", "booktitle", "Proceedings of the 38th International Conference on Machine Learning (ICML)", "2021"),
    "angelopoulos2024decaying": ("inproceedings", "booktitle", "Proceedings of the 41st International Conference on Machine Learning (ICML)", "2024"),
    "pedregosa2011sklearn": ("article", "journal", "Journal of Machine Learning Research", "2011"),
}
EXTRA = {"gibbs2024dtaci": "  volume={25},\n  number={162},\n  pages={1--36},\n",
         "pedregosa2011sklearn": "  volume={12},\n  pages={2825--2830},\n"}
REP = {"–": "--", "—": "---", "“": "``", "”": "''", "’": "'", "‘": "`", " ": " ", "é": "{\\'e}", "ü": '{\\"u}', "ö": '{\\"o}',
       "á": "{\\'a}", "ó": "{\\'o}", "í": "{\\'i}", "ñ": "{\\~n}", "ç": "{\\c c}", "ä": '{\\"a}', "è": "{\\`e}", "ë": '{\\"e}',
       "ł": "{\\l}", "ş": "{\\c s}", "ć": "{\\'c}", "Ö": '{\\"O}', "ú": "{\\'u}", "ã": "{\\~a}", "®": "", "Ł": "{\\L}"}


def field(block, name):
    m = re.search(r"\b" + name + r"\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", block, re.I)
    return m.group(1).strip() if m else ""


out = []
for part in re.split(r"(?=^@\w+\s*\{)", s, flags=re.M):
    part = part.strip()
    if not part.startswith("@"):
        continue
    key = re.match(r"@\w+\s*\{\s*([^,\s]+)", part).group(1)
    if key == "vovk2005alrw":
        out.append("@book{vovk2005alrw,\n  author={Vovk, Vladimir and Gammerman, Alexander and Shafer, Glenn},\n"
                   "  title={{Algorithmic Learning in a Random World}},\n  publisher={Springer},\n  address={New York},\n"
                   "  year={2005},\n  doi={10.1007/b106715}\n}")
        continue
    if re.match(r"@misc", part, re.I):
        aid = re.search(r"(\d{4}\.\d{4,5})", field(part, "doi") or field(part, "url")).group(1)
        authors = field(part, "author"); title = field(part, "title"); year = field(part, "year")
        if key in VENUE:
            typ, vf, venue, vy = VENUE[key]
            out.append(f"@{typ}{{{key},\n  author={{{authors}}},\n  title={{{{{title}}}}},\n  {vf}={{{venue}}},\n"
                       + EXTRA.get(key, "") + f"  year={{{vy}}},\n  eprint={{{aid}}},\n  archivePrefix={{arXiv}}\n}}")
        else:
            out.append(f"@article{{{key},\n  author={{{authors}}},\n  title={{{{{title}}}}},\n  journal={{arXiv preprint arXiv:{aid}}},\n"
                       f"  year={{{year}}},\n  eprint={{{aid}}},\n  archivePrefix={{arXiv}}\n}}")
        continue
    # Crossref entries: drop url/ISSN/ISBN noise, protect title
    part = re.sub(r"\s*(url|ISSN|ISBN|collection|series|month)=\{[^}]*\},?", "", part)
    part = re.sub(r"\s*month=\w+,", "", part)
    part = re.sub(r"(\btitle=\{)(?!\{)((?:[^{}]|\{[^{}]*\})*)(\})", lambda m: m.group(1) + "{" + m.group(2) + "}" + m.group(3), part)
    part = re.sub(r",\s*(\w+)=", r",\n  \1=", part)
    out.append(part)
txt = "\n\n".join(out) + "\n"
txt = txt.replace("@inbook{", "@inproceedings{")
for a, b in REP.items():
    txt = txt.replace(a, b)
txt = txt.replace("{\\'e}s", "{\\`e}s") if False else txt
(ROOT / "manuscript" / "refs.bib").write_text(txt, encoding="utf8")
print("entries:", len(out))
