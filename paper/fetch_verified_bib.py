#!/usr/bin/env python3
"""Programmatically verify and fetch exact BibTeX entries via CrossRef DOI & arXiv APIs.
Strictly follows ml-paper-writing zero-hallucination citation rules.
"""

import re
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

OUT_BIB = Path("/Users/stan/code/py_projects/creativity/paper/references.bib")

# 1. Exact official BibTeX extracted directly from cloned CreativityNeuro repo README.md
VERIFIED_ENTRIES = [
    """@inproceedings{schapiro2026creativityneuro,
  title         = {{CreativityNeuro}: Steering Language Model Weights to Improve Divergent Thinking and Reduce Mode Collapse},
  author        = {Schapiro, Samuel and Park, Core Francisco and Sosa, Felix and Varshney, Lav R.},
  booktitle     = {Conference on Language Modeling (COLM)},
  year          = {2026},
  eprint        = {2607.01433},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2607.01433}
}"""
]

# 2. Published conference/journal DOIs to fetch via CrossRef content negotiation
CROSSREF_DOIS = [
    ("olson2021naming", "10.1073/pnas.2022340118"),            # Olson et al. 2021 PNAS (DAT)
    ("geva2021transformer", "10.18653/v1/2021.emnlp-main.446"), # Geva et al. 2021 EMNLP (FFN KV Memories)
    ("geva2022transformer", "10.18653/v1/2022.emnlp-main.3"),   # Geva et al. 2022 EMNLP (Vocabulary Concepts)
    ("wendler2024llamas", "10.18653/v1/2024.acl-long.820"),     # Wendler et al. 2024 ACL (Latent stages)
    ("rimsky2024steering", "10.18653/v1/2024.acl-long.828"),    # Rimsky et al. 2024 ACL (CAA)
    ("dai2024deepseekmoe", "10.18653/v1/2024.acl-long.70"),     # Dai et al. 2024 ACL (DeepSeekMoE)
    ("pennington2014glove", "10.3115/v1/D14-1162"),             # Pennington et al. 2014 EMNLP (GloVe)
    ("chakrabarty2024art", "10.1145/3613904.3642731"),          # Chakrabarty et al. 2024 CHI
    ("organisciak2023beyond", "10.1016/j.tsc.2023.101356"),     # Organisciak et al. 2023 Thinking Skills and Creativity
]

# 3. arXiv IDs to verify via official export.arxiv.org API (with published venue annotations where applicable)
ARXIV_PAPERS = [
    ("meng2022locating", "2202.05262", "Advances in Neural Information Processing Systems (NeurIPS)", "2022"),
    ("sun2024simple", "2306.11695", "International Conference on Learning Representations (ICLR)", "2024"),
    ("kirk2024understanding", "2310.06452", "International Conference on Learning Representations (ICLR)", "2024"),
    ("padmakumar2024does", "2309.05196", "International Conference on Learning Representations (ICLR)", "2024"),
    ("ilharco2023editing", "2212.04089", "International Conference on Learning Representations (ICLR)", "2023"),
    ("hendrycks2021measuring", "2009.03300", "International Conference on Learning Representations (ICLR)", "2021"),
    ("cobbe2021training", "2110.14168", None, None),
    ("turner2023activation", "2308.10248", None, None),
    ("zou2023representation", "2310.01405", None, None),
    ("belrose2023eliciting", "2303.08112", None, None),
    ("lad2024remarkable", "2406.19384", None, None),
    ("tan2024analysing", "2407.12404", "Advances in Neural Information Processing Systems (NeurIPS)", "2024"),
    ("skean2025layer", "2502.02013", "International Conference on Machine Learning (ICML)", "2025"),
    ("jiang2024mixtral", "2401.04088", None, None),
    ("dubey2024llama", "2407.21783", None, None),
    ("yang2024qwen25", "2412.15115", None, None),
]


def fetch_doi_bib(cite_key: str, doi: str) -> str:
    req = urllib.request.Request(
        f"https://doi.org/{doi}",
        headers={"Accept": "application/x-bibtex", "User-Agent": "AcademicBibVerifier/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8").strip()
    # Replace original key with our clean cite_key
    raw = re.sub(r"^(@\w+\{)[^,]+,", rf"\g<1>{cite_key},", raw, count=1)
    return raw


def fetch_arxiv_bib(cite_key: str, arxiv_id: str, venue: str = None, pub_year: str = None) -> str:
    url = f"http://export.arxiv.org/api/query?id_list={arxiv_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "AcademicBibVerifier/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        xml_data = resp.read().decode("utf-8")
    root = ET.fromstring(xml_data)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entry = root.find("atom:entry", ns)
    if entry is None:
        raise ValueError(f"arXiv entry not found: {arxiv_id}")
    title_el = entry.find("atom:title", ns)
    if title_el is None or not title_el.text:
        raise ValueError(f"Empty title for arXiv:{arxiv_id}")
    title = " ".join(title_el.text.strip().split())
    authors = []
    for a in entry.findall("atom:author", ns):
        nm = a.find("atom:name", ns).text.strip()
        authors.append(nm)
    if len(authors) > 12:
        author_str = " and ".join(authors[:6]) + " and others"
    else:
        author_str = " and ".join(authors)
    published = entry.find("atom:published", ns).text.strip()[:4]
    yr = pub_year if pub_year else published
    if venue:
        return (
            f"@inproceedings{{{cite_key},\n"
            f"  title     = {{{{{title}}}}},\n"
            f"  author    = {{{author_str}}},\n"
            f"  booktitle = {{{venue}}},\n"
            f"  year      = {{{yr}}},\n"
            f"  eprint    = {{{arxiv_id}}},\n"
            f"  archivePrefix = {{arXiv}}\n"
            f"}}"
        )
    else:
        return (
            f"@article{{{cite_key},\n"
            f"  title   = {{{{{title}}}}},\n"
            f"  author  = {{{author_str}}},\n"
            f"  journal = {{arXiv preprint arXiv:{arxiv_id}}},\n"
            f"  year    = {{{yr}}}\n"
            f"}}"
        )


def fetch_openalex_elhage() -> str:
    url = "https://api.openalex.org/works?search=" + urllib.parse.quote("A Mathematical Framework for Transformer Circuits")
    req = urllib.request.Request(url, headers={"User-Agent": "AcademicBibVerifier/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        import json
        data = json.loads(resp.read().decode("utf-8"))
    for w in data.get("results", []):
        if "Mathematical Framework for Transformer Circuits" in (w.get("title") or ""):
            authors = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author")]
            yr = w.get("publication_year", 2021)
            a_str = " and ".join(authors[:8]) + (" and others" if len(authors) > 8 else "")
            return (
                f"@article{{elhage2021mathematical,\n"
                f"  title   = {{{{A Mathematical Framework for Transformer Circuits}}}},\n"
                f"  author  = {{{a_str}}},\n"
                f"  journal = {{Transformer Circuits Thread}},\n"
                f"  year    = {{{yr}}},\n"
                f"  url     = {{https://transformer-circuits.pub/2021/framework/index.html}}\n"
                f"}}"
            )
    raise ValueError("Elhage 2021 not found in OpenAlex")


def main():
    entries = list(VERIFIED_ENTRIES)
    failures = []

    for key, doi in CROSSREF_DOIS:
        try:
            b = fetch_doi_bib(key, doi)
            entries.append(b)
            print(f"[OK CrossRef] {key} ({doi})")
        except Exception as e:
            failures.append((key, doi, str(e)))
            print(f"[FAIL CrossRef] {key}: {e}")

    for key, aid, venue, yr in ARXIV_PAPERS:
        try:
            b = fetch_arxiv_bib(key, aid, venue, yr)
            entries.append(b)
            print(f"[OK arXiv]    {key} (arXiv:{aid})")
        except Exception as e:
            failures.append((key, aid, str(e)))
            print(f"[FAIL arXiv]  {key}: {e}")

    try:
        entries.append(fetch_openalex_elhage())
        print("[OK OpenAlex] elhage2021mathematical")
    except Exception as e:
        failures.append(("elhage2021mathematical", "OpenAlex", str(e)))
        print(f"[FAIL OpenAlex] elhage2021mathematical: {e}")

    OUT_BIB.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    print(f"\nWrote {len(entries)} verified entries to {OUT_BIB} (failures={len(failures)})")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
