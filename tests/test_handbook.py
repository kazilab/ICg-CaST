"""The app loads the handbook and stylesheet from packaged resources."""

from __future__ import annotations

import base64

from icg_cast._branding import VERSION
from icg_cast.benchmark.identity import BENCHMARK_VERSION
from icg_cast.streamlit_app import HANDBOOK_FILES, _packaged_text, handbook_dir, handbook_parts


def test_workbench_stylesheet_is_packaged() -> None:
    assert _packaged_text("workbench.css").strip()


def test_handbook_source_and_builds_are_packaged() -> None:
    folder = handbook_dir()
    assert (folder / "handbook.md").is_file()
    for name, _mime in HANDBOOK_FILES.values():
        assert (folder / name).is_file(), f"{name} missing; run scripts/build_handbook.py"
        assert len((folder / name).read_bytes()) > 10_000


def test_handbook_parts_drop_title_and_split_images() -> None:
    parts = handbook_parts("# Title\n\nIntro\n\n![Caption](figures/x.png)\n\nMore\n")
    assert parts == [
        ("markdown", "\nIntro\n", ""),
        ("image", "figures/x.png", "Caption"),
        ("markdown", "\nMore", ""),
    ]


def test_offline_handbook_contains_the_current_edition_and_figure() -> None:
    folder = handbook_dir()
    text = (folder / "handbook.md").read_text(encoding="utf-8")
    edition = text.splitlines()[2].strip("*")
    assert edition.startswith(f"ICg-CaST {VERSION} · ICg-Bench {BENCHMARK_VERSION} · ")
    assert "## 5. The browser app" in text.splitlines()
    html = (folder / HANDBOOK_FILES["HTML"][0]).read_text(encoding="utf-8")
    assert edition in " ".join(html.split())
    images = [path for kind, path, _ in handbook_parts(text) if kind == "image"]
    assert images, "the handbook should show the workflow diagram"
    for path in images:
        image = folder.joinpath(*path.split("/")).read_bytes()
        assert "data:image/png;base64," + base64.b64encode(image).decode("ascii") in html
    pdf = (folder / HANDBOOK_FILES["PDF"][0]).read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
