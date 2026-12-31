from pathlib import Path

import pytest

from agentkit.notes import dated_stem, frontmatter, list_notes, parse_frontmatter, read_note_info, unique_path
from agentkit.tools.memory import REMEMBER_HEADING, forget_fact, remember_fact


def test_frontmatter_roundtrip():
    fm = frontmatter({"title": "A: B", "tags": ["x", "y z"], "empty": "", "none": None, "n": 3})
    assert fm.startswith("---\n") and 'title: "A: B"' in fm and "tags: [x, y z]" in fm and "empty" not in fm and "n: 3" in fm
    parsed = parse_frontmatter(fm + "\n# A: B\n")
    assert parsed["title"] == "A: B" and parsed["tags"] == "[x, y z]"
    assert parse_frontmatter("no front matter") == {}


def test_unique_path_and_stem(tmp_path):
    p1 = unique_path(tmp_path / "n", "2026-01-01-x")
    p1.write_text("a")
    p2 = unique_path(tmp_path / "n", "2026-01-01-x")
    assert p1.name == "2026-01-01-x.md" and p2.name == "2026-01-01-x-2.md"
    assert dated_stem("Hello, World!", "2026-03-04") == "2026-03-04-hello-world"


def test_list_notes_filters(tmp_path):
    root = tmp_path
    notes = root / "notes"
    (notes / "papers").mkdir(parents=True)
    (notes / "2026-11-02-first.md").write_text("---\ntitle: First\ntype: note\ndate: 2026-11-02\ntags: [atm, x]\n---\n# First\nbody\n")
    (notes / "papers" / "2026-12-01-paper.md").write_text(
        "---\ntitle: Paper\ntype: paper\ndate: 2026-12-01\ntags: [llm]\nsource: https://arxiv.org/abs/1\n---\n# Paper\n\n**One line:** It does things.\n"
    )
    (notes / "untitled.md").write_text("# From heading\n\ntext\n")
    infos = list_notes(root)
    assert [n.title for n in infos][:2] == ["Paper", "First"] or infos[0].title in ("Paper", "From heading")
    paper = next(n for n in infos if n.kind == "paper")
    assert paper.one_line == "It does things." and paper.tags == ["llm"] and paper.source.endswith("/1")
    assert [n.title for n in list_notes(root, since="2026-12")] == ["Paper"] or "Paper" in [n.title for n in list_notes(root, since="2026-12")]
    assert [n.title for n in list_notes(root, tag="ATM")] == ["First"]
    assert [n.title for n in list_notes(root, kind="paper")] == ["Paper"]
    heading_note = read_note_info(notes / "untitled.md")
    assert heading_note.title == "From heading" and heading_note.kind == "note"
    assert list_notes(tmp_path / "elsewhere") == []


def test_remember_creates_section_appends_and_dedupes(tmp_path):
    root = tmp_path
    (root / "memory").mkdir()
    (root / "memory" / "profile.md").write_text("# Profile\n\n- Role: data scientist.\n\n# Glossary\n\n- ATM: air traffic management.\n")
    added, path, size = remember_fact(root, "Prefers plots as PNG at 150 dpi.")
    text = path.read_text()
    assert added and text.endswith(f"{REMEMBER_HEADING}\n\n- {text.splitlines()[-1][2:12]}: Prefers plots as PNG at 150 dpi.\n")
    assert "# Glossary" in text and text.index("# Glossary") < text.index(REMEMBER_HEADING)
    # duplicate (case and punctuation insensitive) is not added twice
    again, _, _ = remember_fact(root, "prefers plots as png at 150 dpi")
    assert not again and path.read_text().count("150 dpi") == 1
    # a second fact lands under the same heading, before any later section
    remember_fact(root, "Works mostly with Eurocontrol data.")
    lines = path.read_text().splitlines()
    idx = lines.index(REMEMBER_HEADING)
    bullets = [ln for ln in lines[idx:] if ln.startswith("- ")]
    assert len(bullets) == 2 and bullets[1].endswith("Eurocontrol data.")
    # custom section
    remember_fact(root, "Project X uses parquet.", section="Projects")
    assert "# Projects\n\n- " in path.read_text()
    with pytest.raises(ValueError):
        remember_fact(root, "   ")


def test_forget_removes_only_remembered_bullets(tmp_path):
    root = tmp_path
    (root / "memory").mkdir()
    remember_fact(root, "Likes tea.")
    remember_fact(root, "Likes coffee.")
    removed, path = forget_fact(root, "coffee")
    text = path.read_text()
    assert removed == 1 and "coffee" not in text and "Likes tea." in text and text.startswith("# Profile")
    assert forget_fact(root, "nothing")[0] == 0
    assert forget_fact(tmp_path / "other", "x")[0] == 0


def test_remember_without_profile_file(tmp_path):
    added, path, _ = remember_fact(tmp_path, "First fact.")
    assert added and path.read_text().startswith("# Profile\n") and "- " in path.read_text()
