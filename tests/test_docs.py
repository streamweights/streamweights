"""The docs ship finished: no placeholders, no em-dashes, no number that no report measured,
a README in the promised six sections, its output taken from a real MLX run, every link resolves, and cli.md and
models.md match the code."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()
GUIDES = sorted((ROOT / "docs/guides").glob("*.md"))
DOCS = [ROOT / "README.md", ROOT / "CLAUDE.md", ROOT / "CONTRIBUTING.md",
        *sorted((ROOT / "docs").glob("*.md")), *GUIDES,
        *sorted((ROOT / "docs/outreach").glob("*.md")), ROOT / "docs/reports/index.md",
        *sorted((ROOT / "streamweights/data/examples").rglob("README.md"))]
REPORTS = sorted((ROOT / "docs/reports").glob("*.md"))
TRANSCRIPTS = sorted((ROOT / "docs/reports").glob("*.txt"))
PLACEHOLDERS = ("@@", "<!--TABLE-->", "TBD", "TODO", "FIXME", "XXX", "lorem", "placeholder")


def test_no_placeholders_or_em_dashes():
    for p in DOCS:
        if not p.exists():
            continue
        text = p.read_text()
        for bad in PLACEHOLDERS:
            assert bad not in text, f"{bad!r} in {p}"
        assert "—" not in text, f"em-dash in {p}"


HEADLINE = "**Build your own small model from a large one that doesn't fit on your machine.**"
SECTIONS = ["Your own task", "What the build tells you", "The large model", "Continue on another machine",
            "Status"]
README_CAP = 550        # prose words: 021 rebuilt the README around one claim


def _section(title: str) -> str:
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", README, re.M | re.S)
    assert m, title
    return m.group(1)


def _top() -> str:
    return README.split("\n## ", 1)[0]


def test_readme_shape():
    lines = README.splitlines()
    assert lines[0] == "# streamweights" and lines[2] == HEADLINE
    assert re.findall(r"^## (.+)$", README, re.M) == SECTIONS
    assert "shields.io" not in README
    badges = re.findall(r"!\[[^\]]*\]\(([^)]*badge[^)]*)\)", README)       # one badge, for the relay workflow only
    assert badges == ["https://github.com/streamweights/streamweights/actions/workflows/relay.yml/badge.svg"]
    for img in re.findall(r"!\[([^\]]*)\]", README):
        assert len(img) > 20, "image alt text must be descriptive"
    from scripts.readme_counts import count
    assert count(README)["prose_words"] <= README_CAP, "the README grew back"
    assert len(lines) <= 70, "the README grew back"


def test_top_states_the_claim_its_measurement_and_the_commands_ending_on_the_answer():
    top = _top()
    assert "141 GB" in top and "48 GB" in top
    assert "(docs/reports/002-phase1.md)" in top, "the measurement links to the report that made it"
    blocks = re.findall(r"```\n(.*?)```", top, re.S)
    assert blocks[0].startswith("pip install git+https://github.com/streamweights/streamweights")
    assert "spill init banking77-tiny/banking77.csv --input text --output label --project tickets" in blocks[0]
    assert blocks[1].strip() == "change_pin", "the commands end on the model's answer"
    assert "full capture" in top and "020-readme-capture.json" in top


def test_disk_prerequisite_matches_the_code_and_the_capture_difference_is_stated():
    import json
    src = (ROOT / "streamweights/registry.py").read_text()
    assert 'environ.get("SPILL_MIN_FREE_GB", 20)' in src, "the default reserve is 20 GB"
    top = _top()
    assert "20 GB free-space reserve (`SPILL_MIN_FREE_GB`" in top and "about 23 GB free" in top
    assert "`SPILL_MIN_FREE_GB=2`, not the default" in top
    cap = json.loads((ROOT / "docs/reports/data/020-readme-capture.json").read_text())
    assert "SPILL_MIN_FREE_GB" in (ROOT / "scripts/capture_readme.py").read_text()
    assert "SPILL_MIN_FREE_GB=2" in (ROOT / "docs/reports/018-readme-pass.md").read_text()
    assert cap["ok"]


def test_own_task_shows_the_csv_shape_and_the_same_commands():
    s = _section("Your own task")
    assert "text,label" in s and "shape only" in s, "the snippet is labeled as a format example, not a dataset"
    for cmd in ("spill init my-tickets.csv --input text --output label --project my-tickets",
                "spill build my-tickets", "spill export my-tickets"):
        assert cmd in s, cmd
    assert "#your-own-data-in-detail" in s
    guide = (ROOT / "docs/guides/turn-a-csv-of-examples-into-an-evaluated-model.md").read_text()
    for cmd in ("spill init orders.csv --input text --output json --schema schema.json --project orders",
                "spill init answers.csv --input prompt --output answer --project answers",
                "spill build answers --judge qwen2.5:1.5b", "spill example dolly-qa --tiny"):
        assert cmd in guide, cmd
    fixture = ROOT / "tests/fixtures/own-data/schema.json"
    assert fixture.exists()


def test_what_the_build_tells_you_names_the_baseline_and_links_the_export_check():
    s = _section("What the build tells you")
    assert "simple baseline" in s and "If the simple approach wins, it says so" in s
    assert "whether fine-tuning beats a simpler approach" in s
    assert "export-diagnosis" in s and "docs/reports/index.md" in s


def test_the_large_model_section_says_both_roles_are_optional_and_never_accuracy():
    s = _section("The large model")
    for need in ("**Teacher.**", "**Judge.**", "never accuracy", "bigger than your memory",
                 "Nothing is downloaded unless you name it or accept", "no large model runs at all",
                 "#when-a-teacher-is-useful", "#sample-projects"):
        assert need in s, need


def test_continue_and_status_sections():
    s = _section("Continue on another machine")
    assert "docs/portability.md#continuing-on-another-machine-step-by-step" in s
    assert "spill move" not in s and "s3://" not in s, "the S3 walkthrough lives in docs/portability.md"
    walk = (ROOT / "docs/portability.md").read_text()
    for cmd in ("spill build tickets2 --stop-after train:12", "spill move tickets2 s3://my-bucket/tickets2",
                "spill resume s3://my-bucket/tickets2"):
        assert cmd in walk, cmd
    t = _section("Status")
    for need in ("small models", "NVIDIA is built but untested", "issues/1", "differ in quality",
                 "proven at the engine level, not end to end"):
        assert need in t, need
    for link in ("docs/prior-art.md", "docs/architecture.md", "docs/plan.md", "/discussions",
                 "docs/linux.md#evidence-by-platform"):
        assert link in t, link


def test_moved_pages_are_in_the_nav_and_one_click_from_the_readme():
    nav = (ROOT / "mkdocs.yml").read_text()
    for page in ("prior-art.md", "architecture.md", "portability.md", "plan.md", "reports/018-readme-pass.md",
                 "reports/020-restore-vision.md",
                 "guides/turn-a-csv-of-examples-into-an-evaluated-model.md"):
        assert page in nav, page
    for page in ("prior-art.md", "architecture.md", "portability.md", "plan.md",
                 "guides/turn-a-csv-of-examples-into-an-evaluated-model.md", "reports/index.md"):
        assert page in README, page
    for anchor in ("your-own-data-in-detail", "sample-projects", "when-a-teacher-is-useful"):
        assert f"#{anchor}" in README


def test_readme_concept_names_are_only_linked_names():
    prose = re.sub(r"```.*?```", "", README, flags=re.S)
    for term in ("lora", "ownership fenc", "lineage", "distillation", "split rule", "evaluation protocol",
                 "mlx", "pytorch", "embedding", "bf16", "adapter"):
        assert term not in prose.lower(), term


def test_every_output_line_in_the_readme_is_from_the_real_mlx_capture():
    import json
    cap = json.loads((ROOT / "docs/reports/data/020-readme-capture.json").read_text())
    assert cap["ok"] and cap["device"].startswith("Device(gpu"), "the capture is a real Metal run"
    captured = "\n".join(s["stdout"] for s in cap["steps"])
    commands = {s["command"] for s in cap["steps"]} | {"pip install git+https://github.com/streamweights/streamweights"}
    shown = 0
    for block in re.findall(r"```\n(.*?)```", _top(), re.S):
        for line in block.splitlines():
            if not line.strip() or line.startswith("#") or line.strip() in commands:
                continue
            assert line.strip() in captured, f"README shows output that was not captured: {line!r}"
            shown += 1
    assert shown == 1, "the top shows exactly one output line: the model's answer"
    build = next(s for s in cap["steps"] if s["command"] == "spill build tickets")
    assert f"in {int(build['seconds'])} s on an M4 Pro" in _top(), "the build time is the captured wall-clock time"
    assert "84 training rows" in build["stdout"] and "84 training rows" in _top()


def _slug(heading: str) -> str:
    """The anchor GitHub and MkDocs derive from a heading."""
    text = re.sub(r"`|\*\*|\*", "", heading.strip().lower())
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s", "-", text)


def _anchors(path: Path) -> set:
    out, fenced = set(), False
    for line in path.read_text().splitlines():
        if line.startswith("```"):
            fenced = not fenced
        m = None if fenced else re.match(r"^#{1,6}\s+(.+?)\s*#*$", line)
        if m:
            out.add(_slug(m.group(1)))
    return out


def _links(path: Path):
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    text = re.sub(r"`[^`\n]*`", "", text)
    for m in re.finditer(r"\]\(([^)\s]+)", text):
        yield m.group(1)


def check_links(paths):
    """Every relative link and #anchor in the given markdown files; returns the broken ones."""
    broken = []
    for p in paths:
        for target in _links(p):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            file_part, _, frag = target.partition("#")
            dest = (p.parent / file_part) if file_part else p
            if not dest.exists():
                broken.append(f"{p.relative_to(ROOT)} -> {target} (no such file)")
            elif frag and dest.suffix == ".md" and frag not in _anchors(dest):
                broken.append(f"{p.relative_to(ROOT)} -> {target} (no such anchor)")
    return broken


DOC_PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md",
             *sorted((ROOT / "docs").rglob("*.md"))]


def test_links_and_anchors_resolve():
    pages = [p for p in DOC_PAGES if p.exists() and "paste-sets" not in p.parts]
    assert check_links(pages) == []


def test_link_checker_catches_a_broken_anchor(tmp_path):
    (tmp_path / "a.md").write_text("# Title\n\n[ok](b.md#hello-there) [bad](b.md#nope) "
                                   "[gone](c.md)\n")
    (tmp_path / "b.md").write_text("## Hello there\n")
    global ROOT
    saved, ROOT = ROOT, tmp_path
    try:
        broken = check_links([tmp_path / "a.md"])
    finally:
        ROOT = saved
    assert len(broken) == 2 and "nope" in broken[0] and "c.md" in broken[1]


# a number with a unit is a measurement; it must appear in a report
UNIT = r"(?:h|min|s|ms|tok/s|tokens/s|TFLOP/s|GB/s|tokens|rows|steps)"
MEASURED = re.compile(rf"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?({UNIT})\b")
# facts that are specifications, not measurements
SPEC = {"150 lines", "3.10 or", "20 GB", "48 GB"}


def _normalized(text: str) -> str:
    text = re.sub(r"(\d)\s*h\s*(\d+)\s*m\b", r"\1 h \2 m", text)
    return text.replace("**", "")


def test_every_number_in_the_readme_and_guides_was_measured():
    corpus = _normalized("\n".join(p.read_text() for p in [*REPORTS, *TRANSCRIPTS])
                         + (ROOT / "docs/reports/data/calibration-m4pro.json").read_text())
    for page in (ROOT / "README.md", *GUIDES):
        text = re.sub(r"\A---\n.*?\n---\n", "", page.read_text(), flags=re.S)
        for m in MEASURED.finditer(text):
            num, unit = m.group(1), m.group(2)
            token = f"{num} {unit}"
            if token in SPEC or unit in ("rows", "steps"):
                continue
            assert (token in corpus or f"{num}{unit}" in corpus
                    or re.search(rf"\b{re.escape(num)}\s?{re.escape(unit)}\b", corpus)), \
                f"{page.name} says {token!r}, which no report in docs/reports contains"


def test_score_tables_match_the_quick_build_report():
    report = ((ROOT / "docs/reports/009-phase3.5.md").read_text()
              + (ROOT / "docs/reports/014-build-anywhere.md").read_text())
    for row in re.findall(r"^\| (qwen2\.5:0\.5b\S*) \| (your model|base \(untrained\)) \| "
                          r"([\d.]+) \| (\d+) \|$", README, re.M):
        assert " | ".join(row) in report.replace(" ", " "), row


def _cli(*args):
    import os
    import tempfile
    env = {**os.environ, "COLUMNS": "80", "SPILL_HOME": tempfile.mkdtemp(prefix="spill-docs-")}
    r = subprocess.run([sys.executable, "-m", "streamweights", *args], capture_output=True,
                       text=True, env=env, cwd=ROOT, timeout=300)
    return r.stdout


def test_cli_md_is_the_real_help_output():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_cli_docs.py"), "--check"],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, "docs/cli.md is out of date: python scripts/make_cli_docs.py"


def test_help_lists_commands_in_loop_order_one_line_each():
    out = _cli("--help")
    cmds = re.findall(r"^  (\w+)\s{2,}(.+)$", out, re.M)
    assert [c for c, _ in cmds] == ["init", "plan", "build", "report", "compare", "example", "run",
                                    "distill", "tune", "eval", "evaluate", "export", "test", "bundle", "move",
                                    "models", "adapters", "runs", "status", "tail", "resume",
                                    "doctor", "check"]
    assert all(len(d) < 62 for _, d in cmds)


def test_every_command_help_ends_with_one_example():
    for c in ("init", "plan", "build", "report", "compare", "example", "run", "distill", "tune",
              "eval", "evaluate", "export", "test", "bundle", "move", "models", "adapters", "runs", "status",
              "tail", "resume", "doctor", "check"):
        lines = [l for l in _cli(c, "--help").rstrip().splitlines()]
        assert lines[-1].lstrip().startswith("Example: spill ") or \
            lines[-2].lstrip().startswith("Example: spill "), c


def test_models_md_matches_spill_models():
    live = {}
    for line in _cli("models").splitlines():
        m = re.match(r"^(\S+:\S+)\s+(\S+)\s+(.+?)\s{2,}([\d.]+)G\s+([\d.]+)G\s+\S+\s+(\d+)G\+", line)
        if m:
            live[m.group(1)] = m.groups()[1:]
    assert live, "spill models printed no table"
    doc = (ROOT / "docs/models.md").read_text()
    for tag, (params, fam, bf16, q8, disk) in live.items():
        row = re.search(rf"^\| {re.escape(tag)} \| (\S+) \| (.+?) \| ([\d.]+) GB \| ([\d.]+) GB "
                        rf"\| \w+ \| (\d+) GB\+ \|$", doc, re.M)
        assert row, f"{tag} missing from docs/models.md"
        assert row.group(1) == params and row.group(2) == fam.strip()
        assert abs(float(row.group(3)) - float(bf16)) < 0.51, tag
        assert abs(float(row.group(4)) - float(q8)) < 0.51, tag
        assert row.group(5) == disk, tag


def test_site_home_is_rendered_from_the_readme_with_working_links():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_site_home.py"), "--check"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout


def test_guides_are_answer_shaped():
    titles = ["Turn a CSV of examples into an evaluated model", "Fine-tune an LLM on a Mac", "Run a 70B model on a 48 GB Mac",
              "Distill a large model into a small one locally",
              "LoRA fine-tuning without a big GPU",
              "Resume a fine-tuning job on a different machine",
              "Run fine-tuning on spot instances with SkyPilot",
              "Start a fine-tuning job on one machine and finish it on another"]
    found = {}
    for g in GUIDES:
        text = g.read_text()
        assert text.startswith("---\ndescription: "), g.name
        title = re.search(r"^# (.+)$", text, re.M).group(1)
        found[title] = text
    assert sorted(found) == sorted(titles)
    for title, text in found.items():
        assert "## Try it" in text and "github.com/streamweights/streamweights" in text, title
        opening = text.split("\n# ", 1)[1].split("\n\n", 2)[1]
        assert len(re.findall(r"[.!?](?:\s|$)", opening)) == 2, f"{title}: two-sentence answer"
