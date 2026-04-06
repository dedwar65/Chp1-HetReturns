#!/usr/bin/env python3

"""Create a clean Overleaf upload bundle for a LaTeX main file.

The exporter walks the TeX dependency graph starting from a main `.tex` file,
copies only the project files needed to compile it, preserves the relative
directory structure, writes a `Files.txt` inventory, and creates an Overleaf-
ready zip archive.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path
import re


TEXT_EXTENSIONS = {
    ".tex",
    ".sty",
    ".cls",
    ".bbx",
    ".cbx",
    ".lbx",
    ".cfg",
    ".def",
}

GRAPHICS_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg"]
BUILD_ARTIFACT_EXTENSIONS = {
    ".aux",
    ".bcf",
    ".bbl",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".lof",
    ".log",
    ".lot",
    ".nav",
    ".out",
    ".run.xml",
    ".snm",
    ".synctex.gz",
    ".toc",
    ".xdv",
}
BUILD_ARTIFACT_NAME_SUFFIXES = (
    ".aux",
    ".bcf",
    ".bbl",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".lof",
    ".log",
    ".lot",
    ".nav",
    ".out",
    ".run.xml",
    ".snm",
    ".synctex.gz",
    ".toc",
    "-blx.bib",
)


def strip_comments(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        escaped = False
        out = []
        for char in line:
            if char == "%" and not escaped:
                break
            out.append(char)
            escaped = char == "\\" and not escaped
            if char != "\\":
                escaped = False
        lines.append("".join(out))
    return "\n".join(lines)


def find_matches(pattern: str, text: str) -> list[str]:
    return re.findall(pattern, text, flags=re.MULTILINE | re.DOTALL)


def resolve_candidate(
    root: Path,
    current_file: Path,
    spec: str,
    default_exts: list[str],
) -> Path | None:
    spec = spec.strip()
    if not spec or "\\" in spec:
        return None

    raw = Path(spec)
    candidates: list[Path] = []

    if raw.suffix:
        candidates.append(raw)
    else:
        candidates.append(raw)
        for ext in default_exts:
            candidates.append(Path(f"{spec}{ext}"))

    search_roots = [current_file.parent, root]

    for search_root in search_roots:
        for candidate in candidates:
            resolved = (search_root / candidate).resolve()
            try:
                resolved.relative_to(root)
            except ValueError:
                continue
            if resolved.exists() and resolved.is_file():
                return resolved
    return None


def is_build_artifact(path: Path) -> bool:
    name = path.name
    return path.suffix in BUILD_ARTIFACT_EXTENSIONS or any(
        name.endswith(suffix) for suffix in BUILD_ARTIFACT_NAME_SUFFIXES
    )


def add_dependency(
    dependency: Path,
    root: Path,
    required: set[Path],
    queue: list[Path],
) -> None:
    dependency = dependency.resolve()
    try:
        dependency.relative_to(root)
    except ValueError:
        return

    if dependency in required:
        return

    if is_build_artifact(dependency):
        return

    required.add(dependency)
    if dependency.suffix in TEXT_EXTENSIONS:
        queue.append(dependency)


def scan_text_file(
    root: Path,
    tex_file: Path,
    required: set[Path],
    queue: list[Path],
) -> None:
    text = strip_comments(tex_file.read_text(encoding="utf-8"))

    include_specs = []
    include_specs.extend(find_matches(r"\\(?:input|include|subfile)\{([^}]+)\}", text))

    for spec in include_specs:
        resolved = resolve_candidate(root, tex_file, spec, [".tex"])
        if resolved:
            add_dependency(resolved, root, required, queue)

    for spec in find_matches(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        resolved = resolve_candidate(root, tex_file, spec, GRAPHICS_EXTENSIONS)
        if resolved:
            add_dependency(resolved, root, required, queue)

    for spec in find_matches(r"\\addbibresource(?:\[[^\]]*\])?\{([^}]+)\}", text):
        resolved = resolve_candidate(root, tex_file, spec, [".bib"])
        if resolved:
            add_dependency(resolved, root, required, queue)

    for group in find_matches(r"\\bibliography\{([^}]+)\}", text):
        for spec in group.split(","):
            resolved = resolve_candidate(root, tex_file, spec, [".bib"])
            if resolved:
                add_dependency(resolved, root, required, queue)

    for spec in find_matches(r"\\bibliographystyle\{([^}]+)\}", text):
        resolved = resolve_candidate(root, tex_file, spec, [".bst"])
        if resolved:
            add_dependency(resolved, root, required, queue)

    for spec in find_matches(r"\\documentclass(?:\[[^\]]*\])?\{([^}]+)\}", text):
        for cls in spec.split(","):
            resolved = resolve_candidate(root, tex_file, cls, [".cls"])
            if resolved:
                add_dependency(resolved, root, required, queue)

    for spec in find_matches(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", text):
        for package in spec.split(","):
            resolved = resolve_candidate(root, tex_file, package, [".sty"])
            if resolved:
                add_dependency(resolved, root, required, queue)


def collect_fls_inputs(root: Path, main_tex: Path) -> set[Path]:
    fls_path = main_tex.with_suffix(".fls")
    collected: set[Path] = set()
    if not fls_path.exists():
        return collected

    for line in fls_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("INPUT "):
            continue
        candidate = Path(line[6:]).expanduser()
        if not candidate.is_absolute():
            candidate = (root / candidate).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            continue
        if candidate.exists() and candidate.is_file() and not is_build_artifact(candidate):
            collected.add(candidate)
    return collected


def create_bundle(root: Path, main_tex: Path, output_dir: Path) -> list[Path]:
    required: set[Path] = set()
    queue: list[Path] = []

    add_dependency(main_tex, root, required, queue)

    while queue:
        current = queue.pop()
        scan_text_file(root, current, required, queue)

    for dependency in collect_fls_inputs(root, main_tex):
        add_dependency(dependency, root, required, queue)

    while queue:
        current = queue.pop()
        scan_text_file(root, current, required, queue)

    if output_dir.exists():
        if output_dir.resolve() in {root, root.parent}:
            raise RuntimeError(f"Refusing to overwrite unsafe output dir: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for source in sorted(required):
        rel = source.relative_to(root)
        destination = output_dir / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append(rel)

    files_txt = output_dir / "Files.txt"
    files_txt.write_text(
        "Main file: "
        + str(main_tex.relative_to(root))
        + "\n\nIncluded files:\n"
        + "\n".join(str(path) for path in copied)
        + "\n",
        encoding="utf-8",
    )

    return copied


def create_zip(bundle_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(bundle_dir.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(bundle_dir))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "main_tex",
        help="Main TeX file to export, for example Chp1.tex",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to write the Overleaf bundle into",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Skip creation of the zip file",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path.cwd().resolve()
    main_tex = (root / args.main_tex).resolve()

    if not main_tex.exists():
        print(f"Main file not found: {args.main_tex}", file=sys.stderr)
        return 1

    bundle_name = main_tex.stem
    output_dir = (
        (root / args.output_dir).resolve()
        if args.output_dir
        else (root / "overleaf" / bundle_name).resolve()
    )

    copied = create_bundle(root, main_tex, output_dir)
    print(f"Exported {len(copied)} project files to {output_dir}")

    if not args.no_zip:
        zip_path = output_dir.with_suffix(".zip")
        create_zip(output_dir, zip_path)
        print(f"Created zip archive {zip_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
