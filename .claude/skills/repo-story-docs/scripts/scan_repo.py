"""List candidate projects in a repository, with the signals used to tier them.

Usage: python3 scan_repo.py <path-to-repo>
"""
import re
import subprocess
import sys
from pathlib import Path

MANIFESTS = {"package.json", "pyproject.toml", "requirements.txt", "Cargo.toml", "go.mod", "pom.xml",
             "build.gradle", "build.gradle.kts", "Gemfile", "Dockerfile"}
CODE = {".py", ".ipynb", ".js", ".ts", ".tsx", ".java", ".kt", ".go", ".rs", ".rb", ".sql", ".r"}
SKIP = {".git", "node_modules", "venv", ".venv", "dist", "build", "__pycache__", ".claude"}
AGENTIC = re.compile(r"langgraph|langchain|agno|crewai|autogen|anthropic|openai|mastra|groq|llama.?index|tool_use|system_prompt", re.I)


def files(root):
    for p in root.rglob("*"):
        if p.is_file() and not SKIP & set(p.relative_to(root).parts):
            yield p


def main(repo):
    shallow = subprocess.run(["git", "-C", str(repo), "rev-parse", "--is-shallow-repository"], capture_output=True, text=True).stdout.strip()
    if shallow == "true":
        print("Shallow clone: run 'git fetch --unshallow' before trusting commit counts or dates.")
    all_files = list(files(repo))
    roots = {f.parent for f in all_files if f.name in MANIFESTS or f.name.lower() == "readme.md"}
    # Keep the outermost folder of each project. The repository root counts only if it has its own manifest.
    if not any((repo / m).exists() for m in MANIFESTS):
        roots.discard(repo)
    # A folder with no manifest that holds two or more projects is a container, not a project.
    roots = {r for r in roots
             if any((r / m).exists() for m in MANIFESTS) or sum(r in o.parents for o in roots) < 2}
    # Then keep the outermost folder of each project.
    projects = sorted(r for r in roots if not any(o != r and o in r.parents for o in roots))
    if not projects:
        projects = [repo]
    for root in projects:
        mine = [f for f in all_files if root == f.parent or root in f.parents]
        text = ""
        for f in mine:
            if f.suffix in {".py", ".ts", ".js", ".toml", ".json", ".txt", ".md"} and f.stat().st_size < 200_000:
                text += f.read_text(errors="ignore")
        log = subprocess.run(["git", "-C", str(repo), "log", "--format=%as", "--", str(root)],
                             capture_output=True, text=True).stdout.split()
        readme = next((f for f in mine if f.parent == root and f.name.lower() == "readme.md"), None)
        print(f"\n## {root.relative_to(repo) if root != repo else '.'}")
        print(f"files: {len(mine)}, commits: {len(log)}" + (f" ({log[-1]} to {log[0]})" if log else ""))
        print(f"readme: {len(readme.read_text(errors='ignore').split())} words" if readme else "readme: none")
        print(f"tests: {sum('test' in f.name.lower() for f in mine)} files")
        print(f"results/evals: {sum(bool(re.search(r'eval|result|metric|score', f.name, re.I)) for f in mine)} files")
        print(f"looks agentic: {'yes' if AGENTIC.search(text) else 'no'}")

    # Code that belongs to no listed project is easy to miss, so name its folders.
    loose = {f.parent for f in all_files if f.suffix in CODE and not any(r == f.parent or r in f.parents for r in projects)}
    loose = sorted(d for d in loose if not any(o != d and o in d.parents for o in loose))
    if loose:
        print("\n## Also check: code with no README or manifest")
        for d in loose:
            print(f"- {d.relative_to(repo) if d != repo else '.'}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
