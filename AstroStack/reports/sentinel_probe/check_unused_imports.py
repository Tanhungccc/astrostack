"""AST-based unused-import detector for selected modules."""
import ast
import sys
from pathlib import Path

FILES = [
    r"D:\tapcode\AstroStack\src\astrostack\backends.py",
    r"D:\tapcode\AstroStack\src\astrostack\pipeline.py",
    r"D:\tapcode\AstroStack\src\astrostack\fits_stack.py",
]

for path in FILES:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    imported = {}  # name -> lineno
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imported[(a.asname or a.name.split(".")[0])] = node.lineno
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "*":
                    continue
                imported[(a.asname or a.name)] = node.lineno
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            pass
    # string annotations / __all__ handled via Name walk only; report candidates
    unused = {n: ln for n, ln in imported.items() if n not in used}
    print(f"== {Path(path).name}")
    if unused:
        for n, ln in sorted(unused.items(), key=lambda x: x[1]):
            print(f"   line {ln}: import '{n}' unused")
    else:
        print("   no unused imports detected")
