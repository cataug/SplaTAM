from __future__ import annotations

import ast
import shutil
from pathlib import Path

ROOT = Path("/home/tahiti/SplaTAM")
TARGET = ROOT / "scripts" / "splatguard_slam.py"
BACKUP = ROOT / "scripts" / "splatguard_slam.py.pre_dataset_ast_fix"

if not TARGET.exists():
    raise FileNotFoundError(TARGET)

source = TARGET.read_text(encoding="utf-8")
tree = ast.parse(source)
lines = source.splitlines(keepends=True)

direct_imports = (
    "from datasets.gradslam_datasets.dataconfig import load_dataset_config\n"
    "from datasets.gradslam_datasets.replica import ReplicaDataset\n"
    "from datasets.gradslam_datasets.tum import TUMDataset\n"
)

new_get_dataset = '''def get_dataset(config_dict, basedir, sequence, **kwargs):
    """Create the Replica or TUM backend required by SplatGuard."""
    dataset_name = str(
        config_dict.get("dataset_name", "")
    ).strip().lower().replace("-", "_")

    if dataset_name == "replica":
        return ReplicaDataset(
            config_dict,
            basedir,
            sequence,
            **kwargs,
        )

    if dataset_name in {"tum", "tum_rgbd"}:
        return TUMDataset(
            config_dict,
            basedir,
            sequence,
            **kwargs,
        )

    raise ValueError(
        "SplatGuard currently supports only Replica and TUM RGB-D; "
        f"received dataset_name={dataset_name!r}"
    )
'''

edits: list[tuple[int, int, str]] = []

# Replace the old package-level import using AST line positions.
package_imports = [
    node
    for node in ast.walk(tree)
    if isinstance(node, ast.ImportFrom)
    and node.module == "datasets.gradslam_datasets"
]

if len(package_imports) > 1:
    raise RuntimeError(
        f"Expected at most one package-level dataset import, "
        f"found {len(package_imports)}"
    )

if len(package_imports) == 1:
    node = package_imports[0]

    if node.end_lineno is None:
        raise RuntimeError("Dataset import has no end_lineno")

    edits.append(
        (
            node.lineno - 1,
            node.end_lineno,
            direct_imports,
        )
    )
else:
    required = [
        "from datasets.gradslam_datasets.dataconfig import load_dataset_config",
        "from datasets.gradslam_datasets.replica import ReplicaDataset",
        "from datasets.gradslam_datasets.tum import TUMDataset",
    ]

    if not all(item in source for item in required):
        raise RuntimeError(
            "Neither the old package import nor all direct imports were found"
        )

# Replace get_dataset through AST positions, independently of formatting.
functions = [
    node
    for node in tree.body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    and node.name == "get_dataset"
]

if len(functions) != 1:
    raise RuntimeError(
        f"Expected exactly one get_dataset function, found {len(functions)}"
    )

function = functions[0]

if function.end_lineno is None:
    raise RuntimeError("get_dataset has no end_lineno")

edits.append(
    (
        function.lineno - 1,
        function.end_lineno,
        new_get_dataset + "\n",
    )
)

if not BACKUP.exists():
    shutil.copy2(TARGET, BACKUP)
    print(f"[BACKUP] {BACKUP}")

# Apply bottom-to-top so line numbers remain valid.
for start, end, replacement in sorted(
    edits,
    key=lambda item: item[0],
    reverse=True,
):
    lines[start:end] = [replacement]

patched = "".join(lines)

# Validate before writing.
ast.parse(patched)

TARGET.write_text(patched, encoding="utf-8")

print(f"[OK] Patched {TARGET}")
print("[OK] Source scripts/splatam.py was not modified")
print("[OK] Direct backends: ReplicaDataset, TUMDataset")
