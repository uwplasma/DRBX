"""Narrow MMS checkpoint compatibility for audited source changes."""

from pathlib import Path

from ..fci_nodal._hashing import sha256_file

# SHA-256 of the canonical map of .py and .json files under fci_nodal.
# The historical version is the published Ampère commit bbb5a41.
_PARENT_TREE = '735f70d8c8fbc6fe879e7e939f7928f21eef4f011e501c114b103c627645a9d1'
_REPORTING_TREE = '90951473fc1fc53ba0cbf8613d95322820b6deed3a99145662c590fe95714d31'
_CPU_TRIM_TREE = 'b8fceeb3d5152d17070dcef928c64659ef629058b9e098a305860fafb4d57c20'
_REPORTING_HELPER = '97540a3b9be277f73634d8b168b602fccdbeb5289138b154e2d1d505db26c1d6'

# Only the exact CPU MMS code manifests emitted by the historical workers are eligible.
_PARENT_MMS_MANIFEST = "0de13cd83c29cf48a92f778cbd91f139c4fb765ea7315b6e106e6c28998a0a10"

# Reviewed reporting commit ec7f59a and its original polygon packing file.
_REPORTING_MMS_MANIFEST = "265e97a141ec3ff1423d51bc066f23513dab422d912747b9de9f3d4ba1369c2b"
_REPORTING_POLYGON = {
    "operator_build/parallel/polygon_quadrature.py": "386fef1679167c66dc9f7792359e80578002b39107e4986b2744c361ed93b520",
}

_PARENT_CHANGED_FILES = {
    "case/_mms_stages.py": "97b239ee2af9539ef52e3e6e7a750e074bc62b540e459e45ae6591361107c542",
    "case/_rank_launch.py": "e833c51fb0514ffa0d734557a0edd4557eb8e5198c58975c4ab1f05cbdaa9a6e",
    "case/_receipts.py": "7e65a028efede52715c32797235bc87bd1c89a813bb2db0b109392781030b4cc",
    "case/case.py": "5428cc2e2081b24be7093eeb998bd4afa28aa24d051ddfb2f124e0cc1d1e938f",
    "deck.py": "4f3633a1cadb4a6abd9c5e1bda3e95f5fa64c238bfe105e569e87ac854ffb44a",
}


def accepts_reporting_parent(root, recorded, files, current, identity):
    """Accept known historical manifests after verifying both complete source trees."""
    if recorded not in (_PARENT_MMS_MANIFEST, _REPORTING_MMS_MANIFEST) or files.keys() != current.keys():
        return False
    if sha256_file(Path(__file__).with_name("_mms_resources.py")) != _REPORTING_HELPER:
        return False
    published = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in root.rglob("*") if path.is_file() and path.suffix in {".py", ".json"}
    }
    tree = identity(published)
    if tree == _CPU_TRIM_TREE:
        reporting = published | _REPORTING_POLYGON
        if identity(reporting) != _REPORTING_TREE:
            return False
    elif tree == _REPORTING_TREE and recorded == _PARENT_MMS_MANIFEST:
        reporting = published
    else:
        return False
    if recorded == _REPORTING_MMS_MANIFEST:
        return all(reporting.get(name) == value for name, value in files.items())
    before = reporting | _PARENT_CHANGED_FILES
    return identity(before) == _PARENT_TREE and all(before.get(name) == value for name, value in files.items())
