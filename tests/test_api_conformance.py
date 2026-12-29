"""Check the Binary Ninja API surface Hidden Ranges uses against a real installation.

The real ``binaryninja`` package cannot be imported without a licensed core,
so its Python sources are parsed with ``ast`` instead.  The module is skipped
when no installation is found; set ``BN_INSTALL_DIR`` to point at one.
"""

from __future__ import annotations

import ast
import inspect
import os

import binaryninja as fake
import pytest


def _candidates():
    env = os.environ.get("BN_INSTALL_DIR")
    if env:
        yield env
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield os.path.join(local, "Programs", "Vector35", "BinaryNinja")
    yield r"C:\Program Files\Vector35\BinaryNinja"
    yield "/Applications/Binary Ninja.app/Contents/Resources"
    yield os.path.expanduser("~/binaryninja")
    yield "/opt/binaryninja"


def _api_dir():
    for base in _candidates():
        path = os.path.join(base, "python", "binaryninja")
        if os.path.isfile(os.path.join(path, "__init__.py")) and os.path.isfile(os.path.join(path, "binaryview.py")):
            return path
    return None


API = _api_dir()
if API is None:
    pytest.skip("no Binary Ninja installation found (set BN_INSTALL_DIR)", allow_module_level=True)

_TREES: dict[str, ast.Module] = {}


def tree(module):
    if module not in _TREES:
        with open(os.path.join(API, module), encoding="utf-8") as handle:
            _TREES[module] = ast.parse(handle.read())
    return _TREES[module]


def find_class(module, name):
    for node in tree(module).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"{module}: class {name} not found")


def member(module, class_name, name):
    container = find_class(module, class_name).body if class_name else tree(module).body
    for node in container:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node
    raise AssertionError(f"{module}: {class_name or '<module>'}.{name} not found")


def parameters(function):
    args = function.args
    names = [arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs]
    return [name for name in names if name not in ("self", "cls")]


# (module, class or None, member, expected leading parameters, or None for "must exist")
SIGNATURES = [
    ("plugin.py", "PluginCommand", "register", ["name", "description", "action", "is_valid"]),
    ("plugin.py", "PluginCommand", "register_for_address", ["name", "description", "action", "is_valid"]),
    ("plugin.py", "PluginCommand", "register_for_range", ["name", "description", "action", "is_valid"]),
    ("plugin.py", "BackgroundTaskThread", "__init__", ["initial_progress_text", "can_cancel"]),
    ("plugin.py", "BackgroundTaskThread", "start", []),
    ("plugin.py", "BackgroundTaskThread", "run", []),
    ("plugin.py", "BackgroundTask", "progress", []),
    ("plugin.py", "BackgroundTask", "finished", []),
    ("plugin.py", "BackgroundTask", "can_cancel", []),
    ("plugin.py", "BackgroundTask", "finish", []),
    ("plugin.py", "BackgroundTask", "cancelled", []),
    ("plugin.py", "BackgroundTask", "cancel", []),
    ("settings.py", "Settings", "register_group", ["group", "title"]),
    ("settings.py", "Settings", "register_setting", ["key", "properties"]),
    ("settings.py", "Settings", "contains", ["key"]),
    ("settings.py", "Settings", "get_bool", ["key", "resource"]),
    ("settings.py", "Settings", "get_integer", ["key", "resource"]),
    ("settings.py", "Settings", "set_bool", ["key", "value", "resource", "scope"]),
    ("settings.py", "Settings", "set_integer", ["key", "value", "resource", "scope"]),
    ("interaction.py", None, "get_text_line_input", ["prompt", "title"]),
    ("interaction.py", None, "show_message_box", ["title", "text", "buttons", "icon"]),
    ("interaction.py", None, "show_markdown_report", ["title", "contents", "plaintext"]),
    ("log.py", None, "log_debug", ["text", "logger"]),
    ("log.py", None, "log_info", ["text", "logger"]),
    ("log.py", None, "log_warn", ["text", "logger"]),
    ("log.py", None, "log_error", ["text", "logger"]),
    ("__init__.py", None, "core_ui_enabled", []),
    ("binaryview.py", "BinaryView", "functions", []),
    ("binaryview.py", "BinaryView", "segments", []),
    ("binaryview.py", "BinaryView", "arch", None),
    ("binaryview.py", "BinaryView", "file", None),
    ("binaryview.py", "BinaryView", "read", ["addr", "length"]),
    ("binaryview.py", "BinaryView", "get_symbol_at", ["addr", "namespace"]),
    ("binaryview.py", "BinaryView", "get_symbols", ["start", "length", "namespace"]),
    ("binaryview.py", "BinaryView", "get_functions_containing", ["addr", "plat"]),
    ("binaryview.py", "BinaryView", "get_basic_blocks_at", ["addr"]),
    ("binaryview.py", "BinaryView", "get_data_var_at", ["addr"]),
    ("binaryview.py", "BinaryView", "get_next_data_var_start_after", ["addr"]),
    ("binaryview.py", "BinaryView", "store_metadata", ["key", "md", "flags", "isAuto"]),
    ("binaryview.py", "BinaryView", "query_metadata", ["key"]),
    ("binaryview.py", "BinaryView", "remove_metadata", ["key"]),
    ("binaryview.py", "BinaryView", "undoable_transaction", []),
    ("binaryview.py", "BinaryView", "update_analysis", []),
    ("binaryview.py", "Segment", "start", []),
    ("binaryview.py", "Segment", "end", []),
    ("binaryview.py", "Segment", "executable", []),
    ("filemetadata.py", "FileMetadata", "filename", None),
    ("filemetadata.py", "FileMetadata", "session_id", []),
    ("function.py", "Function", "start", []),
    ("function.py", "Function", "name", []),
    ("function.py", "Function", "view", []),
    ("function.py", "Function", "address_ranges", []),
    ("function.py", "Function", "mark_updates_required", ["update_type"]),
    ("function.py", "DisassemblyTextLine", "__init__", ["tokens", "address", "il_instr", "color", "tags",
                                                        "type_info"]),
    ("function.py", "DisassemblyTextLine", "tokens", None),
    ("function.py", "DisassemblyTextLine", "address", None),
    ("architecture.py", "InstructionTextToken", "type", None),
    ("architecture.py", "InstructionTextToken", "text", None),
    ("architecture.py", "InstructionTextToken", "value", None),
    ("architecture.py", "Architecture", "name", None),
    ("basicblock.py", "BasicBlock", "start", []),
    ("basicblock.py", "BasicBlock", "end", []),
    ("basicblock.py", "BasicBlock", "view", []),
    ("basicblock.py", "BasicBlock", "function", []),
    ("basicblock.py", "BasicBlock", "is_il", []),
    ("lineardisassembly.py", "LinearDisassemblyLine", "__init__", ["line_type", "func", "block", "contents", "view"]),
    ("lineardisassembly.py", "LinearViewObject", "identifier", []),
    ("lineardisassembly.py", "LinearViewObject", "start", []),
    ("lineardisassembly.py", "LinearViewObject", "end", []),
    ("lineardisassembly.py", "LinearViewObjectIdentifier", "name", []),
    ("renderlayer.py", "RenderLayer", "name", None),
    ("renderlayer.py", "RenderLayer", "default_enable_state", None),
    ("renderlayer.py", "RenderLayer", "register", []),
    ("renderlayer.py", "RenderLayer", "apply_to_disassembly_block", ["block", "lines"]),
    ("renderlayer.py", "RenderLayer", "apply_to_block", ["block", "lines"]),
    ("renderlayer.py", "RenderLayer", "apply_to_flow_graph", ["graph"]),
    ("renderlayer.py", "RenderLayer", "apply_to_linear_view_object", ["obj", "prev", "next", "lines"]),
    ("flowgraph.py", "FlowGraphNode", "lines", None),
    ("flowgraph.py", "FlowGraphNode", "basic_block", None),
    ("flowgraph.py", "FlowGraph", "nodes", []),
    ("types.py", "CoreSymbol", "address", []),
    ("types.py", "CoreSymbol", "name", []),
    ("types.py", "CoreSymbol", "short_name", []),
    ("types.py", "CoreSymbol", "full_name", []),
    ("types.py", "CoreSymbol", "raw_name", []),
    ("function.py", "Function", "symbol", []),
    ("variable.py", "AddressRange", "start", None),
    ("variable.py", "AddressRange", "end", None),
]


@pytest.mark.parametrize("module, class_name, name, expected", SIGNATURES, ids=lambda value: str(value))
def test_real_api_signature(module, class_name, name, expected):
    node = member(module, class_name, name)
    if expected is None:
        return
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)), name
    assert parameters(node)[: len(expected)] == expected


@pytest.mark.parametrize("module, class_name, name, expected", [s for s in SIGNATURES if s[3] is not None],
                         ids=lambda value: str(value))
def test_fake_matches_real_signature(module, class_name, name, expected):
    owner = getattr(fake, class_name) if class_name else fake
    target = getattr(owner, name)
    target = getattr(target, "fget", target)
    names = [p for p in inspect.signature(target).parameters if p not in ("self", "cls")]
    assert names[: len(expected)] == expected


def _enum_values(module, class_name):
    values = {}
    for node in find_class(module, class_name).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value.value
    return values


@pytest.mark.parametrize(
    "name",
    ["SymbolType", "MessageBoxButtonSet", "MessageBoxIcon", "MessageBoxButtonResult", "SegmentFlag", "SettingsScope",
     "FunctionUpdateType", "InstructionTextTokenType", "LinearDisassemblyLineType", "RenderLayerDefaultEnableState"],
)
def test_fake_enum_values_match(name):
    real = _enum_values("enums.py", name)
    for member_ in getattr(fake, name):
        assert real.get(member_.name) == member_.value, (name, member_.name)


def _star_exports():
    """Names importable as ``binaryninja.<name>`` (star imports and explicit imports in __init__)."""
    init = tree("__init__.py")
    names = {node.name for node in init.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    for node in init.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            if any(alias.name == "*" for alias in node.names):
                module_tree = tree(f"{node.module}.py")
                declared = None
                for item in module_tree.body:
                    if isinstance(item, ast.Assign) and any(getattr(t, "id", None) == "__all__" for t in item.targets):
                        declared = {elt.value for elt in item.value.elts}
                for item in module_tree.body:
                    found = set()
                    if isinstance(item, (ast.FunctionDef, ast.ClassDef)):
                        found = {item.name}
                    elif isinstance(item, ast.ImportFrom):
                        found = {alias.asname or alias.name for alias in item.names}
                    elif isinstance(item, ast.Assign):
                        found = {t.id for t in item.targets if isinstance(t, ast.Name)}
                    names |= {n for n in found if not n.startswith("_") and (declared is None or n in declared)}
            else:
                names |= {alias.asname or alias.name for alias in node.names}
    return names


def test_plugin_uses_only_names_the_real_package_exports():
    """Every ``from binaryninja import X`` and ``binaryninja.X`` in the glue modules exists for real."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    package = next(e.path for e in os.scandir(root) if e.is_dir() and os.path.isfile(os.path.join(e.path, "plugin.py")))
    referenced = set()
    for name in ("bn_adapter.py", "plugin.py"):
        with open(os.path.join(package, name), encoding="utf-8") as handle:
            module_tree = ast.parse(handle.read())
        for node in ast.walk(module_tree):
            if isinstance(node, ast.ImportFrom) and node.module == "binaryninja":
                referenced |= {alias.name for alias in node.names}
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in (
                    "binaryninja", "bn"):
                referenced.add(node.attr)
    assert referenced, "the glue modules should use the API"
    assert referenced <= _star_exports(), sorted(referenced - _star_exports())
    assert all(hasattr(fake, name) for name in referenced)
