"""Minimal stand-in for the Binary Ninja Python API, used only by the tests.

Only the names Hidden Ranges (and its tests) touch exist here.  This stand-in
was written for this repository and contains no Binary Ninja code: it
mirrors only the public interface (class, function and parameter names and
enum values) of the Binary Ninja Python API, which Vector 35 publishes under
the MIT license in binaryninja-api, so that the plugin can be tested without
Binary Ninja.  ``tests/test_api_conformance.py`` checks that interface
against a local installation when one is available.  State the tests inspect
(registered commands, settings, render layers, log lines, prompts, started
tasks) is recorded on module-level lists and classes; :func:`_reset` clears it.
"""

from __future__ import annotations

import contextlib
import enum
import json
import sys
import types as _types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__version__ = "6.0.0-fake"
IS_FAKE = True

# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------

LOG: List[Tuple[str, str]] = []


def log_debug(text: Any, logger: str = "") -> None:
    LOG.append(("debug", str(text)))


def log_info(text: Any, logger: str = "") -> None:
    LOG.append(("info", str(text)))


def log_warn(text: Any, logger: str = "") -> None:
    LOG.append(("warn", str(text)))


def log_error(text: Any, logger: str = "") -> None:
    LOG.append(("error", str(text)))


UI_ENABLED = False


def core_ui_enabled() -> bool:
    return UI_ENABLED


# ---------------------------------------------------------------------------
# enums: the members used here, with the numeric values of the public API (binaryninja.enums)
# ---------------------------------------------------------------------------


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class FunctionUpdateType(enum.IntEnum):
    UserFunctionUpdate = 0
    FullAutoFunctionUpdate = 1
    IncrementalAutoFunctionUpdate = 2


class InstructionTextTokenType(enum.IntEnum):
    TextToken = 0
    InstructionToken = 1
    OperandSeparatorToken = 2
    RegisterToken = 3
    IntegerToken = 4
    PossibleAddressToken = 5
    CommentToken = 29


class LinearDisassemblyLineType(enum.IntEnum):
    BlankLineType = 0
    BasicLineType = 1
    CodeDisassemblyLineType = 2
    DataVariableLineType = 3
    HexDumpLineType = 4
    FunctionHeaderLineType = 5
    FunctionHeaderStartLineType = 6
    FunctionHeaderEndLineType = 7
    FunctionContinuationLineType = 8
    LocalVariableLineType = 9
    LocalVariableListEndLineType = 10
    FunctionEndLineType = 11
    NoteStartLineType = 12
    NoteLineType = 13
    NoteEndLineType = 14
    SectionStartLineType = 15
    SectionEndLineType = 16
    SectionSeparatorLineType = 17
    NonContiguousSeparatorLineType = 18
    AnalysisWarningLineType = 19
    CollapsedFunctionEndLineType = 20


class RenderLayerDefaultEnableState(enum.IntEnum):
    DisabledByDefaultRenderLayerDefaultEnableState = 0
    EnabledByDefaultRenderLayerDefaultEnableState = 1
    AlwaysEnabledRenderLayerDefaultEnableState = 2


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

_SETTING_TYPES = {"array": list, "boolean": bool, "number": (int, float), "string": str, "object": dict}
_ALLOWED_PROPERTIES = {
    "title", "type", "sorted", "isSerialized", "enum", "enumDescriptions", "minValue", "maxValue",
    "precision", "default", "aliases", "description", "ignore", "message", "readOnly", "optional",
    "hidden", "requiresRestart", "uiSelectionAction",
}


class Settings:
    """Dictionary-backed settings that validate registrations like the core schema.

    Like the real default ``Settings()`` instance, every instance shares one store.
    """

    groups: Dict[str, str] = {}
    schema: Dict[str, Dict[str, Any]] = {}
    values: Dict[str, Any] = {}
    rejected: List[Tuple[str, str]] = []

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self._instance_id = instance_id

    def register_group(self, group: str, title: str) -> bool:
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        try:
            props = json.loads(properties)
        except ValueError:
            Settings.rejected.append((key, "invalid JSON"))
            return False
        problem = self._validate(key, props)
        if problem:
            Settings.rejected.append((key, problem))
            return False
        if key in Settings.schema:
            return False  # like Binary Ninja 6.0: a key is registered once; later calls return False
        Settings.schema[key] = props
        return True

    @staticmethod
    def _validate(key: str, props: Any) -> Optional[str]:
        if not isinstance(props, dict):
            return "properties must be an object"
        if "." not in key or key.split(".", 1)[0] not in Settings.groups:
            return "unknown group"
        for required in ("title", "type", "description"):
            if not isinstance(props.get(required), str) or not props[required]:
                return f"missing {required}"
        if props["type"] not in _SETTING_TYPES:
            return "bad type"
        unknown = set(props) - _ALLOWED_PROPERTIES
        if unknown:
            return f"unknown properties {sorted(unknown)}"
        if "default" not in props:
            return "missing default"
        default = props["default"]
        expected = _SETTING_TYPES[props["type"]]
        if (isinstance(default, bool) and props["type"] != "boolean") or not isinstance(default, expected):
            return "default has the wrong type"
        if props["type"] == "number":
            low, high = props.get("minValue"), props.get("maxValue")
            if (low is not None and default < low) or (high is not None and default > high):
                return "default outside minValue/maxValue"
        return None

    def contains(self, key: str) -> bool:
        return key in Settings.schema

    def _get(self, key: str) -> Any:
        if key not in Settings.schema:
            raise KeyError(f"setting {key!r} is not registered")
        return Settings.values.get(key, Settings.schema[key].get("default"))

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key))

    def _set(self, key: str, value: Any) -> bool:
        if key not in Settings.schema:
            return False
        Settings.values[key] = value
        return True

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value))

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value))

    @classmethod
    def _reset(cls) -> None:
        cls.groups = {}
        cls.schema = {}
        cls.values = {}
        cls.rejected = []


# ---------------------------------------------------------------------------
# plugin commands and background tasks
# ---------------------------------------------------------------------------


@dataclass
class RegisteredCommand:
    kind: str
    name: str
    description: str
    action: Callable[..., Any]
    is_valid: Optional[Callable[..., bool]]


class PluginCommand:
    registered: List[RegisteredCommand] = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable[..., Any], is_valid: Any) -> None:
        if not callable(action) or (is_valid is not None and not callable(is_valid)):
            raise TypeError("action and is_valid must be callable")
        cls.registered.append(RegisteredCommand(kind, name, description, action, is_valid))

    @classmethod
    def register(cls, name: str, description: str, action: Callable[..., Any],
                 is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable[..., Any],
                             is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(cls, name: str, description: str, action: Callable[..., Any],
                           is_valid: Optional[Callable[..., bool]] = None) -> None:
        cls._add("range", name, description, action, is_valid)

    @classmethod
    def _reset(cls) -> None:
        cls.registered = []


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self._progress = initial_progress_text
        self._can_cancel = can_cancel
        self._cancelled = False
        self._finished = False

    @property
    def progress(self) -> str:
        return self._progress

    @progress.setter
    def progress(self, value: str) -> None:
        self._progress = str(value)

    @property
    def can_cancel(self) -> bool:
        return self._can_cancel

    @property
    def finished(self) -> bool:
        return self._finished

    def finish(self) -> None:
        self._finished = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """Runs ``run()`` synchronously inside ``start()`` (then ``finish()``, like the real thread)."""

    started: List["BackgroundTaskThread"] = []

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        BackgroundTask.__init__(self, initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        pass


# ---------------------------------------------------------------------------
# interaction (scripted answers)
# ---------------------------------------------------------------------------

RESPONSES: Dict[str, List[Any]] = {}
PROMPTS: List[Tuple[str, str]] = []
MESSAGES: List[Tuple[str, str, Any, Any]] = []
REPORTS: List[Tuple[str, str, str]] = []


def queue_response(kind: str, value: Any) -> None:
    """Queue the answer for the next prompt of ``kind`` (text_line, message_box...)."""
    RESPONSES.setdefault(kind, []).append(value)


def _answer(kind: str, prompt: str) -> Any:
    PROMPTS.append((kind, prompt))
    queue = RESPONSES.get(kind)
    return queue.pop(0) if queue else None


def get_text_line_input(prompt: str, title: str) -> Optional[bytes]:
    # The real API returns the raw ``c_char_p`` value, i.e. bytes.
    value = _answer("text_line", prompt)
    return value.encode("utf-8") if isinstance(value, str) else value


def show_message_box(title: str, text: str, buttons: Any = MessageBoxButtonSet.OKButtonSet,
                     icon: Any = MessageBoxIcon.InformationIcon) -> Any:
    """Records the box; answers with the next queued ``message_box`` response (default: OK, or No for Yes/No)."""
    MESSAGES.append((title, text, buttons, icon))
    queue = RESPONSES.get("message_box")
    if queue:
        return queue.pop(0)
    if buttons == MessageBoxButtonSet.OKButtonSet:
        return MessageBoxButtonResult.OKButton
    return MessageBoxButtonResult.NoButton


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((title, contents, plaintext))


interaction = _types.ModuleType("binaryninja.interaction")
for _name in ("get_text_line_input", "show_message_box", "show_markdown_report"):
    setattr(interaction, _name, globals()[_name])
sys.modules["binaryninja.interaction"] = interaction

# ---------------------------------------------------------------------------
# architectures
# ---------------------------------------------------------------------------


class _ArchitectureMeta(type):
    def __getitem__(cls, name: str) -> "Architecture":
        return cls(name)


class Architecture(metaclass=_ArchitectureMeta):
    def __init__(self, name: str = "x86_64") -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


# ---------------------------------------------------------------------------
# disassembly lines and render layers
# ---------------------------------------------------------------------------


@dataclass
class InstructionTextToken:
    type: Any
    text: str
    value: int = 0
    size: int = 0
    operand: int = 0xFFFFFFFF
    context: int = 0
    address: int = 0
    confidence: int = 255
    typeNames: List[str] = field(default_factory=list)
    width: int = 0
    il_expr_index: int = 0xFFFFFFFFFFFFFFFF


class DisassemblyTextLine:
    def __init__(self, tokens: List[InstructionTextToken], address: Optional[int] = None, il_instr: Any = None,
                 color: Any = None, tags: Optional[List[Any]] = None, type_info: Any = None) -> None:
        self.tokens = tokens
        self.address = address
        self.il_instruction = il_instr
        self.highlight = color
        self.tags = tags or []
        self.type_info = type_info

    def __str__(self) -> str:
        return "".join(token.text for token in self.tokens)

    def __repr__(self) -> str:
        return f"<{self.address!r}: {self}>"


class LinearDisassemblyLine:
    def __init__(self, line_type: LinearDisassemblyLineType, func: Any, block: Any,
                 contents: DisassemblyTextLine, view: Any = None) -> None:
        self.type = line_type
        if view is None and func is not None:
            view = func.view
        self.view = view
        self.function = func
        self.block = block
        self.contents = contents

    def __str__(self) -> str:
        return str(self.contents)


class LinearViewObjectIdentifier:
    def __init__(self, name: str, start: Optional[int] = None, end: Optional[int] = None) -> None:
        self._name = name
        self._start = start
        self._end = end

    @property
    def name(self) -> str:
        return self._name


class LinearViewObject:
    def __init__(self, handle: Any = None, parent: Any = None, name: str = "Disassembly") -> None:
        self.handle = handle
        self._identifier = LinearViewObjectIdentifier(name)

    @property
    def identifier(self) -> LinearViewObjectIdentifier:
        return self._identifier


class FlowGraphNode:
    def __init__(self, graph: Any = None, lines: Optional[List[DisassemblyTextLine]] = None,
                 basic_block: Any = None) -> None:
        self.graph = graph
        self.lines = list(lines or [])
        self.basic_block = basic_block
        self.outgoing_edges: List[Any] = []


class FlowGraph:
    def __init__(self, nodes: Optional[List[FlowGraphNode]] = None) -> None:
        self._nodes = list(nodes or [])

    @property
    def nodes(self) -> List[FlowGraphNode]:
        return list(self._nodes)


class RenderLayer:
    """The Python side of ``binaryninja.RenderLayer``: registration and the default dispatch."""

    name: Optional[str] = None
    default_enable_state = RenderLayerDefaultEnableState.DisabledByDefaultRenderLayerDefaultEnableState
    registered: List["RenderLayer"] = []

    def __init__(self, handle: Any = None) -> None:
        self.handle = handle

    @classmethod
    def register(cls) -> None:
        layer = cls()
        assert layer.__class__.name is not None
        RenderLayer.registered.append(layer)

    def apply_to_disassembly_block(self, block: Any, lines: List[Any]) -> List[Any]:
        return lines

    def apply_to_low_level_il_block(self, block: Any, lines: List[Any]) -> List[Any]:
        return lines

    def apply_to_block(self, block: Any, lines: List[Any]) -> List[Any]:
        if not block.is_il:
            return self.apply_to_disassembly_block(block, lines)
        return self.apply_to_low_level_il_block(block, lines)

    def apply_to_flow_graph(self, graph: FlowGraph) -> None:
        for node in graph.nodes:
            lines = node.lines
            if node.basic_block is not None and isinstance(node.basic_block, BasicBlock):
                lines = self.apply_to_block(node.basic_block, lines)
            node.lines = lines

    def apply_to_linear_view_object(self, obj: Any, prev: Any, next: Any, lines: List[Any]) -> List[Any]:
        return lines


# ---------------------------------------------------------------------------
# analysis objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AddressRange:
    start: int
    end: int


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str) -> None:
        self._type = sym_type
        self._address = addr
        self._name = short_name

    @property
    def type(self) -> SymbolType:
        return self._type

    @property
    def address(self) -> int:
        return self._address

    @property
    def name(self) -> str:
        return self._name


Symbol = CoreSymbol


class BasicBlock:
    def __init__(self, start: int, end: int, view: Any = None, function: Any = None, is_il: bool = False) -> None:
        self._start = start
        self._end = end
        self._view = view
        self._func = function
        self._is_il = is_il

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._end

    @property
    def view(self) -> Any:
        return self._view

    @property
    def function(self) -> Any:
        return self._func

    @property
    def is_il(self) -> bool:
        return self._is_il


class Function:
    def __init__(self, view: "BinaryView", start: int, name: str, ranges: List[Tuple[int, int]]) -> None:
        self._view = view
        self._start = start
        self._name = name
        self._ranges = [AddressRange(low, high) for low, high in ranges]
        self.updates_required = 0

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def name(self) -> str:
        return self._name

    @property
    def address_ranges(self) -> List[AddressRange]:
        return list(self._ranges)

    def mark_updates_required(self, update_type: FunctionUpdateType = FunctionUpdateType.UserFunctionUpdate) -> None:
        self.updates_required += 1


class DataVariable:
    def __init__(self, view: "BinaryView", address: int) -> None:
        self.view = view
        self.address = address


class FileMetadata:
    _next_session = 1

    def __init__(self, filename: str = "sample.bin") -> None:
        self.filename = filename
        self._session_id = FileMetadata._next_session
        FileMetadata._next_session += 1

    @property
    def session_id(self) -> int:
        return self._session_id


class Segment:
    def __init__(self, start: int, length: int, flags: int = SegmentFlag.SegmentReadable) -> None:
        self._start = start
        self._length = length
        self._flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def executable(self) -> bool:
        return bool(self._flags & SegmentFlag.SegmentExecutable)


class BinaryView:
    """``bytearray``-backed stand-in for ``binaryninja.BinaryView``."""

    def __init__(self, data: bytes = b"", start: int = 0, *, arch: Optional[Architecture] = None,
                 filename: str = "sample.bin", segments: Optional[List[Segment]] = None) -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch
        self.file = FileMetadata(filename)
        executable = Segment(start, len(data), SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable)
        self._segments = list(segments) if segments is not None else ([executable] if data else [])
        self._functions: List[Function] = []
        self._blocks: List[BasicBlock] = []
        self._symbols: List[CoreSymbol] = []
        self._data_vars: Dict[int, DataVariable] = {}
        self.metadata: Dict[str, Any] = {}
        self.transactions = 0
        self.analysis_updates = 0

    # -- layout and data --------------------------------------------------------

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    def read(self, addr: int, length: int) -> bytes:
        offset = addr - self._start
        if offset < 0 or offset >= len(self._data) or length <= 0:
            return b""
        return bytes(self._data[offset:offset + length])

    # -- functions, blocks, symbols --------------------------------------------------

    @property
    def functions(self) -> List[Function]:
        return list(self._functions)

    def add_function(self, start: int, end: int, name: Optional[str] = None,
                     ranges: Optional[List[Tuple[int, int]]] = None,
                     blocks: Optional[List[Tuple[int, int]]] = None) -> Function:
        """Test helper: a function over ``[start, end)`` (or ``ranges``), with basic blocks and a symbol."""
        function = Function(self, start, name or f"sub_{start:x}", ranges or [(start, end)])
        self._functions.append(function)
        for low, high in blocks or [(start, end)]:
            self._blocks.append(BasicBlock(low, high, self, function))
        if name is not None:
            self._symbols.append(CoreSymbol(SymbolType.FunctionSymbol, start, name))
        return function

    def add_symbol(self, address: int, name: str, sym_type: SymbolType = SymbolType.DataSymbol) -> None:
        self._symbols.append(CoreSymbol(sym_type, address, name))

    def add_data_var(self, address: int) -> None:
        self._data_vars[address] = DataVariable(self, address)

    def get_functions_containing(self, addr: int, plat: Any = None) -> List[Function]:
        return [function for function in self._functions
                if any(item.start <= addr < item.end for item in function.address_ranges)]

    def get_basic_blocks_at(self, addr: int) -> List[BasicBlock]:
        return [block for block in self._blocks if block.start <= addr < block.end]

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        return next((symbol for symbol in self._symbols if symbol.address == addr), None)

    def get_symbols(self, start: Optional[int] = None, length: Optional[int] = None,
                    namespace: Any = None) -> List[CoreSymbol]:
        if start is None:
            return list(self._symbols)
        stop = start + (length if length is not None else 1)
        return [symbol for symbol in self._symbols if start <= symbol.address < stop]

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self._data_vars.get(addr)

    def get_next_data_var_start_after(self, addr: int) -> int:
        later = [address for address in self._data_vars if address > addr]
        return min(later) if later else self.end

    # -- metadata, undo, analysis -------------------------------------------------------

    def store_metadata(self, key: str, md: Any, flags: Any = None, isAuto: Optional[bool] = None) -> None:
        if not isinstance(md, (str, int, float, bool, bytes, list, dict)):
            raise ValueError("metadata must be a plain value")
        self.metadata[key] = md

    def query_metadata(self, key: str) -> Any:
        if key not in self.metadata:
            raise KeyError(key)
        return self.metadata[key]

    def remove_metadata(self, key: str) -> None:
        self.metadata.pop(key, None)

    @contextlib.contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        self.transactions += 1
        yield

    def update_analysis(self) -> None:
        self.analysis_updates += 1


FakeBinaryView = BinaryView


# ---------------------------------------------------------------------------
# test helpers
# ---------------------------------------------------------------------------


def _reset() -> None:
    """Forget everything recorded so far (registrations, settings, logs, prompts, tasks, layers)."""
    global UI_ENABLED
    UI_ENABLED = False
    LOG.clear()
    RESPONSES.clear()
    PROMPTS.clear()
    MESSAGES.clear()
    REPORTS.clear()
    Settings._reset()
    PluginCommand._reset()
    RenderLayer.registered = []
    BackgroundTaskThread.started = []
