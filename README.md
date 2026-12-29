# Hidden Ranges

Collapse address ranges in Binary Ninja's linear and graph disassembly into one summary line, as IDA's
hidden ranges do. Hide a selection or a basic block under a label, hide the int3, NOP and zero padding
between functions in one step, toggle all ranges into full view and back, and list what is hidden.
The ranges are stored in the view's metadata, so they survive saving and reopening the database.

A hidden range is drawn as a single line at the address of its first hidden line:

```
... hidden 48 bytes / 11 instructions: CRT startup checks [0x140001000 - 0x140001030]
```

The two addresses on the line are address tokens, so double-clicking one navigates to that end of the range.

## Installation

Install via the Extension Manager (Plugins > Manage Extensions), or clone this repository into your Binary
Ninja user plugins folder. Binary Ninja 6.0 (build 10601) or later is required.

## Usage

All commands are in the `Plugins > Hidden Ranges` menu and the command palette.

- `Plugins > Hidden Ranges > Hide Selection...` collapses the selected address range. You are asked for a
  label; an empty answer uses the demangled short name of the symbol at the start of the range, of the
  containing function (`in <function>`), or `hidden` (a default label is cut to 80 characters).
- `Plugins > Hidden Ranges > Hide Basic Block...` collapses the basic block under the cursor, with the same
  label prompt.
- `Plugins > Hidden Ranges > Unhide at Cursor` shows the hidden range that contains the cursor again. Put the
  cursor on a summary line to unhide that range.
- `Plugins > Hidden Ranges > Unhide All` shows every hidden range of the view again, after a confirmation.
- `Plugins > Hidden Ranges > Toggle Hidden Ranges` draws every hidden range in full, or collapses them again.
  Nothing is forgotten; the toggle lasts until the view is closed.
- `Plugins > Hidden Ranges > Hide Padding...` looks at the gaps between functions in executable segments and
  finds the filler right after one function and right before the next: `int3` (`0xCC`), `nop` and the
  multi-byte NOP encodings compilers emit for alignment (including MSVC's `66 66 0F 1F 84 ...` forms), the 32-bit `lea esi, [esi]` style forms of GCC and the
  `lea ecx, [ecx]`, `lea esp, [esp]`, `lea ebx, [ebx]` and `mov eax, eax` forms of MSVC on x86, the
  NOP words of AArch64, ARM and Thumb, and (optionally) zero bytes. It runs in the background, tells you how
  many runs and bytes it found, and hides them only after you agree. Each run is labelled
  `padding (int3)`, `padding (nop)`, `padding (zero)` or `padding (mixed)`. Padding never changes a range
  that is hidden already: such a range keeps its bytes and its label, only the bytes around it are hidden,
  and the question before hiding says how many runs overlapped one. The scan can be cancelled from the task
  list at any time, also inside one large gap.
- `Plugins > Hidden Ranges > List Hidden Ranges` opens a report with the start, end, size and label of every
  hidden range; the start addresses are links that navigate to the range. One line per range also goes to
  the log.

Overlapping ranges are resolved as you would expect: hiding over a range with another label replaces the
overlapped part, and ranges with the same label that touch or overlap are merged into one.

The collapsing is done by a render layer named "Hidden Ranges", enabled by default. It can be switched off
per view in Binary Ninja's render layer menu like any other render layer; the ranges stay stored.

## Settings

All settings are in the `hidden_ranges` group (Settings > Hidden Ranges).

| Key | Title | Default | Meaning |
| --- | --- | --- | --- |
| `hidden_ranges.paddingMinSize` | Padding Minimum Size | 4 | Hide Padding reports only runs of at least this many bytes. |
| `hidden_ranges.paddingZeroBytes` | Zero Bytes Are Padding | on | Runs of zero bytes between functions count as padding too. |
| `hidden_ranges.paddingGapReadLimit` | Padding Gap Read Limit | 1048576 | Bytes read from each end of one gap between functions; filler in the middle of a larger gap is not examined, and a run that reaches the end of what was read is reported with a warning and "at least N". |

## Limitations

- Only disassembly is collapsed: linear view and graph view of the disassembly. Lifted IL, LLIL, MLIL and HLIL
  views are drawn unchanged.
- In linear view, Binary Ninja renders each function or data region separately, so a range that spans
  several of them shows one summary line in each. The byte count on a summary line is always the size of the
  whole range. Hex-dump lines between functions (each drawn by Binary Ninja as its own object) are joined:
  a range over several of them shows a single summary line, at its first hex line, and that line leaves out
  the data-line count it cannot see. A hex line is hidden only when one range covers all of its bytes: a hex
  line that also holds bytes of no range, or of two ranges (a range that starts or ends partway through it),
  stays visible, and a range that ends on such a line has its summary line right after it, so every range
  still shows exactly one summary line.
- A basic block in graph view whose lines are all hidden keeps its node and edges and shows the summary line
  as its only line.
- Hide Padding reports filler only at the two ends of a gap between functions, never filler in the middle of
  a gap that also holds other bytes. In a gap that holds a symbol or data variable, only the filler before
  the first of them is considered. Gaps before the first and after the last function of a segment are not
  examined. Other architectures than x86, x86-64, AArch64, ARM and Thumb get zero-byte padding only.
- A hole between two address ranges of one function (for example dead code after a `jmp`) is handled
  apart from gaps between functions: there only an `int3` or NOP run right after the earlier block is
  reported. Bytes that end at the later block (they can be the tail of an instruction) and zero bytes are
  left out.
- When zero bytes count as padding, a run that ends (or starts) next to other bytes inside a gap keeps zero
  bytes only on the side of the function: zero bytes between `int3` or NOP filler and the other bytes may
  belong to a table or literal pool, so they are left visible. A gap that is filler from end to end is
  hidden whole.
- On the side of the function, zero bytes right after a function's code count as padding. A literal pool or
  inline table that starts with a zero word right after a function, with no symbol or data variable at it,
  is then hidden as `padding (zero)`; turn off Zero Bytes Are Padding for such binaries. MSVC's
  `mov edi, edi` (the first instruction of hot-patchable functions) is never taken for filler.
- A padding scan reports at most 100000 runs and stops there, saying so ("at least N"); runs hidden already
  are not counted, so a scan run again after hiding finds the next ones. A view holds at most 100000 hidden
  ranges: when hiding stops at that limit, a message says how many runs stayed visible.
- A padding scan examines at most 4194304 gaps between functions, in address order. A view with more gaps
  gets a warning and "at least N", and padding after that point is not looked for in that scan. Once its runs
  were hidden (or none were found), running Hide Padding again continues after the gaps already examined and
  says so; after the last gap the next scan starts from the beginning again. Where the scan continues is not
  saved with the database.
- When the address ranges of a function or segment cannot be read, come back empty (for example a function
  whose analysis Binary Ninja skipped) or are invalid, Hide Padding logs a warning, skips the gap that holds
  that function's start, and reports the runs it found as "at least N". The same applies when the view cannot
  list its functions or segments at all.
- In a gap longer than twice the Padding Gap Read Limit, only that many bytes are read from each end. When
  the filler at an end reaches the end of what was read, the run found there is a lower bound: Hide Padding
  logs a warning, says how many gaps were affected, and reports "at least N"; raise the limit to examine more.
  Bytes between functions that cannot be read are counted and reported the same way, and padding in those
  gaps may be missed.
- Labels are one line of at most 200 characters; longer labels are shortened and the log says so.
- The Toggle state is not saved; a reopened database shows its ranges collapsed.
- Hiding and unhiding cannot be undone with Edit > Undo: Binary Ninja 6.0 does not undo changes to the view
  metadata that holds the ranges. Use Unhide at Cursor or Unhide All instead.
- Stored entries that cannot be read (malformed, or past the limit of 100000 ranges) are skipped when the
  view is opened, and the log says how many. The next change to the hidden ranges stores only the ranges that
  were read, so the skipped entries are then gone for good.
- List Hidden Ranges shows the first 10000 ranges in its report; the log lists every range.
- Stored data written by a newer release of this plugin is not read and never overwritten; Unhide All offers
  to discard stored data that cannot be read.
- When the view's metadata cannot be read at all (the read fails), nothing is hidden and every change,
  including Hide Padding, is refused with a message until the read works again; the stored ranges are not
  touched. If writing the metadata fails, the command says so and the view shows what the metadata holds.

## Prior art

- IDA Pro (Hex-Rays, commercial) has hidden ranges, the model for this plugin's behaviour: collapse a range
  into one line with a description and expand it again.
- [Tanto](https://github.com/Vector35/tanto) (Vector 35, MIT) slices functions into smaller views and flow
  graphs for reading. Hidden Ranges instead collapses ranges in place in the normal linear and graph views.
- [Boilerplate Hider](https://github.com/y637F9QQ2x/boilerplate-hider) (MIT) hides recognised boilerplate
  statements in HLIL with a render layer; Hidden Ranges applies the same render layer approach to arbitrary
  user-chosen address ranges in disassembly.
- The feature is requested in Binary Ninja issues
  [#7366](https://github.com/Vector35/binaryninja-api/issues/7366) (code hiding in disassembly) and
  [#412](https://github.com/Vector35/binaryninja-api/issues/412) (show alignment bytes collapsed).

No code from these projects is used; this implementation follows the public Binary Ninja API documentation
and the instruction encodings published in the Intel and Arm architecture manuals. This project is not
affiliated with or endorsed by Vector 35, Hex-Rays or the authors of the projects above.

## Development

The core (`hidden_ranges/core/`) is pure Python and imports only the standard library; the tests run without
Binary Ninja against a stand-in package in `tests/fake_binaryninja/`.

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

| Variable | Effect |
| --- | --- |
| `BN_INSTALL_DIR` | Binary Ninja installation whose Python API sources `tests/test_api_conformance.py` compares the stand-in with (skipped when none is found). |
| `HIDDEN_RANGES_PERF` | Enables the timing assertions of `tests/test_core_scale.py` (off by default; the work and its functional checks always run). |

## License

`.github/workflows/release.yml` is copied from
[Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license); only an attribution
comment at the top of the file was added.

MIT, see [LICENSE](LICENSE).
