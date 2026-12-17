"""Structure-first XLSX extraction for semi-structured spreadsheets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from openpyxl.utils import get_column_letter

from rag_builder.models import ParsedBlock


@dataclass(frozen=True)
class CellStyle:
    bold: bool = False
    horizontal: str | None = None
    vertical: str | None = None
    fill_rgb: str | None = None
    has_fill: bool = False
    has_border: bool = False

    @property
    def is_dark_fill(self) -> bool:
        if not self.fill_rgb:
            return False
        rgb = self.fill_rgb[-6:]
        try:
            red = int(rgb[0:2], 16)
            green = int(rgb[2:4], 16)
            blue = int(rgb[4:6], 16)
        except ValueError:
            return False
        return (red * 0.299 + green * 0.587 + blue * 0.114) < 120


@dataclass(frozen=True)
class CellModel:
    row: int
    column: int
    address: str
    value: Any = None
    text: str | None = None
    style: CellStyle = field(default_factory=CellStyle)
    merged_range: str | None = None
    merge_parent: tuple[int, int] | None = None
    row_span: int = 1
    column_span: int = 1

    @property
    def has_content(self) -> bool:
        return self.text not in (None, "")


@dataclass(frozen=True)
class SheetModel:
    name: str
    cells: dict[tuple[int, int], CellModel]
    max_row: int
    max_column: int
    hidden_rows: set[int] = field(default_factory=set)
    hidden_columns: set[int] = field(default_factory=set)

    def cell(self, row: int, column: int) -> CellModel | None:
        return self.cells.get((row, column))

    def text_at(
        self,
        row: int,
        column: int,
        *,
        inherit_vertical: bool = False,
        inherit_horizontal: bool = False,
    ) -> str | None:
        cell = self.cell(row, column)
        if cell is None:
            return None
        if cell.text:
            return cell.text
        if not cell.merge_parent:
            return None
        parent = self.cell(*cell.merge_parent)
        if parent is None or not parent.text:
            return None
        if inherit_vertical and parent.row_span > 1 and parent.column_span == 1:
            return parent.text
        if inherit_horizontal and parent.column_span > 1:
            return parent.text
        return None

    def raw_row_has_content(self, row: int, min_col: int, max_col: int) -> bool:
        return any(
            bool((self.cell(row, column) and self.cell(row, column).text))
            for column in range(min_col, max_col + 1)
        )


@dataclass
class SheetRegion:
    region_id: str
    min_row: int
    max_row: int
    min_col: int
    max_col: int
    region_type: str = "unknown_layout"
    confidence: float = 0.5

    @property
    def width(self) -> int:
        return self.max_col - self.min_col + 1

    @property
    def height(self) -> int:
        return self.max_row - self.min_row + 1

    @property
    def cell_range(self) -> str:
        start = f"{get_column_letter(self.min_col)}{self.min_row}"
        end = f"{get_column_letter(self.max_col)}{self.max_row}"
        return f"{start}:{end}"


class ExcelStructureExtractor:
    """Convert XLSX sheets into structure-aware parsed blocks."""

    def extract(self, workbook: Any) -> list[ParsedBlock]:
        blocks: list[ParsedBlock] = []
        detector = RegionDetector()
        classifier = RegionClassifier()

        for worksheet in workbook.worksheets:
            sheet = self._sheet_model(worksheet)
            if not any(cell.has_content for cell in sheet.cells.values()):
                continue
            for region in detector.detect(sheet):
                classifier.classify(sheet, region)
                blocks.extend(LogicalRecordBuilder(sheet).build(region))

        return blocks

    def _sheet_model(self, worksheet: Any) -> SheetModel:
        hidden_rows = {
            index for index, dim in worksheet.row_dimensions.items() if dim.hidden
        }
        hidden_columns = {
            self._column_index(col)
            for col, dim in worksheet.column_dimensions.items()
            if dim.hidden
        }
        hidden_columns.discard(None)

        merge_lookup: dict[tuple[int, int], tuple[str, tuple[int, int], int, int]] = {}
        for merged_range in worksheet.merged_cells.ranges:
            parent = (merged_range.min_row, merged_range.min_col)
            row_span = merged_range.max_row - merged_range.min_row + 1
            col_span = merged_range.max_col - merged_range.min_col + 1
            for row in range(merged_range.min_row, merged_range.max_row + 1):
                for col in range(merged_range.min_col, merged_range.max_col + 1):
                    merge_lookup[(row, col)] = (str(merged_range), parent, row_span, col_span)

        cells: dict[tuple[int, int], CellModel] = {}
        for row in range(1, worksheet.max_row + 1):
            if row in hidden_rows:
                continue
            for col in range(1, worksheet.max_column + 1):
                if col in hidden_columns:
                    continue
                op_cell = worksheet.cell(row=row, column=col)
                merged = merge_lookup.get((row, col))
                value = op_cell.value
                cells[(row, col)] = CellModel(
                    row=row,
                    column=col,
                    address=op_cell.coordinate,
                    value=value,
                    text=_clean_text(value),
                    style=self._cell_style(op_cell),
                    merged_range=merged[0] if merged else None,
                    merge_parent=merged[1] if merged else None,
                    row_span=merged[2] if merged else 1,
                    column_span=merged[3] if merged else 1,
                )

        return SheetModel(
            name=worksheet.title,
            cells=cells,
            max_row=worksheet.max_row,
            max_column=worksheet.max_column,
            hidden_rows=hidden_rows,
            hidden_columns={c for c in hidden_columns if c is not None},
        )

    def _cell_style(self, cell: Any) -> CellStyle:
        fill = cell.fill
        fill_rgb = None
        if fill and fill.fgColor and fill.fgColor.type == "rgb":
            fill_rgb = fill.fgColor.rgb
        has_fill = bool(fill and fill.fill_type and fill.fill_type != "none")
        border = cell.border
        has_border = any(
            side is not None and side.style is not None
            for side in [border.left, border.right, border.top, border.bottom]
        )
        return CellStyle(
            bold=bool(cell.font and cell.font.bold),
            horizontal=cell.alignment.horizontal if cell.alignment else None,
            vertical=cell.alignment.vertical if cell.alignment else None,
            fill_rgb=fill_rgb,
            has_fill=has_fill,
            has_border=has_border,
        )

    def _column_index(self, column: str) -> int | None:
        index = 0
        for char in column:
            if not char.isalpha():
                return None
            index = index * 26 + (ord(char.upper()) - ord("A") + 1)
        return index or None


class RegionDetector:
    """Detect contiguous non-empty sheet regions."""

    def detect(self, sheet: SheetModel) -> list[SheetRegion]:
        non_empty_rows = [
            row
            for row in range(1, sheet.max_row + 1)
            if row not in sheet.hidden_rows
            and any(
                (cell := sheet.cell(row, col)) is not None and cell.has_content
                for col in range(1, sheet.max_column + 1)
                if col not in sheet.hidden_columns
            )
        ]
        if not non_empty_rows:
            return []

        row_groups: list[list[int]] = []
        current_group: list[int] = []
        prev: int | None = None
        for row in non_empty_rows:
            if prev is not None and row - prev > 2:
                row_groups.append(current_group)
                current_group = []
            current_group.append(row)
            prev = row
        if current_group:
            row_groups.append(current_group)

        regions: list[SheetRegion] = []
        for idx, rows in enumerate(row_groups, start=1):
            cols = [
                col
                for row in rows
                for col in range(1, sheet.max_column + 1)
                if col not in sheet.hidden_columns
                and (cell := sheet.cell(row, col)) is not None
                and cell.has_content
            ]
            if not cols:
                continue
            regions.append(
                SheetRegion(
                    region_id=f"{sheet.name}:region:{idx}",
                    min_row=min(rows),
                    max_row=max(rows),
                    min_col=min(cols),
                    max_col=max(cols),
                )
            )
        return regions


class RegionClassifier:
    """Classify sheet regions into coarse spreadsheet layouts."""

    def classify(self, sheet: SheetModel, region: SheetRegion) -> None:
        if self._looks_like_matrix(sheet, region):
            region.region_type = "matrix_table"
            region.confidence = 0.76
        elif self._looks_like_relational_table(sheet, region):
            region.region_type = "relational_table"
            region.confidence = 0.8
        elif self._looks_like_sectioned_two_column(sheet, region):
            region.region_type = "sectioned_two_column"
            region.confidence = 0.82
        elif region.width <= 3:
            region.region_type = "key_value_form"
            region.confidence = 0.62
        else:
            region.region_type = "unknown_layout"
            region.confidence = 0.45

    def _looks_like_sectioned_two_column(self, sheet: SheetModel, region: SheetRegion) -> bool:
        if region.width > 4:
            return False
        label_value_rows = 0
        title_rows = 0
        content_rows = 0
        for row in range(region.min_row, region.max_row + 1):
            if not sheet.raw_row_has_content(row, region.min_col, region.max_col):
                continue
            content_rows += 1
            first = sheet.text_at(row, region.min_col)
            rest = [
                sheet.text_at(row, col)
                for col in range(region.min_col + 1, region.max_col + 1)
            ]
            if first and any(rest) and self._looks_like_section_label(first):
                label_value_rows += 1
            elif first and not any(rest):
                cell = sheet.cell(row, region.min_col)
                if cell and (cell.column_span > 1 or cell.style.is_dark_fill or cell.style.bold):
                    title_rows += 1
        if content_rows == 0:
            return False
        return (label_value_rows / content_rows) >= 0.25 or title_rows >= 2

    def _looks_like_section_label(self, value: str) -> bool:
        label = value.strip()
        if label.endswith((":", "：")):
            return True
        has_arabic = any("\u0600" <= char <= "\u06ff" for char in label)
        return has_arabic and not _looks_numeric(label)

    def _looks_like_relational_table(self, sheet: SheetModel, region: SheetRegion) -> bool:
        first_row_cells = [
            sheet.cell(region.min_row, col)
            for col in range(region.min_col, region.max_col + 1)
        ]
        first_non_empty = [c for c in first_row_cells if c and c.has_content]
        if (
            len(first_non_empty) == 1
            and first_non_empty[0].column_span > 1
            and self._looks_like_sectioned_two_column(sheet, region)
        ):
            return False

        header_rows = HeaderGraphBuilder(sheet).header_rows(region)
        if not header_rows or region.height <= len(header_rows):
            return False
        headers = HeaderGraphBuilder(sheet).column_headers(region, header_rows)
        meaningful = [h for h in headers if not h.startswith("Column ")]
        return len(meaningful) >= 2

    def _looks_like_matrix(self, sheet: SheetModel, region: SheetRegion) -> bool:
        if region.width < 3 or region.height < 2:
            return False
        if sheet.text_at(region.min_row, region.min_col):
            return False
        top = [
            sheet.text_at(region.min_row, col, inherit_horizontal=True)
            for col in range(region.min_col + 1, region.max_col + 1)
        ]
        left = [
            sheet.text_at(row, region.min_col, inherit_vertical=True)
            for row in range(region.min_row + 1, region.max_row + 1)
        ]
        return bool(any(top) and any(left))


class HeaderGraphBuilder:
    def __init__(self, sheet: SheetModel) -> None:
        self.sheet = sheet

    def header_rows(self, region: SheetRegion) -> list[int]:
        rows: list[int] = []
        for row in range(region.min_row, min(region.max_row, region.min_row + 2) + 1):
            texts = [
                self.sheet.text_at(row, col, inherit_horizontal=True, inherit_vertical=True)
                for col in range(region.min_col, region.max_col + 1)
            ]
            if not any(texts):
                continue
            has_h_merge = any(
                (cell := self.sheet.cell(row, col)) is not None
                and cell.column_span > 1
                and cell.has_content
                for col in range(region.min_col, region.max_col + 1)
            )
            if row == region.min_row or has_h_merge:
                rows.append(row)
                continue
            prev_had_merge = (
                any(
                    (cell := self.sheet.cell(rows[-1], col)) is not None and cell.column_span > 1
                    for col in range(region.min_col, region.max_col + 1)
                )
                if rows
                else False
            )
            if prev_had_merge:
                rows.append(row)
        return rows[:2] or [region.min_row]

    def column_headers(self, region: SheetRegion, header_rows: list[int]) -> list[str]:
        headers: list[str] = []
        for col in range(region.min_col, region.max_col + 1):
            parts: list[str] = []
            for row in header_rows:
                text = self.sheet.text_at(
                    row, col, inherit_horizontal=True, inherit_vertical=True
                )
                if text and text not in parts:
                    parts.append(_section_label(text))
            headers.append(" > ".join(parts) if parts else f"Column {col - region.min_col + 1}")
        return headers


class LogicalRecordBuilder:
    def __init__(self, sheet: SheetModel) -> None:
        self.sheet = sheet
        self.headers = HeaderGraphBuilder(sheet)

    def build(self, region: SheetRegion) -> list[ParsedBlock]:
        blocks = [self._schema_block(region)]
        if region.region_type == "relational_table":
            blocks.extend(self._relational_blocks(region))
        elif region.region_type == "matrix_table":
            blocks.extend(self._matrix_blocks(region))
        elif region.region_type in {"sectioned_two_column", "key_value_form"}:
            blocks.extend(self._sectioned_blocks(region))
        else:
            blocks.extend(self._fallback_blocks(region))
        return blocks

    def _schema_block(self, region: SheetRegion) -> ParsedBlock:
        return ParsedBlock(
            text=(
                f"Sheet {self.sheet.name}. Region {region.region_id}. "
                f"Type: {region.region_type}. Range: {region.cell_range}."
            ),
            block_type="table_schema",
            heading_path=[self.sheet.name],
            sheet_name=self.sheet.name,
            metadata={
                "type": "tabular_schema",
                "region_id": region.region_id,
                "region_type": region.region_type,
                "cell_range": region.cell_range,
                "confidence": region.confidence,
            },
        )

    def _relational_blocks(self, region: SheetRegion) -> list[ParsedBlock]:
        header_rows = self.headers.header_rows(region)
        columns = self.headers.column_headers(region, header_rows)
        blocks: list[ParsedBlock] = []
        row_pos = 0
        for row in range(max(header_rows) + 1, region.max_row + 1):
            row_items = []
            for offset, col in enumerate(range(region.min_col, region.max_col + 1)):
                val = self.sheet.text_at(row, col)
                if val:
                    row_items.append((col, columns[offset], val))
            if not row_items:
                continue
            full_row = (
                f"Row {row_pos} from sheet {self.sheet.name}\n"
                + " | ".join(f"{name}: {val}" for _, name, val in row_items)
            )
            blocks.append(
                ParsedBlock(
                    text=full_row,
                    block_type="table_row_full",
                    heading_path=[self.sheet.name],
                    sheet_name=self.sheet.name,
                    row_index=row_pos,
                    metadata={
                        **self._region_metadata(region),
                        "type": "tabular",
                        "row_index": row_pos,
                        "source_row_index": row,
                        "full_row_content": full_row,
                    },
                )
            )
            row_pos += 1
        return blocks

    def _matrix_blocks(self, region: SheetRegion) -> list[ParsedBlock]:
        header_rows = self.headers.header_rows(region)
        col_headers = self.headers.column_headers(region, header_rows)
        blocks: list[ParsedBlock] = []
        for row in range(max(header_rows) + 1, region.max_row + 1):
            row_header = self.sheet.text_at(row, region.min_col, inherit_vertical=True)
            if not row_header:
                continue
            items = []
            for offset, col in enumerate(range(region.min_col + 1, region.max_col + 1), start=1):
                val = self.sheet.text_at(row, col)
                if val:
                    items.append(f"{col_headers[offset]}: {val}")
            if not items:
                continue
            blocks.append(
                ParsedBlock(
                    text=(
                        f"Sheet {self.sheet.name} | {_section_label(row_header)}\n"
                        + " | ".join(items)
                    ),
                    block_type="xlsx_logical_record",
                    heading_path=[self.sheet.name, _section_label(row_header)],
                    sheet_name=self.sheet.name,
                    metadata=self._region_metadata(region),
                )
            )
        return blocks

    def _sectioned_blocks(self, region: SheetRegion) -> list[ParsedBlock]:
        blocks: list[ParsedBlock] = []
        active_context: list[str] = []
        for row in range(region.min_row, region.max_row + 1):
            if not self.sheet.raw_row_has_content(row, region.min_col, region.max_col):
                continue
            raw_first = self.sheet.text_at(row, region.min_col)
            inherited_first = self.sheet.text_at(row, region.min_col, inherit_vertical=True)
            label = _section_label(raw_first or inherited_first)
            values = [
                self.sheet.text_at(row, col)
                for col in range(region.min_col + 1, region.max_col + 1)
                if self.sheet.text_at(row, col)
            ]
            if raw_first and not values:
                active_context = [label] if not active_context else [active_context[0], label]
                continue
            if not values:
                continue
            ctx = list(active_context)
            if label and label not in ctx:
                ctx.append(label)
            blocks.append(
                ParsedBlock(
                    text=(
                        f"Sheet: {self.sheet.name}\n"
                        f"Context: {' > '.join(ctx)}\n"
                        f"{label}: {' | '.join(values)}"
                    ),
                    block_type="xlsx_logical_record",
                    heading_path=ctx or [self.sheet.name],
                    sheet_name=self.sheet.name,
                    metadata=self._region_metadata(region),
                )
            )
        return blocks

    def _fallback_blocks(self, region: SheetRegion) -> list[ParsedBlock]:
        blocks: list[ParsedBlock] = []
        for row in range(region.min_row, region.max_row + 1):
            vals = [
                f"{get_column_letter(col)}{row}: {val}"
                for col in range(region.min_col, region.max_col + 1)
                if (val := self.sheet.text_at(row, col))
            ]
            if vals:
                blocks.append(
                    ParsedBlock(
                        text=f"Sheet: {self.sheet.name}\n" + " | ".join(vals),
                        block_type="xlsx_logical_record",
                        heading_path=[self.sheet.name],
                        sheet_name=self.sheet.name,
                        metadata=self._region_metadata(region),
                    )
                )
        return blocks

    def _region_metadata(self, region: SheetRegion) -> dict[str, Any]:
        return {
            "sheet_name": self.sheet.name,
            "region_id": region.region_id,
            "region_type": region.region_type,
            "region_cell_range": region.cell_range,
            "confidence": region.confidence,
        }


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).replace("\xa0", " ").strip()
    return text or None


def _section_label(value: str | None) -> str:
    if not value:
        return ""
    return value.replace("\xa0", " ").strip().rstrip("：:").strip()


def _looks_numeric(value: str) -> bool:
    try:
        float(value.replace(",", ""))
        return True
    except ValueError:
        return False
