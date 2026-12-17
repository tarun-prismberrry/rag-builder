"""Tabular data processor for CSV and Excel files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

from rag_builder.config import Config
from rag_builder.models import ParsedBlock, ParsedDocument
from rag_builder.processors.xlsx_structure import ExcelStructureExtractor


class TabularProcessor:
    """Process CSV and Excel files into schema and row blocks."""

    extensions = {".csv", ".xlsx", ".xls"}

    def process(self, file_path: Path, config: Config) -> ParsedDocument:
        ext = file_path.suffix.lower()
        blocks: list[ParsedBlock] = []

        if ext == ".csv":
            df = self._read_csv(file_path)
            blocks.extend(self._df_to_blocks(df, sheet_name=file_path.stem))
        elif ext == ".xlsx":
            workbook = load_workbook(file_path, read_only=False, data_only=True)
            try:
                blocks.extend(ExcelStructureExtractor().extract(workbook))
            finally:
                workbook.close()
        else:
            xlsx = pd.ExcelFile(file_path)
            for sheet_name in xlsx.sheet_names:
                df = self._drop_empty_rows(pd.read_excel(xlsx, sheet_name=sheet_name))
                blocks.extend(self._df_to_blocks(df, sheet_name=sheet_name))

        return ParsedDocument(
            title=file_path.stem,
            source_type="tabular",
            blocks=blocks,
        )

    def _read_csv(self, file_path: Path) -> pd.DataFrame:
        rows = self._read_csv_rows(file_path)
        if self._looks_like_ragged_export(rows):
            max_columns = max((len(row) for row in rows), default=0)
            columns = [f"Column {index}" for index in range(1, max_columns + 1)]
            padded_rows = [row + [""] * (max_columns - len(row)) for row in rows]
            return self._drop_empty_rows(pd.DataFrame(padded_rows, columns=columns))
        return self._drop_empty_rows(pd.read_csv(file_path))

    def _read_csv_rows(self, file_path: Path) -> list[list[str]]:
        with file_path.open(newline="", encoding="utf-8-sig", errors="replace") as file:
            return list(csv.reader(file))

    def _looks_like_ragged_export(self, rows: list[list[str]]) -> bool:
        non_empty_rows = [
            row for row in rows if any(self._cell_has_content(value) for value in row)
        ]
        if not non_empty_rows:
            return False
        return len(non_empty_rows[0]) < max(len(row) for row in non_empty_rows)

    def _drop_empty_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        mask = df.apply(
            lambda row: any(self._cell_has_content(value) for value in row),
            axis=1,
        )
        return df.loc[mask]

    def _cell_has_content(self, value: Any) -> bool:
        return self._json_safe_value(value) not in (None, "")

    def _df_to_blocks(
        self,
        df: pd.DataFrame,
        sheet_name: str | None = None,
    ) -> list[ParsedBlock]:
        columns = [str(c) for c in df.columns]
        blocks: list[ParsedBlock] = []

        summary_prefix = f"Sheet {sheet_name}. " if sheet_name else ""
        blocks.append(
            ParsedBlock(
                text=(
                    f"{summary_prefix}Table schema. Columns: {', '.join(columns)}. "
                    f"Total rows: {len(df)}"
                ),
                block_type="table_schema",
                heading_path=[sheet_name] if sheet_name else [],
                sheet_name=sheet_name,
                metadata={
                    "type": "tabular_schema",
                    "columns": columns,
                    "row_count": int(len(df)),
                },
            )
        )

        for row_position, (idx, row) in enumerate(df.iterrows()):
            row_data = {str(k): self._json_safe_value(v) for k, v in row.to_dict().items()}
            row_label = f"Row {row_position}" + (f" from sheet {sheet_name}" if sheet_name else "")
            row_items = [
                (col, row_data[col])
                for col in columns
                if row_data.get(col) not in (None, "")
            ]
            full_row_content = (
                row_label
                + "\n"
                + " | ".join(f"{name}: {value}" for name, value in row_items)
                if row_items
                else row_label
            )
            blocks.append(
                ParsedBlock(
                    text=full_row_content,
                    block_type="table_row_full",
                    heading_path=[sheet_name] if sheet_name else [],
                    sheet_name=sheet_name,
                    row_index=row_position,
                    metadata={
                        "type": "tabular",
                        "row_index": row_position,
                        "source_row_index": self._json_safe_value(idx),
                        "columns": columns,
                        "row_data": row_data,
                        "full_row_content": full_row_content,
                        **({"sheet_name": sheet_name} if sheet_name else {}),
                    },
                )
            )
        return blocks

    def _json_safe_value(self, value: Any) -> Any:
        if isinstance(value, (tuple, list)):
            return [self._json_safe_value(item) for item in value]
        if isinstance(value, dict):
            return {str(key): self._json_safe_value(item) for key, item in value.items()}
        if isinstance(value, str):
            normalized = value.replace("\xa0", " ").strip()
            return normalized or None
        try:
            if pd.isna(value):
                return None
        except TypeError:
            pass
        if hasattr(value, "item"):
            try:
                return value.item()
            except (TypeError, ValueError):
                pass
        return value
