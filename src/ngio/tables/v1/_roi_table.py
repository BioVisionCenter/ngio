"""Implementation of the ROI Table class.

This class follows the roi_table specification at:
https://fractal-analytics-platform.github.io/fractal-tasks-core/tables/
"""

import logging
from collections.abc import Iterable, Mapping
from typing import Any, Literal, Self
from uuid import uuid4

import pandas as pd
from anndata import AnnData
from pydantic import BaseModel

from ngio.common import Roi
from ngio.tables._abstract_table import (
    AbstractBaseTable,
    TabularData,
)
from ngio.tables.backends import (
    BackendMeta,
    TableBackend,
    convert_to_pandas,
    normalize_pandas_df,
)
from ngio.utils import (
    NgioTableValidationError,
    NgioValueError,
    ZarrGroupHandler,
)

logger = logging.getLogger(f"ngio:{__name__}")

REQUIRED_COLUMNS = [
    "x_micrometer",
    "y_micrometer",
    "z_micrometer",
    "len_x_micrometer",
    "len_y_micrometer",
    "len_z_micrometer",
]

#####################
# Optional columns are not validated at the moment
# only a warning is raised if non optional columns are present
#####################

TIME_COLUMNS = [
    "t_second",
    "len_t_second",
]

ORIGIN_COLUMNS = [
    "x_micrometer_original",
    "y_micrometer_original",
    "z_micrometer_original",
]

TRANSLATION_COLUMNS = ["translation_x", "translation_y", "translation_z"]

PLATE_COLUMNS = [
    "plate_name",
    "row",
    "column",
    "path_in_well",
    "path_in_plate",
    "acquisition_id",
    "acquisition_name",
]

INDEX_COLUMNS = [
    "FieldIndex",
    "label",
]

# Written by `ObjectDetectionIterator.detect`: the default NMS score column.
DETECTION_COLUMNS = [
    "confidence",
]

OPTIONAL_COLUMNS = (
    ORIGIN_COLUMNS
    + TRANSLATION_COLUMNS
    + PLATE_COLUMNS
    + INDEX_COLUMNS
    + DETECTION_COLUMNS
)


def _check_optional_columns(col_name: str) -> None:
    """Warn, once per call, about a column outside the ROI table specification."""
    if col_name not in OPTIONAL_COLUMNS + TIME_COLUMNS:
        logger.warning(
            f"Column '{col_name}' is not part of the ROI table specification. "
            "ngio round-trips it as a Roi extra field, but other readers may "
            "ignore it."
        )


def _dataframe_to_rois(
    dataframe: pd.DataFrame,
    required_columns: list[str] = REQUIRED_COLUMNS,
) -> dict[str, Roi]:
    """Convert a DataFrame to a WorldCooROI object."""
    # Validate the columns of the DataFrame
    _missing_columns = set(required_columns).difference(set(dataframe.columns))
    if len(_missing_columns) != 0:
        raise NgioTableValidationError(
            f"Could not find required columns: {_missing_columns} in the table."
        )

    extra_columns = set(dataframe.columns).difference(
        set(required_columns + TIME_COLUMNS)
    )
    # `label` is consumed explicitly below (it is a Roi field, not an extra);
    # leaving it here would pass it to `Roi.from_values` twice.
    extra_columns.discard("label")

    for col in extra_columns:
        _check_optional_columns(col)

    # Extras are read by position: `itertuples` renames columns that are not valid
    # attribute names (`class`, `mean intensity`). Position 0 is the index.
    extra_positions = {
        col: idx
        for idx, col in enumerate(dataframe.columns, start=1)
        if col in extra_columns
    }

    label_is_index = True if dataframe.index.name == "label" else False

    extras = {}

    rois = {}
    # `itertuples` yields namedtuples, but pandas stubs it as `tuple[Any, ...]`,
    # so attribute access on the rows is invisible to the type checker.
    rows: Iterable[Any] = dataframe.itertuples(index=True)
    for row in rows:
        # check if optional columns are present
        if len(extra_columns) > 0:
            extras = {col: row[idx] for col, idx in extra_positions.items()}

        z_micrometer = getattr(row, "z_micrometer", None)
        z_length_micrometer = getattr(row, "len_z_micrometer", None)

        t_second = getattr(row, "t_second", None)
        t_length_second = getattr(row, "len_t_second", None)

        if label_is_index:
            label = int(row.Index)
        else:
            label = getattr(row, "label", None)

        slices = {
            "x": (row.x_micrometer, row.len_x_micrometer),
            "y": (row.y_micrometer, row.len_y_micrometer),
            "z": (z_micrometer, z_length_micrometer),
        }
        if t_second is not None or t_length_second is not None:
            slices["t"] = (t_second, t_length_second)
        name = str(row.Index)
        rois[name] = Roi.from_values(
            name=name,
            slices=slices,
            space="world",
            label=label,
            **extras,
        )
    return rois


def _rois_to_dataframe(
    rois: Mapping[str | None, Roi], index_key: str | None
) -> pd.DataFrame:
    """Convert a list of WorldCooROI objects to a DataFrame.

    Only the values are read; `Roi.name` is optional, so the keys may be `None`.
    """
    if index_key is None:
        # A `None` index_key would become a literal `None`-named column, which
        # anndata's writer rejects *after* truncating the target group.
        index_key = "FieldIndex"
    data = []
    # Checked once per distinct column after the loop, not once per ROI — a
    # detection table's `class_id` should warn once, not once per object.
    extra_columns: set[str] = set()
    for roi in rois.values():
        # This normalization is necessary for backward compatibility
        if roi.space != "world":
            raise NotImplementedError(
                "Only ROIs in world coordinates can be serialised."
            )

        z_slice = roi.get("z")
        if z_slice is None:
            z_micrometer = 0.0
            len_z_micrometer = 1.0
        else:
            z_micrometer = z_slice.start if z_slice.start is not None else 0.0
            len_z_micrometer = z_slice.length if z_slice.length is not None else 1.0

        x_slice = roi.get("x")
        if x_slice is None:
            raise NgioValueError("ROI is missing 'x' slice.")
        y_slice = roi.get("y")
        if y_slice is None:
            raise NgioValueError("ROI is missing 'y' slice.")
        row = {
            index_key: roi.get_name(),
            "x_micrometer": x_slice.start if x_slice.start is not None else 0.0,
            "y_micrometer": y_slice.start if y_slice.start is not None else 0.0,
            "z_micrometer": z_micrometer,
            "len_x_micrometer": x_slice.length if x_slice.length is not None else 1.0,
            "len_y_micrometer": y_slice.length if y_slice.length is not None else 1.0,
            "len_z_micrometer": len_z_micrometer,
        }

        t_slice = roi.get("t")
        if t_slice is not None:
            row["t_second"] = t_slice.start if t_slice.start is not None else 0.0
            row["len_t_second"] = t_slice.length if t_slice.length is not None else 1.0

        if roi.label is not None and index_key != "label":
            row["label"] = roi.label

        extra = roi.model_extra or {}
        for col in extra:
            extra_columns.add(col)
            row[col] = extra[col]
        data.append(row)

    for col in sorted(extra_columns):
        _check_optional_columns(col)

    dataframe = pd.DataFrame(data)
    if dataframe.empty:
        # No ROIs: build an empty frame that still carries the ROI schema so an
        # empty ROI table round-trips instead of losing its columns.
        dataframe = pd.DataFrame(
            {col: pd.Series(dtype="float64") for col in REQUIRED_COLUMNS}
        )
        dataframe.index.name = index_key
    dataframe = normalize_pandas_df(dataframe, index_key=index_key)
    return dataframe


class RoiDictWrapper:
    """A wrapper for a dictionary of ROIs to provide a consistent interface."""

    def __init__(self, rois: Iterable[Roi]) -> None:
        self._rois_by_name = {}
        self._rois_by_label = {}
        for roi in rois:
            name = roi.name
            if name in self._rois_by_name:
                name = f"{name}_{uuid4().hex[:8]}"
                if roi.name is not None:
                    # keep the roi's own name in sync so the rename
                    # survives serialisation
                    roi = roi.model_copy(update={"name": name})
            self._rois_by_name[name] = roi
            if roi.label is not None:
                self._rois_by_label[roi.label] = roi

    def get_by_name(self, name: str, default: Roi | None = None) -> Roi | None:
        """Get an ROI by its name."""
        return self._rois_by_name.get(name, default)

    def get_by_label(self, label: int, default: Roi | None = None) -> Roi | None:
        """Get an ROI by its label."""
        return self._rois_by_label.get(label, default)

    def _add_roi(self, roi: Roi, overwrite: bool = False) -> None:
        """Add an ROI to the wrapper."""
        if roi.name in self._rois_by_name and not overwrite:
            raise NgioValueError(f"ROI with name {roi.name} already exists.")

        self._rois_by_name[roi.name] = roi
        if roi.label is not None:
            self._rois_by_label[roi.label] = roi

    def add_rois(self, rois: Roi | Iterable[Roi], overwrite: bool = False) -> None:
        """Add ROIs to the wrapper."""
        if isinstance(rois, Roi):
            rois = [rois]

        for roi in rois:
            self._add_roi(roi, overwrite=overwrite)

    def to_list(self) -> list[Roi]:
        """Return the list of ROIs."""
        return list(self._rois_by_name.values())

    def to_dataframe(self, index_key: str | None = None) -> pd.DataFrame:
        """Convert the ROIs to a DataFrame."""
        return _rois_to_dataframe(self._rois_by_name, index_key=index_key)

    @classmethod
    def from_dataframe(
        cls, dataframe: pd.DataFrame, required_columns: list[str] = REQUIRED_COLUMNS
    ) -> "RoiDictWrapper":
        """Create a RoiDictWrapper from a DataFrame."""
        rois = _dataframe_to_rois(dataframe, required_columns=required_columns)
        return cls(rois.values())


def _table_to_rois(
    table: TabularData,
    index_key: str | None = None,
    index_type: Literal["int", "str"] | None = None,
    required_columns: list[str] = REQUIRED_COLUMNS,
) -> tuple[pd.DataFrame, RoiDictWrapper]:
    """Convert a table to a dictionary of ROIs.

    Args:
        table: The table to convert.
        index_key: The column name to use as the index of the DataFrame.
        index_type: The type of the index column in the DataFrame.
        required_columns: The required columns in the DataFrame.

    Returns:
        A tuple containing the DataFrame and a RoiDictWrapper with the ROIs.
    """
    dataframe = convert_to_pandas(
        table,
        index_key=index_key,
        index_type=index_type,
    )
    roi_dict_wrapper = RoiDictWrapper.from_dataframe(
        dataframe, required_columns=required_columns
    )
    return dataframe, roi_dict_wrapper


class GenericRoiTableV1Meta(BackendMeta):
    """Metadata for the generic ROI table.

    A lax reader on purpose (like `ConditionTableMeta`, unlike the `Literal`
    siblings): `type` is loose so `open_table_as(store, GenericRoiTable)` keeps
    working on any on-disk ROI-typed table (re-serializing preserves the
    original type), and the index fields default to `None` so a foreign table
    without `index_key` attrs opens with its stored index. Fresh construction
    fills the `FieldIndex`/`str` defaults in `GenericRoiTableV1.__init__`.
    """

    table_version: str | None = "1"
    type: str | None = "generic_roi_table"
    index_key: str | None = None
    index_type: Literal["str", "int"] | None = None


class GenericRoiTableV1(AbstractBaseTable):
    def __init__(
        self,
        *,
        rois: Iterable[Roi] | None = None,
        meta: BackendMeta | None = None,
        required_columns: list[str] = REQUIRED_COLUMNS,
    ) -> None:
        if meta is None:
            # Same index defaults as `RoiTableV1`: the ROIs are keyed by name,
            # and serializing them needs a string index column to round-trip.
            meta = GenericRoiTableV1Meta(index_key="FieldIndex", index_type="str")
        table = None

        self._rois: RoiDictWrapper | None = None
        # True whenever `_rois` has changed since `_table_data` was last built
        # from it; see `table_data`.
        self._rois_dirty = False
        if rois is not None:
            self._rois = RoiDictWrapper(rois)
            table = self._rois.to_dataframe(index_key=meta.index_key)

        self._required_columns = required_columns
        super().__init__(table_data=table, meta=meta)

    def __repr__(self) -> str:
        """Return a string representation of the table."""
        rois = self.rois()
        prop = f"num_rois={len(rois)}"
        class_name = self.__class__.__name__
        return f"{class_name}({prop})"

    @staticmethod
    def table_type() -> str:
        """Return the type of the table."""
        return "generic_roi_table"

    @staticmethod
    def version() -> Literal["1"]:
        """Return the version of the fractal table."""
        return "1"

    @property
    def table_data(self) -> TabularData:
        """Return the table.

        Rebuilt from the ROIs only when `add()` has changed them since the
        last build: the rebuild iterates every ROI into a fresh DataFrame,
        too costly to run per access.
        """
        if self._rois is None:
            return super().table_data

        if self._rois_dirty:
            self._table_data = self._rois.to_dataframe(
                index_key=self._serialization_index_key()
            )
            self._rois_dirty = False
        return super().table_data

    def _serialization_index_key(self) -> str:
        """The index name used when rebuilding the frame from the ROIs.

        A foreign table opened with `index_key=None` keeps its own stored
        index name; only a table with neither falls back to the constructor
        default.
        """
        if self.index_key is not None:
            return self.index_key
        # `_table_data` may hold the backend's raw load (an AnnData) or the
        # converted DataFrame; the stored index name lives in different spots.
        table_data = self._table_data
        if isinstance(table_data, pd.DataFrame):
            index_name = table_data.index.name
        elif isinstance(table_data, AnnData):
            index_name = table_data.obs.index.name
        else:
            index_name = None
        return str(index_name) if index_name else "FieldIndex"

    def set_table_data(
        self, table_data: TabularData | None = None, refresh: bool = False
    ) -> None:
        if table_data is not None:
            if not isinstance(table_data, TabularData):
                raise NgioValueError(
                    "The table must be a pandas DataFrame, polars LazyFrame, "
                    " or AnnData object."
                )

            table_data, rois = _table_to_rois(
                table_data,
                index_key=self.index_key,
                index_type=self.index_type,
                required_columns=REQUIRED_COLUMNS,
            )
            self._table_data = table_data
            self._rois = rois
            self._rois_dirty = False
            return None

        if self._table_data is not None and not refresh:
            return None

        if self._table_backend is None:
            if self._rois is None:
                # No backend and no in-memory data: this is an empty ROI table.
                self._rois = RoiDictWrapper([])
            # ROIs added to a lazily-unbuilt table (`RoiTable()` then `add()`)
            # land here with `_table_data` still `None`; serialize them rather
            # than resetting to empty.
            self._table_data = self._rois.to_dataframe(
                index_key=self._serialization_index_key()
            )
            self._rois_dirty = False
            return None

        table_data, rois = _table_to_rois(
            self._table_backend.load(),
            index_key=self.index_key,
            index_type=self.index_type,
            required_columns=REQUIRED_COLUMNS,
        )
        self._table_data = table_data
        self._rois = rois
        self._rois_dirty = False

    def _check_rois(self) -> None:
        """Load the ROIs from the table.

        If the ROIs are already loaded, do nothing.
        If the ROIs are not loaded, load them from the table.
        """
        if self._rois is None:
            if self._table_data is None and self._table_backend is None:
                # No backend and no in-memory data: this is an empty ROI table.
                self._rois = RoiDictWrapper([])
                return
            self._rois = RoiDictWrapper.from_dataframe(
                self.dataframe, required_columns=self._required_columns
            )

    def rois(self) -> list[Roi]:
        """List all ROIs in the table."""
        self._check_rois()
        if self._rois is None:
            return []
        return self._rois.to_list()

    def add(self, roi: Roi | Iterable[Roi], overwrite: bool = False) -> None:
        """Append ROIs to the current table.

        Args:
            roi: A single ROI or a list of ROIs to add to the table.
            overwrite: If True, overwrite existing ROIs with the same name.
        """
        if isinstance(roi, Roi):
            roi = [roi]

        self._check_rois()
        if self._rois is None:
            self._rois = RoiDictWrapper([])

        self._rois.add_rois(roi, overwrite=overwrite)
        self._rois_dirty = True

    def get(self, roi_name: str) -> Roi:
        """Get an ROI from the table."""
        self._check_rois()
        if self._rois is None:
            self._rois = RoiDictWrapper([])

        roi = self._rois.get_by_name(roi_name)
        if roi is None:
            raise NgioValueError(f"ROI with name {roi_name} not found in the table.")
        return roi

    @classmethod
    def from_handler(
        cls,
        handler: ZarrGroupHandler,
        backend: TableBackend | None = None,
        attrs: dict | None = None,
    ) -> Self:
        """Create a new ROI table from a Zarr group handler."""
        return cls._from_handler(
            handler=handler,
            backend=backend,
            meta_model=GenericRoiTableV1Meta,
            attrs=attrs,
        )

    @classmethod
    def from_table_data(cls, table_data: TabularData, meta: BackendMeta) -> Self:
        """Create a new ROI table from a table data."""
        _, rois = _table_to_rois(
            table=table_data,
            index_key=meta.index_key,
            index_type=meta.index_type,
            required_columns=REQUIRED_COLUMNS,
        )
        return cls(rois=rois.to_list(), meta=meta)


class RoiTableV1Meta(BackendMeta):
    """Metadata for the ROI table."""

    table_version: Literal["1"] = "1"
    type: Literal["roi_table"] = "roi_table"
    index_key: str | None = "FieldIndex"
    index_type: Literal["str", "int"] | None = "str"


class RoiTableV1(GenericRoiTableV1):
    """Class to handle fractal ROI tables.

    To know more about the ROI table format, please refer to the
    specification at:
    https://fractal-analytics-platform.github.io/fractal-tasks-core/tables/
    """

    def __init__(
        self, rois: Iterable[Roi] | None = None, *, meta: RoiTableV1Meta | None = None
    ) -> None:
        """Create a new ROI table."""
        if meta is None:
            meta = RoiTableV1Meta()

        if meta.index_key is None:
            meta.index_key = "FieldIndex"

        if meta.index_type is None:
            meta.index_type = "str"
        super().__init__(meta=meta, rois=rois)

    @classmethod
    def from_handler(
        cls,
        handler: ZarrGroupHandler,
        backend: TableBackend | None = None,
        attrs: dict | None = None,
    ) -> "RoiTableV1":
        table = cls._from_handler(
            handler=handler,
            backend=backend,
            meta_model=RoiTableV1Meta,
            attrs=attrs,
        )
        return table

    @staticmethod
    def table_type() -> Literal["roi_table"]:
        """Return the type of the table."""
        return "roi_table"


class RegionMeta(BaseModel):
    """Metadata for the region."""

    path: str


class MaskingRoiTableV1Meta(BackendMeta):
    """Metadata for the ROI table."""

    table_version: Literal["1"] = "1"
    type: Literal["masking_roi_table"] = "masking_roi_table"
    region: RegionMeta | None = None
    instance_key: str = "label"
    index_key: str | None = "label"
    index_type: Literal["int", "str"] | None = "int"


class MaskingRoiTableV1(GenericRoiTableV1):
    """Class to handle fractal ROI tables.

    To know more about the ROI table format, please refer to the
    specification at:
    https://fractal-analytics-platform.github.io/fractal-tasks-core/tables/
    """

    def __init__(
        self,
        rois: Iterable[Roi] | None = None,
        *,
        reference_label: str | None = None,
        meta: MaskingRoiTableV1Meta | None = None,
    ) -> None:
        """Create a new ROI table."""
        if meta is None:
            meta = MaskingRoiTableV1Meta()

        if reference_label is not None:
            path = f"../labels/{reference_label}"
            meta.region = RegionMeta(path=path)

        if meta.index_key is None:
            meta.index_key = "label"

        if meta.index_type is None:
            meta.index_type = "int"
        meta.instance_key = meta.index_key
        super().__init__(meta=meta, rois=rois)

    def __repr__(self) -> str:
        """Return a string representation of the table."""
        rois = self.rois()
        if self.reference_label is not None:
            prop = f"num_rois={len(rois)}, reference_label={self.reference_label}"
        else:
            prop = f"num_rois={len(rois)}"
        return f"MaskingRoiTableV1({prop})"

    @classmethod
    def from_handler(
        cls,
        handler: ZarrGroupHandler,
        backend: TableBackend | None = None,
        attrs: dict | None = None,
    ) -> "MaskingRoiTableV1":
        table = cls._from_handler(
            handler=handler,
            backend=backend,
            meta_model=MaskingRoiTableV1Meta,
            attrs=attrs,
        )
        return table

    @staticmethod
    def table_type() -> Literal["masking_roi_table"]:
        """Return the type of the table."""
        return "masking_roi_table"

    @property
    def meta(self) -> MaskingRoiTableV1Meta:
        """Return the metadata of the table."""
        if not isinstance(self._meta, MaskingRoiTableV1Meta):
            raise NgioValueError(
                "The metadata of the table is not of type MaskingRoiTableV1Meta."
            )
        return self._meta

    @property
    def reference_label(self) -> str | None:
        """Return the reference label."""
        path = self.meta.region
        if path is None:
            return None

        path = path.path
        path = path.split("/")[-1]
        return path

    def get_label(self, label: int) -> Roi:
        """Get an ROI by label."""
        self._check_rois()
        if self._rois is None:
            self._rois = RoiDictWrapper([])
        roi = self._rois.get_by_label(label)

        if roi is None:
            raise NgioValueError(f"ROI with label {label} not found.")
        return roi
