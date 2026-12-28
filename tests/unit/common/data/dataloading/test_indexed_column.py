import pyarrow as pa
from datasets import Dataset

from larry.common.data.dataloading.indexed_dataset import indexed_column, large_offset_type


def test_source_columns_are_taken_by_row_with_64_bit_offsets() -> None:
    source = Dataset.from_dict({
        "id": ["a", "b", "c"],
        "text": ["zero", "one", "two"],
        "units": [[1], [2, 3], [4, 5, 6]],
    })
    index = Dataset.from_dict({"row": [2, 0], "id": ["c", "a"]})

    text = indexed_column(index, source, "text")
    units = indexed_column(index, source, "units")

    assert text.to_pylist() == ["two", "zero"] and text.type == pa.large_string()
    assert units.to_pylist() == [[4, 5, 6], [1]] and units.type == pa.large_list(pa.int64())


def test_only_offset_carrying_types_are_widened() -> None:
    assert large_offset_type(pa.list_(pa.list_(pa.binary()))) == pa.large_list(pa.large_list(pa.large_binary()))
    assert large_offset_type(pa.float32()) == pa.float32()
    assert large_offset_type(pa.large_string()) == pa.large_string()
