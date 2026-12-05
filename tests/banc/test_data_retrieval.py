from polars import DataFrame
from fruit_fly_brain.data.banc import get_meta_data, get_brain_edgelist


def test_brain_meta_data():
    meta_data: DataFrame = get_meta_data()
    assert set(["super_class", "cell_class", "cell_sub_class", "cell_type"]).issubset(meta_data.columns)
    print(meta_data.columns)

def test_brain_edgelist():
    res: DataFrame = get_brain_edgelist()
    print(res.columns)
