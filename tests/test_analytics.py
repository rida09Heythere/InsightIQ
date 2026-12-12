import io

import pandas as pd
import pytest

import analytics as an


@pytest.fixture
def sales_df():
    return pd.DataFrame({
        "Date": ["2026-01-05", "2026-01-20", "2026-02-10", "2026-03-01"],
        "Sales": [100, 200, 300, 400],
        "Profit": [10, 40, 60, 90],
        "Quantity": [1, 2, 3, 4],
    })


class FakeUpload(io.BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name


def test_kpis(sales_df):
    k = an.calculate_kpis(sales_df)
    assert k["Total Revenue"] == 1000
    assert k["Total Profit"] == 200
    assert k["Total Quantity"] == 10
    assert k["Profit Margin (%)"] == pytest.approx(20.0)


def test_profile_counts():
    df = pd.DataFrame({"A": [1, 1, None], "B": ["x", "x", "y"]})
    p = an.profile_dataset(df)
    assert p["rows"] == 3 and p["columns"] == 2
    assert p["missing_values"] == 1
    assert p["duplicate_rows"] == 1


def test_clean_removes_duplicates():
    assert len(an.clean_dataset(pd.DataFrame({"A": [1, 1, 2]}))) == 2


def test_monthly_trends(sales_df):
    monthly, error = an.calculate_monthly_trends(sales_df, date_column="Date", metric_column="Sales")
    assert not error
    assert [str(m) for m in monthly["Month"]] == ["2026-01", "2026-02", "2026-03"]
    assert monthly["Sales"].tolist() == [300, 300, 400]


def test_anomaly_detected():
    df = pd.DataFrame({"Sales": list(range(100, 130)) + [10000]})
    anomalies, error = an.detect_anomalies(df, "Sales")
    assert not error
    assert len(anomalies) == 1


def test_loader_reads_csv():
    assert an.load_dataset(FakeUpload("a.csv", b"A,B\n1,2\n3,4\n")).shape == (2, 2)


def test_loader_rejects_wrong_extension():
    with pytest.raises(ValueError):
        an.load_dataset(FakeUpload("a.txt", b"hello"))


def test_loader_rejects_empty_file():
    with pytest.raises(Exception):
        an.load_dataset(FakeUpload("a.csv", b""))
