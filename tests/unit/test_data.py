import pandas as pd
import pytest

from risk_assessment.data.ingestion import commit_manifest, ingest
from risk_assessment.data.synthetic import generate
from risk_assessment.data.validation import validate_frame


def good() -> pd.DataFrame:
    return generate(20, 1, batch="t")


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda f: f.drop(columns="lastyear_activity"), "missing required columns"),
        (lambda f: f.iloc[:0], "no rows"),
        (lambda f: f.assign(lastmonth_activity=-1), "negative"),
        (lambda f: f.assign(number_of_employees="many"), "non-numeric"),
        (lambda f: f.assign(exited=2), "only 0 or 1"),
        (lambda f: f.assign(corporation=None), "missing values"),
        (lambda f: f.assign(lastmonth_activity=None), "missing"),
    ],
)
def test_invalid_batches_are_rejected(mutate, message):
    _, report = validate_frame(mutate(good()), "x.csv")
    assert not report.valid
    assert message in " ".join(report.errors)


def test_unlabeled_batch_is_valid_and_flagged():
    _, report = validate_frame(good().drop(columns="exited"), "x.csv")
    assert report.valid and not report.labeled


def test_ingestion_is_idempotent_and_detects_modified_files(settings, add_batch):
    path = add_batch("batch-001", rows=100)
    first = ingest(settings)
    commit_manifest(settings, first)
    second = ingest(settings)
    assert first.new and not second.changed
    assert second.dataset_version == first.dataset_version

    frame = pd.read_csv(path)
    frame.loc[0, "lastmonth_activity"] += 1
    frame.to_csv(path, index=False)
    third = ingest(settings)
    assert third.modified == ["incoming/batch-001.csv"] and not third.new
    assert third.dataset_version != first.dataset_version


def test_duplicates_removed_and_removed_files_noticed(settings, add_batch):
    path = add_batch("batch-001", rows=50)
    copy = path.with_name("batch-002.csv")
    copy.write_bytes(path.read_bytes())
    result = ingest(settings)
    assert len(result.labeled) == 50 and result.duplicates_removed == 50
    commit_manifest(settings, result)
    copy.unlink()
    assert ingest(settings).removed == ["incoming/batch-002.csv"]


def test_conflicting_labels_keep_latest_file(settings, add_batch):
    path = add_batch("batch-001", rows=10)
    frame = pd.read_csv(path)
    frame["exited"] = 1 - frame["exited"]
    frame.to_csv(path.with_name("batch-002.csv"), index=False)
    result = ingest(settings)
    assert result.conflicting_labels == 10
    assert result.labeled["exited"].tolist() == frame["exited"].tolist()


def test_unreadable_file_is_quarantined(settings, add_batch):
    add_batch("batch-001", rows=10)
    (settings.input_dirs[0] / "empty.csv").write_text("")
    assert ingest(settings).rejected == ["incoming/empty.csv"]


def test_no_input_files_raises(settings):
    with pytest.raises(FileNotFoundError):
        ingest(settings)
