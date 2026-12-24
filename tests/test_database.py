from pathlib import Path

from app.database import delete_report, get_report, list_reports, save_report


def test_research_report_persists_reads_and_deletes(tmp_path: Path):
    db_path = tmp_path / "research.db"
    report_id = save_report(
        title="RELIANCE · Stock report",
        report_type="stock",
        tickers=["RELIANCE.NS"],
        content="# Report\nVerified data",
        data_timestamp="2024-12-31",
        sources=["Test provider"],
        path=db_path,
    )

    saved = get_report(report_id, path=db_path)
    reports = list_reports(path=db_path)
    assert saved is not None
    assert saved["tickers"] == ["RELIANCE.NS"]
    assert saved["sources"] == ["Test provider"]
    assert len(reports) == 1
    assert delete_report(report_id, path=db_path) is True
    assert get_report(report_id, path=db_path) is None
    assert delete_report(report_id, path=db_path) is False
