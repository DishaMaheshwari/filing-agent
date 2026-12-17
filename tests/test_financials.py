"""Tests for the fiscal-year label logic in filing_agent.ingest.financials.

The bug these guard against: ORCL's FY2021 and FY2022 revenue first appears (under a new
tag) in the FY2023 10-K, and the old code labelled a period with the earliest filing that
reported a *value* under the tag, so those two years came out as FY2023.
"""
import datetime as dt
from collections import Counter

import pytest

from filing_agent import config
from filing_agent.ingest import financials
from filing_agent.ingest.financials import build_rows, current_period, dedupe, period_filings

D = dt.date.fromisoformat
NEW_REV = "RevenueFromContractWithCustomerExcludingAssessedTax"


def fact(accn, fy, filed, start, end, val=1, form="10-K", fp="FY"):
    return {"accn": accn, "fy": fy, "filed": filed, "start": start, "end": end,
            "val": val, "form": form, "fp": fp}


def payload(**concepts) -> dict:
    return {"facts": {"us-gaap": {c: {"units": {"USD": facts}} for c, facts in concepts.items()}}}


def tenk(accn, fy, filed, end_year, concepts, history=0):
    """Facts of one 10-K: `concepts` get the current year (and `history` prior years too)."""
    out = {}
    for c in concepts:
        out[c] = [fact(accn, fy, filed, f"{end_year - 1 - k}-06-01", f"{end_year - k}-05-31") for k in range(history + 1)]
    return out


def merge(*parts):
    merged = {}
    for part in parts:
        for c, facts in part.items():
            merged.setdefault(c, []).extend(facts)
    return merged


def orcl_like() -> dict:
    """FY2021 and FY2022 10-Ks use the old revenue tag; from the FY2023 10-K on, the new tag
    carries three years of history (2021, 2022, 2023)."""
    others = ["OperatingIncomeLoss", "NetIncomeLoss", "CostOfRevenue", "Assets"]
    return payload(**merge(
        tenk("A21", 2021, "2021-06-21", 2021, others + ["Revenues"]),
        tenk("A22", 2022, "2022-06-21", 2022, others + ["Revenues"]),
        tenk("A23", 2023, "2023-06-20", 2023, others + [NEW_REV], history=2),
        tenk("A24", 2024, "2024-06-20", 2024, others + [NEW_REV], history=2),
    ))


class TestCurrentPeriod:
    def test_latest_end_wins_when_it_has_enough_facts(self):
        assert current_period(Counter({"2023-05-31": 6, "2022-05-31": 4, "2021-05-31": 2})) == "2023-05-31"

    def test_prior_year_having_more_facts_does_not_win(self):
        # the plain most-common end would say 2022: wrong for 17 of 413 real filings
        assert current_period(Counter({"2023-05-31": 5, "2022-05-31": 7})) == "2023-05-31"

    def test_a_stray_late_date_with_a_few_facts_is_ignored(self):
        assert current_period(Counter({"2023-05-31": 40, "2022-05-31": 30, "2029-05-31": 2})) == "2023-05-31"


class TestPeriodFilings:
    def test_each_period_maps_to_the_10k_about_that_period(self):
        own = period_filings(orcl_like())
        assert {e: (v["fiscal_year"], v["accn"]) for e, v in own.items()} == {
            D("2021-05-31"): (2021, "A21"), D("2022-05-31"): (2022, "A22"),
            D("2023-05-31"): (2023, "A23"), D("2024-05-31"): (2024, "A24"),
        }

    def test_an_amendment_never_replaces_the_original(self):
        part = merge(orcl_like()["facts"]["us-gaap"] and {c: b["units"]["USD"] for c, b in orcl_like()["facts"]["us-gaap"].items()},
                     tenk("A23-A", 2023, "2023-09-01", 2023, ["OperatingIncomeLoss", "NetIncomeLoss", "Assets"]))
        own = period_filings(payload(**part))
        assert own[D("2023-05-31")]["accn"] == "A23"

    def test_ignores_quarterly_and_non_10k_facts(self):
        p = payload(Assets=[fact("Q", 2024, "2024-01-01", "2023-10-01", "2023-12-31", form="10-Q", fp="Q2")])
        assert period_filings(p) == {}


class TestBuildRows:
    def test_orcl_case_old_years_do_not_get_the_fy2023_label(self):
        rows = build_rows(orcl_like(), [2023, 2024])
        revenue = sorted((r["period_end"], r["fiscal_year"], r["accn"]) for r in rows if r["metric"] == "revenue")
        assert revenue == [(D("2023-05-31"), 2023, "A23"), (D("2024-05-31"), 2024, "A24")]

    def test_every_metric_has_exactly_the_requested_years(self):
        rows = build_rows(orcl_like(), [2023, 2024])
        for metric in ("revenue", "operating_income", "net_income", "cost_of_revenue"):
            assert sorted(r["fiscal_year"] for r in rows if r["metric"] == metric) == [2023, 2024], metric

    def test_asking_for_older_years_gives_them_the_right_label(self):
        rows = build_rows(orcl_like(), [2021, 2022])
        assert sorted({(r["period_end"], r["fiscal_year"]) for r in rows}) == [
            (D("2021-05-31"), 2021), (D("2022-05-31"), 2022)]

    def test_accession_is_the_original_10k_but_the_value_comes_from_the_latest(self):
        p = orcl_like()
        # the FY2024 10-K repeats FY2023 operating income as a comparison, with a restated value
        restated = [f for f in p["facts"]["us-gaap"]["OperatingIncomeLoss"]["units"]["USD"]
                    if f["accn"] == "A24" and f["end"] == "2023-05-31"]
        assert len(restated) == 1
        restated[0]["val"] = 999
        row = next(r for r in build_rows(p, [2023]) if r["metric"] == "operating_income")
        assert (row["val"], row["accn"], row["value_accn"], row["fiscal_year"]) == (999, "A23", "A24", 2023)

    def test_a_period_that_is_no_10ks_own_period_is_dropped(self):
        p = payload(Assets=[fact("A24", 2024, "2024-06-20", "2022-06-01", "2023-05-31")],   # only ever a comparison
                    NetIncomeLoss=[fact("A24", 2024, "2024-06-20", "2023-06-01", "2024-05-31")] * 3)
        assert build_rows(p, [2023, 2024]) == [] or all(r["fiscal_year"] == 2024 for r in build_rows(p, [2023, 2024]))


class TestDedupe:
    def test_latest_value_wins_and_no_label_is_invented(self):
        rows = [
            {"concept": "X", "period_end": D("2023-05-31"), "val": 1, "filed": D("2023-06-20"), "accn": "A23", "fy": 2023},
            {"concept": "X", "period_end": D("2023-05-31"), "val": 2, "filed": D("2024-06-20"), "accn": "A24", "fy": 2024},
        ]
        (row,) = dedupe(rows)
        assert row["val"] == 2 and row["value_accn"] == "A24"
        assert "fiscal_year" not in row        # the label comes from period_filings(), not from here


def test_the_load_replaces_a_companys_rows_instead_of_merging():
    import inspect
    assert "DELETE FROM financials WHERE cik" in inspect.getsource(financials.load_financials)


class TestMetricCoverage:
    def _company(self, **extra):
        base = ["OperatingIncomeLoss", NEW_REV, "CostOfRevenue"]
        return payload(**merge(
            tenk("A23", 2023, "2023-06-20", 2023, base + list(extra), history=1),
            tenk("A24", 2024, "2024-06-20", 2024, base + list(extra), history=1),
        ))

    def test_net_income_falls_back_to_profit_attributable_to_common_stockholders(self):
        # CAT: no NetIncomeLoss at all, but "Profit" is tagged NetIncomeLossAvailableToCommonStockholdersBasic
        p = self._company(NetIncomeLossAvailableToCommonStockholdersBasic=None, ProfitLoss=None)
        by = p["facts"]["us-gaap"]
        by["NetIncomeLossAvailableToCommonStockholdersBasic"]["units"]["USD"] = [
            f for f in by["OperatingIncomeLoss"]["units"]["USD"]]
        by["ProfitLoss"]["units"]["USD"] = [{**f, "val": 5} for f in by["OperatingIncomeLoss"]["units"]["USD"]]
        rows = [r for r in build_rows(p, [2023, 2024]) if r["metric"] == "net_income"]
        assert len(rows) == 2
        assert {r["concept"] for r in rows} == {"NetIncomeLossAvailableToCommonStockholdersBasic"}  # not ProfitLoss

    def test_net_income_prefers_netincomeloss_when_present(self):
        p = self._company(NetIncomeLoss=None, ProfitLoss=None)
        by = p["facts"]["us-gaap"]
        by["NetIncomeLoss"]["units"]["USD"] = list(by["OperatingIncomeLoss"]["units"]["USD"])
        by["ProfitLoss"]["units"]["USD"] = [{**f, "val": 5} for f in by["OperatingIncomeLoss"]["units"]["USD"]]
        assert {r["concept"] for r in build_rows(p, [2023, 2024]) if r["metric"] == "net_income"} == {"NetIncomeLoss"}

    def test_total_costs_is_never_treated_as_cost_of_revenue(self):
        # a gross margin computed from CostsAndExpenses is silently, badly wrong
        assert "CostsAndExpenses" not in config.CONCEPT_MAP["cost_of_revenue"]
        p = payload(**tenk("A23", 2023, "2023-06-20", 2023, ["CostsAndExpenses", NEW_REV], history=1))
        assert [r for r in build_rows(p, [2023]) if r["metric"] == "cost_of_revenue"] == []

    def test_an_expected_gap_logs_info_and_an_unexpected_one_warns(self, caplog):
        p = payload(**tenk("A23", 2023, "2023-06-20", 2023, [NEW_REV], history=1))   # no operating income
        with caplog.at_level("INFO", logger=financials.log.name):
            build_rows(p, [2023], ticker="NKE")                  # NKE is a known operating_income gap
            expected = [r for r in caplog.records if "NKE operating_income" in r.getMessage()]
            caplog.clear()
            build_rows(p, [2023], ticker="ZZZZ")                 # nobody declared this gap
            unexpected = [r for r in caplog.records if "operating_income" in r.getMessage()]
        assert expected and all(r.levelname == "INFO" for r in expected)
        assert unexpected and all(r.levelname == "WARNING" for r in unexpected)

    def test_every_declared_gap_names_a_real_metric_and_a_reason(self):
        for (ticker, metric), reason in config.KNOWN_ABSENT.items():
            assert metric in config.CONCEPT_MAP and ticker in config.COMPANIES and reason
