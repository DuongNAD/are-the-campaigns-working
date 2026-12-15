"""Tool arguments sent as broken JSON strings and labelled arm IDs are repaired before the gate."""

import json

from agent.tools import as_object, normalize_arms


def test_brace_closed_too_early_is_repaired():
    plan = {"allocations": [{"ad_variant_id": "ad_1"}], "evidence_refs": [{"source_id": "case_1"}]}
    text = json.dumps(plan)
    broken = text.replace('}], "evidence_refs"', '}]}, "evidence_refs"')
    obj, problem = as_object(broken, "plan")
    assert problem is None and obj == plan


def test_text_after_the_object_is_still_reported():
    obj, problem = as_object('{"a": 1} trailing words', "plan")
    assert obj is None and "unexpected text" in problem


def test_labelled_arms_keep_only_the_ids():
    plan = {"comparisons": [
        {"status": "analyzed", "comparison_id": "ab-test_1", "arms": ["arm_01 (ad_200, delivery_1)", "arm_02 treatment"]},
        {"status": "proposed", "comparison_id": None, "arms": ["arm_01 style label", "Current copy"]},
    ]}
    out = normalize_arms(plan)
    assert out["comparisons"][0]["arms"] == ["arm_01", "arm_02"]
    assert out["comparisons"][1]["arms"] == ["arm_01 style label", "Current copy"]


def test_approved_edits_come_from_the_question_or_a_cleared_render_limit():
    from agent.retrieval import CaseContext, get_placement_review
    from data.store import DataStore
    store = DataStore()
    requests = store.requests()
    edits = {c: get_placement_review(CaseContext(store, requests[c]))["approved_edits"]
             for c in ("case_52", "case_457", "case_638", "case_639", "case_595")}
    assert "top 76%" in edits["case_638"][0]                       # signed crop in the question
    assert "ad-limit_704" in edits["case_52"][0] and "ad-limit_706" in edits["case_457"][0]
    assert edits["case_639"] is None and edits["case_595"] is None  # must run in full / no edit approved


def test_exclusion_quoting_an_evidence_sentence_is_refused():
    from agent.retrieval import CaseContext
    from agent.tools import call_tool
    from data.store import DataStore
    store = DataStore()
    ctx = CaseContext(store, store.requests(sample=True)["case_18"])
    rules = {"exclusions": [{"ad_id": "ad_75", "scope_id": "scope_122", "reason": "secondary is pending",
                             "quote": "Use the approved Greater London and West Midlands reports.",
                             "source": "question", "source_id": "case_18"}]}
    out = call_tool(ctx, "allocate", {"case_rules": rules})
    assert "error" in out and "placement or creative condition" in str(out["details"])


def test_market_wording_and_storefront_condition_keeps_the_matching_ad():
    from agent.retrieval import CaseContext
    from agent.tools import call_tool
    from data.store import DataStore
    store = DataStore()
    ctx = CaseContext(store, store.requests()["case_595"])
    quote = ("Placement approval requires the shipped creative to use Panchvati, Nashik parlour wording and "
             "storefront creative.")
    bad = {"exclusions": [{"ad_id": "ad_71", "scope_id": "scope_1355", "reason": "Sambhajinagar address in image",
                           "quote": quote, "source": "question", "source_id": "case_595"}]}
    assert "meets the condition" in str(call_tool(ctx, "allocate", {"case_rules": bad})["details"])
    good = {"exclusions": [{"ad_id": "ad_72", "scope_id": "scope_1356", "reason": "Parbhani wording and storefront",
                            "quote": quote, "source": "question", "source_id": "case_595"}]}
    out = call_tool(ctx, "allocate", {"case_rules": good})
    assert [(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in out["allocations"]] == \
        [("ad_71", "scope_1355", 150)]


def test_auxiliary_secondary_reports_expose_other_audits_on_the_same_deliveries():
    """case_382 asks for a clean live-mode audit besides the first-attempt floor; the audit is a
    secondary report under another metric name and must reach the agent with its ID."""
    from agent.retrieval import CaseContext, get_performance
    from data.store import DataStore
    store = DataStore()
    requests = store.requests()
    perf = get_performance(CaseContext(store, requests["case_382"]))
    aux = {r["report_id"]: r for p in perf["pairs"] for r in (p["auxiliary_secondary_reports"] or [])}
    assert aux["secondary-report_1182"]["metric"] == "live_mode_misrouting_rate"
    assert (aux["secondary-report_1182"]["numerator"], aux["secondary-report_1182"]["denominator"]) == (0, 376)
    assert aux["secondary-report_1183"]["rate_pct"] == 0
    assert all(r["metric"] != requests["case_382"].secondary_metric for r in aux.values())
    perf = get_performance(CaseContext(store, requests["case_429"]))
    aux = {r["report_id"] for p in perf["pairs"] for r in (p["auxiliary_secondary_reports"] or [])}
    assert {"secondary-report_1217", "secondary-report_1218"} <= aux


def test_auxiliary_secondary_reports_respect_the_cutoff(make_store):
    from tests.conftest import secondary
    store = make_store({"secondary_reports": [
        secondary("secondary-report_1", "delivery_1", 1, 20),
        secondary("secondary-report_2", "delivery_1", 0, 50, "2026-03-04", metric="live_audit"),
        secondary("secondary-report_3", "delivery_1", 3, 50, "2026-03-09", metric="live_audit"),
        secondary("secondary-report_4", "delivery_1", 5, 50, "2026-03-12", metric="live_audit"),
    ]})
    rows = store.other_secondaries(["delivery_1"], "return_rate", "2026-03-10")
    assert [r["report_id"] for r in rows] == ["secondary-report_3"]
    assert store.other_secondaries(["delivery_1"], "return_rate", "2026-03-03") == []
