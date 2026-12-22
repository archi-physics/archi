"""req.r3-ops-self-monitoring.health: the signals the instance-health automation reads, as plain data."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from archi.health import signals
from archi.health.config import HealthConfig
from archi.health.problems import Problem, ProblemError, make_key, slug
from health_eval_reports import scored, write_report

NOW = datetime(2026, 10, 25, 12, 0, tzinfo=timezone.utc)


def doctor(*checks):
    return {"ok": not any(c["status"] == "fail" for c in checks), "instance": "/i", "checks": list(checks)}


def check(id_, status, message="m", remediation="", footgun="", data=None):
    return {"id": id_, "status": status, "message": message, "remediation": remediation, "footgun": footgun,
            "data": data or {}}


def freshness(*rows):
    return check("source-freshness", "fail", "2 of 3 sources over their max_staleness", "okg ingest",
                 data={"sources": list(rows)})


def row(source, ok, last="2026-09-20T10:00:00+00:00", limit="24h", age="35d", reason="last run 35d ago, over the 24h limit"):
    return {"source": source, "ok": ok, "last_reconcile_at": last, "max_staleness": limit, "age": age, "reason": reason}


# --- keys ------------------------------------------------------------------------


def test_a_key_names_the_check_and_the_subject_and_a_file():
    assert make_key("source-freshness", "jira.jira") == "source-freshness/jira.jira"
    weird = make_key("services", "weird name!")
    assert weird.startswith("services/weird_name-") and weird == make_key("services", "weird name!")
    assert slug("source-freshness/jira.jira") == "source-freshness--jira.jira"
    with pytest.raises(ProblemError):
        slug("no-subject")
    with pytest.raises(ProblemError):
        Problem(key="a/b", family="nonsense", title="t", detail="d")


# --- doctor ------------------------------------------------------------------------


def test_each_late_source_is_its_own_problem_and_the_fresh_ones_are_not():
    report = doctor(freshness(row("jira.jira", False), row("docsite.docs", True, age="1h"),
                              row("twiki.twiki", False, last=None, reason="no completed run")))
    problems = signals.doctor_problems(report)
    assert [p.key for p in problems] == ["source-freshness/jira.jira", "source-freshness/twiki.twiki"]
    assert all(p.family == "doctor" and p.severity == "error" for p in problems)
    assert "2026-09-20T10:00:00+00:00" in problems[0].detail and "24h" in problems[0].detail
    assert "none recorded" in problems[1].detail


def test_a_late_source_issue_text_has_no_age_so_it_does_not_change_between_runs():
    a = signals.doctor_problems(doctor(freshness(row("jira.jira", False, age="35d"))))
    b = signals.doctor_problems(doctor(freshness(row("jira.jira", False, age="36d", reason="last run 36d ago"))))
    assert a == b


def test_other_failing_checks_are_one_problem_each_with_the_remediation():
    report = doctor(check("services", "fail", "mcp: absent", "archi up", "FG-16"), check("published", "pass"),
                    check("okg-lint", "skip"), check("data-root", "warn", "slow"))
    problems = signals.doctor_problems(report)
    assert [p.key for p in problems] == ["services/instance"]
    assert "archi up" in problems[0].detail and "FG-16" in problems[0].detail


def test_warnings_count_only_when_asked_and_ignored_checks_never():
    report = doctor(check("data-root", "warn", "slow"), check("services", "fail", "down"))
    assert [p.key for p in signals.doctor_problems(report, include_warnings=True)] == ["data-root/instance", "services/instance"]
    assert signals.doctor_problems(report, include_warnings=True)[0].severity == "warning"
    assert [p.key for p in signals.doctor_problems(report, ignore=["services"])] == []


# --- ingest ------------------------------------------------------------------------


def test_a_blocked_frontier_is_an_ingest_problem_and_a_fresh_one_is_not():
    report = {"rows": [
        {"registry_source_name": "jira.jira", "frontier_state": "blocked", "last_attempt_status": "FAILED",
         "last_attempt_run_id": "run-9", "last_error": "401 from jira", "read_visibility_state": "last_run_failed"},
        {"registry_source_name": "docsite.docs", "frontier_state": "fresh"},
        {"registry_source_name": "twiki.twiki", "frontier_state": "publish_pending"},
    ]}
    (problem,) = signals.frontier_problems(report)
    assert problem.key == "ingest/jira.jira" and problem.family == "ingest"
    assert "401 from jira" in problem.detail and "run-9" in problem.detail


# --- automation errors ---------------------------------------------------------------


def decisions(automation, verdicts, hours_ago=1):
    when = (NOW - timedelta(hours=hours_ago)).isoformat()
    return [{"node_id": f"ops_decision:{automation}-{i}", "attrs": {"automation": automation, "verdict": v, "decided_at": when}}
            for i, v in enumerate(verdicts)]


def reader(rows):
    return lambda subtype: rows if subtype == "ops_decision" else []


def test_an_automation_whose_decisions_are_mostly_errors_is_a_problem():
    rows = decisions("triage", ["error", "error", "observed", "invalid_proposal"]) + decisions("health", ["observed"] * 5)
    (problem,) = signals.automation_error_problems(reader(rows), NOW)
    assert problem.key == "automation-errors/triage"
    assert "3 of the last 4" in problem.detail


def test_too_few_decisions_or_old_ones_do_not_make_a_rate():
    assert signals.automation_error_problems(reader(decisions("t", ["error", "error"])), NOW) == []
    old = decisions("t", ["error"] * 5, hours_ago=48)
    assert signals.automation_error_problems(reader(old), NOW) == []
    capped = decisions("t", ["budget_exhausted"] * 5 + ["halted"] * 5)
    assert signals.automation_error_problems(reader(capped), NOW) == []


# --- eval -------------------------------------------------------------------------
# Fixture report.json files only (health_eval_reports.write_report): no eval runs here.


def runs(directory, *passed_counts, bundle="cern-team", model="qwen3:8b", threshold=7):
    """One run per count (None: execution_failed), a day apart, kept as `archi eval --out <dir>/<bundle>/<date>`."""
    for day, passed in enumerate(passed_counts, start=1):
        statuses = ["execution_failed"] * 10 if passed is None else scored(passed)
        write_report(directory, bundle=bundle, model=model, threshold=threshold, started_at=f"2026-10-{day:02d}T03:00:00Z",
                     statuses=statuses, error="MCP endpoint not usable: refused" if passed is None else None,
                     sub=f"2026-10-{day:02d}")


def test_with_no_eval_report_the_signal_is_skipped_and_says_so(tmp_path):
    problems, notes = signals.eval_problems(tmp_path / "eval")
    assert problems == [] and [n["signal"] for n in notes] == ["eval"] and "no eval report exists" in notes[0]["reason"]


def test_a_latest_run_below_the_bundle_threshold_is_an_error_even_with_no_history(tmp_path):
    write_report(tmp_path, started_at="2026-10-26T03:00:00Z", statuses=scored(5))  # the archi eval default place
    (problem,), notes = signals.eval_problems(tmp_path)
    assert problem.key == "eval/cern-team" and problem.severity == "error"
    assert problem.title == "Eval of cern-team is below its threshold"
    assert "passed 5 of 10" in problem.detail and "threshold of 7" in problem.detail
    assert "cern-team/report.json" in problem.detail
    assert [n["signal"] for n in notes] == ["eval-trend"] and "no earlier run" in notes[0]["reason"]


def test_a_passing_run_with_no_history_is_healthy_and_says_the_trend_was_not_judged(tmp_path):
    write_report(tmp_path, started_at="2026-10-26T03:00:00Z", statuses=scored(8))
    problems, notes = signals.eval_problems(tmp_path)
    assert problems == [] and [n["signal"] for n in notes] == ["eval-trend"]


def test_a_drop_beyond_the_margin_is_a_warning_while_the_threshold_still_holds(tmp_path):
    runs(tmp_path, 9, 9, 9, 7)  # mean of the three before: 0.90; latest 0.70, still at the threshold of 7
    (problem,), notes = signals.eval_problems(tmp_path)
    assert notes == [] and problem.key == "eval/cern-team" and problem.severity == "warning"
    assert problem.title == "Eval score of cern-team dropped"
    assert "0.20 below the mean score 0.90 of the 3 earlier run(s)" in problem.detail


# --- eval: the paired trend (issue 907) --------------------------------------------------------
# A report keeps the status of every question, so a drop is judged on the questions that changed for good:
# those that passed in every earlier run and do not pass now. Questions that pass only some of the time are
# noise, and a flip in one of them is not a regression.

STEADY = [1] * 8  # eight questions that pass in every run


def paired_runs(directory, *flags_per_run, threshold=7):
    """One run per entry, a day apart; question i of a run passes when the i-th flag of the entry is true."""
    for day, flags in enumerate(flags_per_run, start=1):
        write_report(directory, started_at=f"2026-10-{day:02d}T03:00:00Z", sub=f"2026-10-{day:02d}",
                     statuses=["pass" if flag else "fail" for flag in flags], threshold=threshold)


def test_two_flaky_questions_flipping_are_not_a_drop(tmp_path):
    # q8 and q9 pass only some of the time: 0.9, 0.9, 1.0 before and 0.8 now. The mean drop is 0.13, over 0.1.
    paired_runs(tmp_path, STEADY + [1, 0], STEADY + [0, 1], STEADY + [1, 1], STEADY + [0, 0])
    problems, notes = signals.eval_problems(tmp_path)
    assert problems == []
    (note,) = notes
    assert note["signal"] == "eval-trend" and note["reason"].startswith("bundle cern-team: the score fell 0.13")
    assert "only 0 question(s) passed in every earlier run and do not pass now (none)" in note["reason"]
    assert "2 question(s) pass only some of the time" in note["reason"]


def test_a_steady_loss_of_questions_is_a_warning_that_names_them_with_the_exact_test(tmp_path):
    paired_runs(tmp_path, [1] * 10, [1] * 10, [1] * 10, [1] * 6 + [0] * 4, threshold=5)
    (problem,), notes = signals.eval_problems(tmp_path)
    assert notes == [] and problem.severity == "warning" and problem.title == "Eval score of cern-team dropped"
    assert "0.40 below the mean score 1.00 of the 3 earlier run(s)" in problem.detail
    assert ("Paired by question with the 3 earlier run(s): 4 passed in every earlier run and do not pass now "
            "(q6, q7, q8, q9); 0 failed in every earlier run and pass now (none); exact one-sided sign test "
            "p = 0.0625. 0 question(s) that passed only some earlier runs are not counted.") in problem.detail


def test_questions_won_back_are_set_against_the_ones_lost(tmp_path):
    # q0, q1, q2 are lost for good, and q9, which always failed, now passes: three lost, one won back
    paired_runs(tmp_path, [1] * 9 + [0], [1] * 9 + [0], [0, 0, 0] + [1] * 7)
    (problem,), _ = signals.eval_problems(tmp_path)
    assert ("3 passed in every earlier run and do not pass now (q0, q1, q2); "
            "1 failed in every earlier run and pass now (q9); exact one-sided sign test p = 0.3125.") in problem.detail


def test_the_paired_rule_only_confirms_a_drop_it_never_adds_one(tmp_path):
    paired_runs(tmp_path, [1] * 9 + [0], [1] * 9 + [0], [1] * 8 + [0, 0])
    assert signals.eval_problems(tmp_path) == ([], [])  # 0.9 -> 0.8 is exactly the default margin


def test_a_threshold_failure_is_an_error_even_when_the_drop_is_only_flaky_questions(tmp_path):
    paired_runs(tmp_path, STEADY + [1, 0], STEADY + [0, 1], STEADY + [1, 1], STEADY + [0, 0], threshold=9)
    (problem,), notes = signals.eval_problems(tmp_path)
    assert problem.severity == "error" and "threshold of 9" in problem.detail
    assert "below the mean score" not in problem.detail
    assert [n["signal"] for n in notes] == ["eval-trend"]


def test_with_one_earlier_run_a_flip_cannot_be_told_from_noise_so_the_score_drop_decides(tmp_path):
    paired_runs(tmp_path, [1] * 10, [1] * 8 + [0, 0])
    (problem,), notes = signals.eval_problems(tmp_path)
    assert notes == [] and problem.severity == "warning" and "0.20 below the mean score 1.00" in problem.detail
    assert "Paired by question" not in problem.detail  # too few earlier runs to pair


def test_a_run_whose_questions_do_not_match_its_own_summary_is_not_paired(tmp_path):
    paired_runs(tmp_path, STEADY + [1, 0], STEADY + [0, 1], STEADY + [1, 1], threshold=5)
    latest = write_report(tmp_path, started_at="2026-10-04T03:00:00Z", sub="2026-10-04", statuses=scored(7),
                          threshold=5)
    report = json.loads(latest.read_text())
    report["passed"] = 6  # the summary and the question list disagree, so only the summary is believed
    latest.write_text(json.dumps(report))
    (problem,), _ = signals.eval_problems(tmp_path)
    assert problem.severity == "warning" and "0.33 below the mean score 0.93" in problem.detail
    assert "Paired by question" not in problem.detail


def test_a_run_needs_distinct_question_ids_and_matching_counts_to_be_paired():
    def run(ids, passed_ids, passed):
        return signals.EvalRun(bundle="b", model="m", started_at="t", started=NOW, status="passed", passed=passed,
                               total=len(ids), threshold=1, error=None, path="p", question_ids=tuple(ids),
                               passed_questions=tuple(passed_ids))

    assert run(["a", "b"], ["a"], 1).has_outcomes
    assert not run(["a", "a"], ["a"], 1).has_outcomes  # one id twice: which question passed?
    assert not run(["a", "b"], ["a"], 2).has_outcomes  # the summary says two passed, the questions say one


def test_a_gradual_slide_of_one_steady_question_is_inside_the_margin(tmp_path):
    runs(tmp_path, 9, 9, 8, 7)  # 0.87 -> 0.70, but only q7 passed in every earlier run and fails now (q8 is half)
    problems, notes = signals.eval_problems(tmp_path)
    assert problems == [] and [n["signal"] for n in notes] == ["eval-trend"]
    assert "only 1 question(s) passed in every earlier run and do not pass now (q7)" in notes[0]["reason"]
    assert "1 question(s) pass only some of the time" in notes[0]["reason"]


def test_questions_that_could_not_be_asked_are_not_counted_as_regressions(tmp_path):
    paired_runs(tmp_path, [1] * 10, [1] * 10, [1] * 10, threshold=5)
    write_report(tmp_path, started_at="2026-10-26T03:00:00Z", threshold=5,
                 statuses=["pass"] * 6 + ["execution_failed"] * 2 + ["fail"] * 2)
    (problem,), _ = signals.eval_problems(tmp_path)
    assert problem.severity == "warning"
    assert "2 passed in every earlier run and do not pass now (q8, q9)" in problem.detail  # not q6 and q7
    assert "could not be asked" in problem.detail and "q6, q7" in problem.detail


# The 10 cern-team runs bernardorubio posted on issue 907: one row per question, one column per run r0..r9,
# R right and W wrong. Scores 8, 6, 6, 7, 8, 7, 6, 6, 6, 7. fts3-level, fts3-site-control and fts3-features
# pass only some of the time; workshop-opensearch and workshop-vision-language fail every run.
CERN_TEAM_RUNS = {
    "fts3-what-is": "RRRRRRRRRR",
    "fts3-level": "RRRRRRRWRR",
    "fts3-version": "RRRRRRRRRR",
    "fts3-site-control": "RWWRRRWRWR",
    "fts3-features": "RWWWRWWWWW",
    "rucio-moved": "RRRRRRRRRR",
    "workshop-what": "RRRRRRRRRR",
    "workshop-dates": "RRRRRRRRRR",
    "workshop-opensearch": "WWWWWWWWWW",
    "workshop-vision-language": "WWWWWWWWWW",
}


def cern_team_runs(directory, runs, *, threshold, lost=()):
    """Write the given runs (indices into r0..r9) in order, a day apart; `lost` fail in the last one."""
    for i, run in enumerate(runs):
        statuses = []
        for question, row in CERN_TEAM_RUNS.items():
            failed = row[run] == "W" or (i == len(runs) - 1 and question in lost)
            statuses.append("fail" if failed else "pass")
        path = write_report(directory, started_at=f"2026-12-{i + 1:02d}T03:00:00Z", sub=f"r{i}",
                            statuses=statuses, threshold=threshold, model="qwen3:4b")
        report = json.loads(path.read_text())
        for question, name in zip(report["questions"], CERN_TEAM_RUNS):
            question["id"] = name
        path.write_text(json.dumps(report))


def trend_outcome(directory):
    """'drop' when the trend warning fired, 'noise' when a drop was set aside as flaky, else 'quiet'."""
    problems, notes = signals.eval_problems(directory)
    if any("below the mean score" in p.detail for p in problems):
        return "drop"
    return "noise" if any("Not judged a drop" in n["reason"] for n in notes) else "quiet"


def test_the_ten_cern_team_runs_of_issue_907_raise_no_paired_trend_warning(tmp_path):
    # threshold 0 so that only the trend is judged: at the bundle's 7 the 6/10 runs are threshold errors
    sequences = ([list(range(k + 1)) for k in range(1, 10)]  # prefixes r0..rk
                 + [list(range(s, s + 4)) for s in range(7)]  # 4 consecutive runs: 3 earlier and the latest
                 + [list(range(s, s + 3)) for s in range(8)]  # 3 consecutive runs
                 + [[s, s + 1] for s in range(9)])  # consecutive pairs
    outcomes = {}
    for n, runs in enumerate(sequences):
        cern_team_runs(tmp_path / f"s{n}", runs, threshold=0)
        outcomes[tuple(runs)] = trend_outcome(tmp_path / f"s{n}")
    # with one earlier run the score drop alone decides, as before: r0 (8/10) to r1 (6/10) warns
    assert {runs for runs, outcome in outcomes.items() if outcome == "drop"} == {(0, 1)}
    # r6 (6/10) after r3, r4, r5 (or r4, r5) drops past min_drop, but only flaky questions moved
    assert {runs for runs, outcome in outcomes.items() if outcome == "noise"} == {
        tuple(range(7)), (3, 4, 5, 6), (4, 5, 6)}


def test_losing_the_steady_cern_team_questions_is_still_a_trend_warning(tmp_path):
    steady = ("rucio-moved", "workshop-what", "fts3-what-is")
    cern_team_runs(tmp_path / "three", list(range(10)), threshold=0, lost=steady)  # r9 again, 3 steady lost
    (problem,), notes = signals.eval_problems(tmp_path / "three")
    assert notes == [] and problem.severity == "warning"
    assert ("3 passed in every earlier run and do not pass now (fts3-what-is, rucio-moved, workshop-what)"
            in problem.detail)
    cern_team_runs(tmp_path / "two", [0, 3, 4, 5], threshold=0, lost=steady[:2])  # r5 again, 2 steady lost
    (problem,), _ = signals.eval_problems(tmp_path / "two")
    assert problem.severity == "warning"
    assert "2 passed in every earlier run and do not pass now (rucio-moved, workshop-what)" in problem.detail
    cern_team_runs(tmp_path / "real", list(range(10)), threshold=7, lost=steady)  # the bundle's threshold
    (problem,), _ = signals.eval_problems(tmp_path / "real")
    assert problem.severity == "error" and "below the bundle's threshold of 7" in problem.detail


def test_the_sign_test_is_exact():
    assert signals.sign_test_p(0, 0) == 1.0 and signals.sign_test_p(0, 5) == 1.0
    assert signals.sign_test_p(1, 0) == 0.5
    assert signals.sign_test_p(5, 0) == 1 / 32
    assert signals.sign_test_p(3, 1) == 5 / 16  # P(X >= 3) for X ~ Binomial(4, 1/2): (4 + 1) / 16
    assert signals.sign_test_p(4, 4) == 163 / 256


def test_below_threshold_and_dropped_is_one_error_that_says_both(tmp_path):
    runs(tmp_path, 9, 6)
    (problem,), _ = signals.eval_problems(tmp_path)
    assert problem.severity == "error" and "threshold of 7" in problem.detail and "0.30 below" in problem.detail


def test_a_one_question_dip_is_within_the_default_margin_and_the_margin_is_a_setting(tmp_path):
    runs(tmp_path, 8, 7)  # 0.8 -> 0.7: exactly the default 0.1, which is not more than it
    assert signals.eval_problems(tmp_path) == ([], [])
    (problem,), _ = signals.eval_problems(tmp_path, min_drop=0.05)
    assert problem.severity == "warning" and "allowed drop is 0.05" in problem.detail


def test_only_the_last_three_earlier_runs_make_the_baseline(tmp_path):
    runs(tmp_path, 10, 10, 7, 7, 7, 7)  # the two 10s are older than the window
    assert signals.eval_problems(tmp_path) == ([], [])


def test_an_execution_failed_run_is_a_failed_signal_not_a_low_score(tmp_path):
    runs(tmp_path, 9, None)
    (problem,), _ = signals.eval_problems(tmp_path)
    assert problem.key == "eval/cern-team" and problem.severity == "error"
    assert problem.title == "Eval of cern-team could not run"
    assert "execution_failed" in problem.detail and "MCP endpoint not usable: refused" in problem.detail
    assert "failed health signal, not a low score" in problem.detail and "passed" not in problem.detail


def test_an_execution_failed_run_is_left_out_of_the_baseline(tmp_path):
    runs(tmp_path, 9, None, 9)  # the failed run in between is not a 0 that would make the 9 look like a rise
    assert signals.eval_problems(tmp_path) == ([], [])
    runs(tmp_path / "b", 9, None, 7)  # nor does it pull the baseline down and hide a real drop
    (problem,), _ = signals.eval_problems(tmp_path / "b")
    assert "0.20 below the mean score 0.90 of the 1 earlier run(s)" in problem.detail


def test_a_grown_question_set_is_not_compared_with_the_old_one(tmp_path):
    runs(tmp_path, 9, 9)  # 0.90 on ten questions
    write_report(tmp_path, started_at="2026-10-26T03:00:00Z", statuses=scored(9, total=12))  # 0.75, same smoke file
    problems, notes = signals.eval_problems(tmp_path)
    assert problems == [] and [n["signal"] for n in notes] == ["eval-trend"] and "same question set" in notes[0]["reason"]


def test_a_changed_prompt_hash_is_another_measurement(tmp_path):
    runs(tmp_path, 9, 9)
    write_report(tmp_path, started_at="2026-10-26T03:00:00Z", statuses=scored(7), prompt_hash="sha256:p2")
    problems, notes = signals.eval_problems(tmp_path)
    assert problems == [] and [n["signal"] for n in notes] == ["eval-trend"]


def test_questions_that_could_not_be_asked_are_named_and_not_read_as_wrong_answers(tmp_path):
    runs(tmp_path, 9, 9)
    write_report(tmp_path, started_at="2026-10-26T03:00:00Z",
                 statuses=["pass"] * 6 + ["execution_failed"] * 3 + ["fail"])  # a fail run, not execution_failed
    (problem,), _ = signals.eval_problems(tmp_path)
    assert problem.title == "Eval of cern-team is below its threshold" and "passed 6 of 10" in problem.detail
    assert "3 of the 10 questions could not be asked (`execution_failed`: q6, q7, q8)" in problem.detail
    assert "not wrong answers" in problem.detail


def test_a_run_with_questions_that_could_not_be_asked_is_never_a_baseline(tmp_path):
    runs(tmp_path, 9)
    write_report(tmp_path, started_at="2026-10-02T03:00:00Z", statuses=["pass"] * 7 + ["execution_failed"] * 3,
                 sub="2026-10-02")
    write_report(tmp_path, started_at="2026-10-03T03:00:00Z", statuses=scored(8), sub="2026-10-03")
    # with the partial run the mean would be 0.80 and 0.80 no drop; without it, 0.90 -> 0.80
    (problem,), _ = signals.eval_problems(tmp_path, min_drop=0.05)
    assert "0.10 below the mean score 0.90 of the 1 earlier run(s)" in problem.detail


def test_only_the_bundles_the_instance_lists_are_judged(tmp_path):
    runs(tmp_path, 4, bundle="cern-team")
    runs(tmp_path, 4, bundle="retired-bundle")
    (problem,), notes = signals.eval_problems(tmp_path, bundles=lambda: ["cern-team"])
    assert problem.key == "eval/cern-team"
    assert "eval-unlisted" in [n["signal"] for n in notes]
    assert "retired-bundle" in next(n["reason"] for n in notes if n["signal"] == "eval-unlisted")


def test_an_old_newest_run_is_a_note_not_an_issue(tmp_path):
    runs(tmp_path, 9, 9)  # newest started 2026-10-02, 23 days before NOW
    problems, notes = signals.eval_problems(tmp_path, now=NOW)
    assert problems == [] and [n["signal"] for n in notes] == ["eval-stale"] and "14 days" in notes[0]["reason"]
    assert signals.eval_problems(tmp_path, now=NOW, max_age_days=30) == ([], [])


def test_runs_of_another_model_are_not_compared(tmp_path):
    runs(tmp_path, 10, model="big-model")
    write_report(tmp_path, model="qwen3:8b", started_at="2026-10-26T03:00:00Z", statuses=scored(7))
    problems, notes = signals.eval_problems(tmp_path)
    assert problems == [] and [n["signal"] for n in notes] == ["eval-trend"] and "qwen3:8b" in notes[0]["reason"]


def test_each_bundle_is_its_own_problem(tmp_path):
    runs(tmp_path, 9, 9, bundle="cern-team")
    runs(tmp_path, 9, 4, bundle="cms-physics")
    (problem,), notes = signals.eval_problems(tmp_path)
    assert problem.key == "eval/cms-physics" and notes == []


def test_the_same_report_twice_is_one_run_and_the_text_is_stable(tmp_path):
    runs(tmp_path, 9, 6)
    first = signals.eval_problems(tmp_path)
    write_report(tmp_path, started_at="2026-10-02T03:00:00Z", statuses=scored(6), sub="copy")
    assert signals.eval_problems(tmp_path) == first  # no new run, no new text, so the issue is not rewritten


def test_a_report_json_of_another_kind_is_left_out(tmp_path):
    (tmp_path / "context").mkdir()
    (tmp_path / "context" / "report.json").write_text(json.dumps({"schema": "archi-context-report/1", "score": 0.1}))
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "report.json").write_text(json.dumps({"score": 0.1}))
    assert [n["signal"] for n in signals.eval_problems(tmp_path)[1]] == ["eval"]


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(schema="archi-eval-report/2"), "not one this reader knows"),
    (lambda d: d.pop("pass_threshold"), "not a usable eval report"),
    (lambda d: d.update(started_at=""), "started_at must be a non-empty string"),
    (lambda d: d.update(status="maybe"), "status 'maybe'"),
])
def test_an_eval_report_that_cannot_be_read_raises(tmp_path, mutate, message):
    path = write_report(tmp_path, started_at="2026-10-26T03:00:00Z", statuses=scored(8))
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        signals.eval_problems(tmp_path)


def test_the_reports_are_found_under_the_data_root_or_the_configured_directory(tmp_path):
    from archi.stack.instance import Instance, Ports

    inst = Instance(dir=tmp_path / "inst", name="demo", bundles=["cern-team"], data_root=tmp_path / "data",
                    runtime="docker", ports=Ports(graph_db=15432, mcp=18080, webui=13000))
    inst.dir.mkdir()
    inst.save()
    assert signals.eval_reports_dir(inst.dir) == tmp_path / "data" / "eval"
    assert signals.eval_reports_dir(inst.dir, "evals") == inst.dir / "evals"
    assert signals.eval_reports_dir(inst.dir, str(tmp_path / "x")) == tmp_path / "x"


def test_the_eval_settings_are_read_and_checked():
    from archi.health.tracker import TrackerError

    assert HealthConfig.from_proposer({}).eval_min_drop == 0.1 and HealthConfig().eval_reports_dir is None
    cfg = HealthConfig.from_proposer({"eval": {"min_drop": 0.2, "reports_dir": "/srv/evals"}})
    assert (cfg.eval_min_drop, cfg.eval_reports_dir) == (0.2, "/srv/evals")
    for bad in ({"min_drop": 2}, {"min_drop": "lots"}, {"reports_dir": ""}, {"history": 3}):
        with pytest.raises(TrackerError):
            HealthConfig.from_proposer({"eval": bad})


# --- collect --------------------------------------------------------------------------


def collect(tmp_path, *, doctor_report=None, frontier=None, rows=(), **kw):
    def fail(msg):
        def go():
            raise RuntimeError(msg)
        return go

    return signals.collect(
        HealthConfig(eval_reports_dir=kw.get("eval_dir", "eval")), instance_dir=tmp_path, now=NOW,
        read_doctor=kw.get("read_doctor") or (lambda: doctor_report or doctor()),
        read_frontier=kw.get("read_frontier") or (lambda: frontier or {"rows": []}),
        read_ops_records=reader(list(rows)),
        read_bundles=kw.get("read_bundles", lambda: ["cern-team", "cms-physics"]),
    )


def test_collect_gathers_every_signal_and_reports_the_eval_skip(tmp_path):
    obs = collect(tmp_path, doctor_report=doctor(freshness(row("jira.jira", False))))
    assert [p.key for p in obs.problems] == ["source-freshness/jira.jira"]
    assert obs.scope == ["doctor", "ingest", "automation-errors", "monitor"]  # eval was not judged
    assert [s["signal"] for s in obs.skipped] == ["eval"] and "no eval report" in obs.skipped[0]["reason"]


def test_a_signal_that_cannot_be_read_becomes_a_monitor_problem_and_leaves_its_scope(tmp_path):
    def boom():
        raise RuntimeError("okg is down")

    obs = collect(tmp_path, read_frontier=boom)
    assert [p.key for p in obs.problems] == ["monitor/ingest"]
    assert "okg is down" in obs.problems[0].detail
    assert "ingest" not in obs.scope and "doctor" in obs.scope and "monitor" in obs.scope


def test_a_malformed_eval_report_is_a_monitor_problem_not_a_skip(tmp_path):
    (tmp_path / "eval" / "cern-team").mkdir(parents=True)
    (tmp_path / "eval" / "cern-team" / "report.json").write_text("{not json")
    obs = collect(tmp_path)
    assert [p.key for p in obs.problems] == ["monitor/eval"] and obs.skipped == []
    assert "eval" not in obs.scope


def test_with_no_archi_yaml_the_default_reports_place_is_unknown_and_that_is_a_monitor_problem(tmp_path):
    obs = collect(tmp_path, eval_dir=None)
    assert [p.key for p in obs.problems] == ["monitor/eval"] and "archi.yaml" in obs.problems[0].detail


def test_an_eval_finding_is_judged_and_a_missing_trend_does_not_take_eval_out_of_scope(tmp_path):
    write_report(tmp_path / "eval", started_at="2026-10-26T03:00:00Z", statuses=scored(5))
    write_report(tmp_path / "eval", bundle="cms-physics", started_at="2026-10-26T04:00:00Z", statuses=scored(9))
    obs = collect(tmp_path)
    assert [p.key for p in obs.problems] == ["eval/cern-team"]
    assert obs.scope == ["doctor", "ingest", "automation-errors", "eval", "monitor"]
    assert [s["signal"] for s in obs.skipped] == ["eval-trend", "eval-trend"]  # each bundle has one run so far


def test_a_healthy_eval_run_lets_its_old_issue_close(tmp_path):
    runs(tmp_path / "eval", 5, 9)
    obs = collect(tmp_path)
    assert obs.problems == [] and "eval" in obs.scope
    assert [s["signal"] for s in obs.skipped] == ["eval-stale"]  # 2026-10-02 is 23 days before NOW: a note only


def test_a_removed_bundle_cannot_hold_its_issue_open(tmp_path):
    runs(tmp_path / "eval", 4, bundle="retired-bundle")
    obs = collect(tmp_path, read_bundles=lambda: ["cern-team"])
    assert obs.problems == [] and "eval" in obs.scope  # judged, nothing found: eval/retired-bundle closes
    assert [s["signal"] for s in obs.skipped] == ["eval-unlisted"]


def test_the_bundle_list_comes_from_archi_yaml_by_default(tmp_path):
    from archi.stack.instance import Instance, Ports

    Instance(dir=tmp_path, name="demo", bundles=["cms-physics"], data_root=tmp_path / "data", runtime="docker",
             ports=Ports(graph_db=15432, mcp=18080, webui=13000)).save()
    runs(tmp_path / "eval", 4, bundle="cern-team")
    runs(tmp_path / "eval", 4, bundle="cms-physics")
    obs = collect(tmp_path, read_bundles=None)
    assert [p.key for p in obs.problems] == ["eval/cms-physics"]


def test_context_eval_runs_and_hidden_directories_are_never_read(tmp_path):
    """`archi eval --context` runs live under `eval/context/`, and a run being written sits in a hidden
    directory: neither is read, so a broken file there cannot break the eval signal."""
    good = write_report(tmp_path, started_at="2026-10-26T10:00:00Z", statuses=scored(8))
    claims = '{"schema": "archi-eval-report/1", "bundle": '  # claims the schema, then breaks off
    for rel in ("context/demo/20261027T030144Z/report.json", "context/report.json",
                "cern-team/.20261027T030144Z.tmp-7/report.json", ".partial/report.json"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(claims)
    assert [r.path for r in signals.read_eval_runs(tmp_path)] == [good.relative_to(tmp_path).as_posix()]
    broken = tmp_path / "cms-physics" / "report.json"
    broken.parent.mkdir()
    broken.write_text(claims)
    with pytest.raises(ValueError, match="not readable JSON"):  # a visible smoke report is still checked
        signals.read_eval_runs(tmp_path)


def test_two_default_archi_eval_runs_give_a_trend_with_no_out_flag(tmp_path):
    """#854: `archi eval` keeps each default run under <data root>/eval/<bundle>/<stamp>/, so the second run
    is compared with the first without any `--out`."""
    from archi.evaluation.runner import QuestionResult, Report, publish_report

    def report(started_at, passed):
        return Report(bundle="cern-team", model="qwen3:8b", model_url="http://127.0.0.1:11434/v1",
                      mcp_url="http://127.0.0.1:18080/mcp", pass_threshold=7,
                      smoke_file="bundles/cern-team/eval/smoke.yaml", prompt_hash="sha256:p1",
                      questions=[QuestionResult(f"q{i}", f"question {i}?", s) for i, s in enumerate(scored(passed))],
                      started_at=started_at)

    publish_report(report("2026-10-24T03:00:00Z", 10), tmp_path / "cern-team")
    publish_report(report("2026-10-25T03:00:00Z", 8), tmp_path / "cern-team")
    (problem,), notes = signals.eval_problems(tmp_path, now=NOW)
    assert notes == [] and problem.severity == "warning" and "0.20 below the mean score 1.00" in problem.detail
    assert "cern-team/20261025T030000Z/report.json" in problem.detail
