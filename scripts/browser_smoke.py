"""Exercise the running localhost service using only the bundled synthetic audio."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

DEMO = Path(__file__).resolve().parents[1] / "speech_density" / "web" / "demo.mp3"
CONSENT = "dialog input[required][type=checkbox]"
ALL = '[data-scope="all"]'
REPEAT = '[data-scope="repeat"]'
SUPPORT = '[data-scope="support"]'


def schedule_soon(page):
    # Set the native date input at second precision so the test need not wait a full minute.
    page.evaluate("""() => {
       const d = new Date(Date.now()+3000);
       const el = document.querySelector('#when');
       el.step = '1';
       el.value = new Date(d - d.getTimezoneOffset()*60000).toISOString().slice(0,19);
    }""")


def download(page, fmt):
    page.click("#export")
    page.select_option("#format", fmt)
    with page.expect_download() as dl:
        page.click("#submit")
    return dl.value.path().read_text(encoding="utf-8")


def check_semantics(page):
    report = json.loads(download(page, "json"))
    text = download(page, "txt")
    assert "重复" in text and "↩ #" in text
    assert "说话人" in page.locator("#turns .reference").first.inner_text()
    assert page.inner_text(f"{ALL} span") == f"{page.locator('#turns .unit').count()}句"
    assert page.is_visible(SUPPORT) == ("support_counts" in report["overall"]["semantic"])
    if report["semantic_version"] == 1:
        assert "每分钟加权" not in text and not page.locator(".roleRow").count()
        return
    names = ("evidence", "action", "insight", "proposal", "other")
    labels = ("事实", "决策/承诺", "判断", "建议", "其他")
    for i, row in enumerate([report["overall"], *report["speakers"]]):
        summary = row["semantic"]
        rate = f"{summary['value_points_per_minute']:.1f}"
        panel = page.locator("#insightMetrics" if not i else ".speaker").nth(max(0, i - 1))
        assert panel.locator(".rateRow strong").first.inner_text() == rate
        assert "每分钟加权 " + rate in text
        assert panel.locator(".roleRow span").all_text_contents() == [
            f"{label} {summary['role_counts'][key]}" for key, label in zip(names, labels)
        ]
        if support := summary.get("support_counts"):
            total = summary["role_counts"]["insight"] + summary["role_counts"]["proposal"]
            ratio = f"{support['reason'] + support['evidence']}/{total}" if total else "—"
            assert panel.locator(".rateRow strong").last.inner_text() == ratio
            assert f"观点依据 {ratio}" in text
    for turn in report["segments"]:
        for item in turn["semantic"]["items"]:
            unit = page.locator(f"#turns [data-unit='{item['id']}']")
            assert unit.get_attribute("data-role") == item["role"]
            weight = f"{item['value_weight']:.1f}"
            assert unit.locator(".valueWeight").inner_text().lstrip("+") == weight
            assert f"权重 {weight} · {item['text']}" in text
            if item["duplicate_of"] is not None:
                assert weight == "0.0" and f"↩ #{item['duplicate_of'] + 1}" in text
                assert not unit.locator(".support").count()
                if method := item.get("match_method"):
                    clue = {"exact": "原话重复", "recap": "简短数量复述", "semantic": "语义相近"}
                    assert clue[method] in unit.locator(".reference").get_attribute("title")
                    assert clue[method] in text


def check_support(page):
    page.click('[data-example="support"]')
    sample = page.input_value("#trial")
    page.set_viewport_size({"width": 320, "height": 800})
    page.click("#submit")
    results = page.locator("#textResults")
    results.locator("button.support").first.wait_for()
    assert results.locator(".rateRow strong").last.inner_text() == "2/3"
    assert results.locator(".support").all_text_contents() == ["证据", "理由", "未见依据"]
    results.locator("button.support").last.click()
    assert "道路施工" in results.locator(".supportDetail:visible").inner_text()
    assert results.evaluate("el => el.scrollWidth <= el.clientWidth")
    page.click("#return")
    page.set_viewport_size({"width": 1380, "height": 850})

    # Replace a transcript only in this browser session to exercise playback and export.
    page.locator(".edit").first.click()
    page.fill("#phrase", sample)
    page.click("#submit")
    page.wait_for_selector("dialog", state="hidden")
    page.select_option("#filter", "1")
    page.click(SUPPORT)
    assert page.inner_text(f"{SUPPORT} span") == "2句"
    assert page.locator("#turns .unit").count() == 2
    assert page.locator("#turns .support").all_text_contents() == ["证据", "理由"]
    page.locator("#turns button.support").first.click()
    quote = page.locator("#turns .supportDetail:visible")
    assert "四十名乘客" in quote.inner_text()
    assert "实验性提示" in quote.inner_text()
    quote.locator("button").click()
    page.wait_for_selector(".turn.active")
    assert page.locator('#backToMatch + [data-unit="0"]').is_visible()
    assert page.get_attribute(ALL, "aria-pressed") == "true"
    assert page.locator("#audio").evaluate("a => a.currentTime") < 4
    page.click("#backToMatch")
    assert page.get_attribute(SUPPORT, "aria-pressed") == "true"
    assert page.input_value("#filter") == "1"
    assert page.locator("#audio").evaluate("a => a.paused")
    assert "四十名乘客" in quote.inner_text()
    # Filtering must not discard any speakers, unmatched units or provenance on export.
    report = json.loads(download(page, "json"))
    assert len(report["segments"]) == 8 and len(report["speakers"]) == 2
    source = report["segments"][0]["semantic"]["items"][1]["support"]
    text = download(page, "txt")
    if method := source.get("method"):
        clue = {"explicit": "明确表达", "observation": "观察或实测", "inferred": "据语境推断"}
        assert clue[method] in quote.inner_text() and clue[method] in text
    assert "观点依据 · 证据 #1" in text and "“道路施工”" in text
    assert "观点依据 · 未见依据" in text and "不影响评分" in text
    page.click("#reset")
    page.wait_for_selector("#reset", state="hidden")
    assert page.get_attribute(ALL, "aria-pressed") == "true"


def check_review(page):
    if not page.locator("#insightMetrics .roleRow").count():
        assert page.is_hidden("#reviewTools")
        return

    def unit(index):
        return page.locator(f"#turns [data-unit='{index}']")

    def submit():
        page.click("#submit")
        page.wait_for_selector("dialog", state="hidden")

    initial = page.inner_text("#total")
    raw = json.loads(download(page, "json"))
    units = [u for segment in raw["segments"] for u in segment["semantic"]["items"]]
    suggested = next((u for u in units if u.get("related_ids")), None)
    if suggested:
        page.set_viewport_size({"width": 320, "height": 700})
        unit(suggested["id"]).locator(".category").click()
        page.click('[data-review="repeat"]')
        index = suggested["related_ids"][0]
        button = page.locator(f'#relatedSources button[data-related="{index}"]')
        assert units[index]["text"] in button.inner_text()
        button.click()
        assert button.get_attribute("aria-pressed") == "true"
        assert page.input_value("#original") == str(index)
        assert page.locator("dialog").evaluate("el => el.scrollWidth <= el.clientWidth")
        page.click("#close")
        assert page.inner_text("#total") == initial and page.is_hidden("#resetReviews")
    page.set_viewport_size({"width": 320, "height": 700})
    unit(0).locator(".category").click()
    assert page.is_disabled('[data-review="repeat"]')
    page.select_option("#reviewRole", "other")
    assert page.locator("dialog").evaluate("el => el.scrollWidth <= el.clientWidth")
    submit()
    assert page.inner_text("#total") != initial
    assert unit(0).locator(".valueWeight").inner_text() == "0.0"
    unit(0).locator(".reviewed").click()
    page.click('[data-review="auto"]')
    submit()
    assert page.inner_text("#total") == initial
    assert page.is_hidden("#resetReviews")

    unit(1).locator(".category").click()
    page.click('[data-review="repeat"]')
    assert not page.locator('#original option[value="1"]').count()
    page.select_option("#original", "0")
    submit()
    assert unit(1).locator(".duplicate").count() == 1
    unit(0).locator(".category").click()
    assert page.locator("#reviewRole option[value=other]:disabled").count() == 1
    page.select_option("#reviewRole", "action")
    submit()
    assert unit(1).get_attribute("data-role") == "action"

    page.select_option("#filter", "1")
    page.click(REPEAT)
    assert page.inner_text(f"{REPEAT} span") == "1句"
    assert page.locator("#turns .unit").count() == 1
    assert "三百人" in unit(1).locator(".originalQuote").inner_text()
    assert page.locator("#turns").evaluate("el => el.scrollWidth <= el.clientWidth")
    reviewed = json.loads(download(page, "json"))["segments"][0]["semantic"]["items"][1]
    if "match_method" in reviewed:
        assert reviewed["match_method"] == "reviewed"
        assert "人工指定原句" in unit(1).locator(".originalQuote").inner_text()
    page.click("#exportLabels")
    assert not page.is_checked("#confirmReview")
    page.click("#submit")
    assert page.is_visible("dialog")
    page.check("#confirmReview")
    with page.expect_download() as dl:
        submit()
    data = json.loads(dl.value.path().read_text(encoding="utf-8"))
    assert set(data) == {"group", "items"} and data["group"].startswith("session-")
    rows = data["items"]
    assert len(rows) > page.locator("#turns .unit").count()
    assert all(set(u) == {"text", "role", "kind", "duplicate_of"} for u in rows)
    assert rows[0]["role"] == rows[1]["role"] == "action" and rows[1]["duplicate_of"] == 0

    unit(1).locator(".category").click()
    page.click('[data-review="new"]')
    page.select_option("#reviewRole", "evidence")
    page.route("**/api/review", lambda route: route.fulfill(status=503), times=1)
    page.click("#submit")
    page.wait_for_selector("#error")
    assert unit(1).locator(".reviewed.duplicate").count() == 1
    submit()
    assert not unit(1).locator(".reference").count()
    assert page.inner_text(f"{REPEAT} span") == "0句"
    assert page.locator("#turns .empty").is_visible()
    page.click("#turns .empty button")
    assert page.input_value("#filter") == "1"
    page.select_option("#filter", "")
    assert len(rows) == page.locator("#turns .unit").count()
    page.click("#resetReviews")
    submit()
    assert page.inner_text("#total") == initial
    assert not page.locator("button.reviewed").count()
    page.set_viewport_size({"width": 1380, "height": 850})


def check_ui(page):
    page.wait_for_selector(".turn")
    page.wait_for_selector("#status.ready")
    with page.expect_response("**/api/status") as status:
        page.click("#status")
    page.wait_for_selector("dialog")
    enabled = status.value.json().get("entailment") is True
    assert ("已开启本地语义蕴含复核。" in page.inner_text("dialog")) == enabled
    page.click("#close")
    for width in [320, 390, 768, 1380]:
        page.set_viewport_size({"width": width, "height": 850})
        assert page.evaluate("document.documentElement.scrollWidth") <= width
    check_semantics(page)
    check_review(page)
    page.click("#tryText")
    page.click("#submit")
    page.wait_for_selector("#textResults .duplicate")
    assert page.locator("#textResults .opinion").count() == 1
    if page.locator("#textResults .roleRow").count():
        page.click('[data-example="decision"]')
        assert not page.locator("#textResults .unit").count()
        page.click("#submit")
        page.wait_for_selector("#textResults .duplicate")
        assert page.locator("#textResults .category").all_text_contents() == [
            "建议",
            "重复",
            "决策/承诺",
            "事实",
        ]
        page.fill("#trialTime", "35")
        assert not page.locator("#textResults .unit").count()
    if page.locator('[data-example="support"]').count():
        if page.locator("#turns .category[title*='语义相近']").count():
            page.click('[data-example="meeting"]')
            page.click("#submit")
            page.wait_for_selector("#textResults .support")
            assert page.locator("#textResults .category").all_text_contents() == [
                "事实",
                "重复",
                "事实",
                "建议",
            ]
            page.locator("#textResults .support").click()
            assert "12条是关于发货的" in page.locator("#textResults .supportDetail").inner_text()
        check_support(page)
    else:
        page.click("#return")
    page.click("#lexicalMode")
    assert page.locator(".unit").count() == 0 and page.is_hidden("#scope")
    page.click("#meaningMode")
    page.select_option("#filter", "2")
    page.click(REPEAT)
    assert "四十秒" in page.locator(".originalQuote").first.inner_text()
    origin = page.locator(".unit:has(.reference)").first.get_attribute("data-unit")
    page.locator(".reference").first.click()
    page.wait_for_selector(".turn.active")
    assert page.locator("#filter").input_value() == ""
    assert page.get_attribute(ALL, "aria-pressed") == "true"
    assert "四十秒" in page.inner_text(".turn.active #backToMatch + .unit")
    assert 8 <= page.locator("#audio").evaluate("a => a.currentTime") < 12
    page.click("#forward")
    page.click("#play")
    assert page.locator("#audio").evaluate("a => a.currentTime") >= 5
    page.click("#backToMatch")
    assert page.input_value("#filter") == "2"
    assert page.get_attribute(REPEAT, "aria-pressed") == "true"
    assert 12 <= page.locator("#audio").evaluate("a => a.currentTime") < 13
    assert page.locator(f'[data-unit="{origin}"] .reference:focus').count()
    page.click(ALL)
    assert page.locator(".turn").count() == 4
    reviewed = page.is_visible("#reviewTools")
    if reviewed:
        page.locator("#turns button.category").first.click()
        page.click("#submit")
        page.wait_for_selector("button.reviewed")
    page.locator(".edit").first.click()
    page.fill("#phrase", "嗯，嗯，嗯，嗯，那个，那个，那个。")
    page.select_option("#person", "1")
    if reviewed:
        assert page.is_visible("dialog .warning")
        page.route("**/api/report", lambda route: route.fulfill(status=503), times=1)
        page.click("#submit")
        page.wait_for_selector("#error")
        assert page.locator("button.reviewed").count() == 1
    page.click("#submit")
    page.wait_for_selector("dialog", state="hidden")
    assert not page.locator("button.reviewed").count()
    assert page.locator(".turn").count() == 8
    assert page.locator(".segmentScore").nth(1).inner_text() == "0"
    page.click("#reset")
    page.wait_for_selector("#reset", state="hidden")


def check_file(page):
    page.click("#import")
    page.set_input_files("#file", DEMO)
    page.wait_for_selector("#clip")
    page.fill("#from", "0.2")
    page.fill("#to", "31.7")
    page.check(CONSENT)
    page.click("#submit")
    page.wait_for_function('document.querySelector("#badge").textContent==="已完成"', timeout=60000)
    assert page.locator(".turn").count() == 8
    assert page.locator(".speaker").count() == 2
    for fmt in ["json", "jsonl"]:
        contents = download(page, fmt)
        if fmt == "json":
            report = json.loads(contents)
            assert report["offset"] == 0.2 and report["duration"] == 31.5
            assert report["semantic_version"] in (1, 2)
            assert "repeats" in report["overall"]["semantic"]
        else:
            labels = [json.loads(line) for line in contents.splitlines()]
            assert len(labels) == 2 and all(row["score"] is None for row in labels)
            assert labels[0]["group"] == labels[1]["group"]


def check_recording(page):
    page.click("#schedule")
    page.check(CONSENT)
    page.click("#submit")
    page.click("#cancel")
    page.click("#schedule")
    page.fill("#minutes", "0.1")
    schedule_soon(page)
    page.check(CONSENT)
    page.click("#submit")
    page.wait_for_selector("#pending")
    page.wait_for_function('document.querySelector("#badge").textContent==="录音中"')
    page.wait_for_function('document.querySelector("#badge").textContent==="已完成"')
    assert page.locator(".turn").count()
    page.wait_for_function("document.querySelector('#audio').duration > 0")
    assert 4 < page.locator("#audio").evaluate("a => a.duration") <= 6.001
    page.click("#listen")
    page.check(CONSENT)
    page.click("#submit")
    page.wait_for_function('document.querySelector("#badge").textContent==="录音中"')
    page.wait_for_selector(".turn")
    assert page.is_hidden("#reviewTools") and not page.locator("button.category").count()
    page.click("#stop")
    page.wait_for_function('document.querySelector("#badge").textContent==="已完成"')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chromium", help="本地 Chromium 可执行文件路径")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        wav = Path(tmp) / "fake.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(DEMO), "-ar", "16000", "-ac", "1", str(wav)],
            check=True,
        )
        browser = p.chromium.launch(
            executable_path=args.chromium,
            args=[
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={wav}",
                "--use-fake-ui-for-media-stream",
            ],
        )
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:{args.port}")
        check_ui(page)
        check_file(page)
        check_recording(page)
        browser.close()
        assert not errors, errors
        print("页面、标签复核、选段、导出、定时与模拟麦克风测试均通过。")


if __name__ == "__main__":
    main()
