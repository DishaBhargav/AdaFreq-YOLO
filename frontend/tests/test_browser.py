"""Clicks through the app in Microsoft Edge (or the browser named in ADAFREQ_BROWSER), as an examiner would."""
import csv
import json
import os

import pytest
from playwright.sync_api import expect, sync_playwright

from frontend import results as result_files
from frontend.app import HERE, NAV
from frontend.detector import MODELS

PAGES = [(key, url) for key, url, _ in NAV]
SIZES = {"phone": (390, 844), "laptop": (1366, 768), "projector": (1920, 1080)}
RUN = 90_000


@pytest.fixture(scope="session")
def edge():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.environ.get("ADAFREQ_BROWSER", "msedge"))
        yield browser
        browser.close()


@pytest.fixture
def page(edge):
    """A page that fails the test if the browser reports any error."""
    context = edge.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page, errors = context.new_page(), []
    page.allowed = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    yield page
    context.close()
    left = [e for e in errors if not any(a in e for a in page.allowed)]
    assert not left, left


def photo():
    return json.loads((HERE / "demo_data/demo.json").read_text(encoding="utf-8"))["photos"][0]


def sample(page, url):
    page.goto(url + "/real")
    page.locator("#samples button").first.click()


def run(page):
    page.locator("#run").click()
    expect(page.locator("#state")).to_have_text("Done.", timeout=RUN)


def pressed(locator):
    return locator.get_attribute("aria-pressed") == "true"


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_page_fits_and_is_photographed(edge, url, shots, size, theme):
    w, h = SIZES[size]
    context = edge.new_context(viewport={"width": w, "height": h}, color_scheme=theme)
    page, errors = context.new_page(), []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    for key, path in PAGES:
        page.goto(url + path)
        page.wait_for_load_state("networkidle")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{key} is wider than the screen"
        assert page.locator("h1").count() == 1
        page.screenshot(path=str(shots / f"{key}-{size}-{theme}.png"), full_page=True)
    context.close()
    assert not errors


def test_every_link_leads_somewhere(page, url):
    links = set()
    for _, path in PAGES:
        page.goto(url + path)
        page.wait_for_load_state("networkidle")
        links |= set(page.eval_on_selector_all("a[href]", "all => all.map(a => a.href)"))
    assert len(links) > 20
    for link in links:
        assert link.startswith(url), link
        assert page.request.get(link).status == 200, link


def test_menu_and_theme(page, url):
    page.goto(url)
    for key, path in PAGES[1:]:
        page.locator(f'nav a[href="{path}"]').click()
        expect(page.locator("nav a[aria-current]")).to_have_attribute("href", path)
    before = page.evaluate("getComputedStyle(document.body).backgroundColor")
    page.locator("#theme").click()
    after = page.evaluate("getComputedStyle(document.body).backgroundColor")
    assert before != after
    page.reload()
    assert page.evaluate("getComputedStyle(document.body).backgroundColor") == after


def test_demo_buttons(page, url):
    page.goto(url + "/demo")
    shown = page.locator(".found rect.box")
    for weather in ("fog", "rain", "sand", "snow"):
        page.locator(f'#weather button[data-value="{weather}"]').click()
        assert page.locator("#photos button").count() == 3
        for i in range(3):
            page.locator("#photos button").nth(i).click()
            expect(shown).to_have_count(0)
            for model in MODELS:
                page.locator(f'#steps button[data-value="{model}"]').click()
                name = page.locator('#photos [aria-pressed="true"]').get_attribute("data-value")
                p = next(q for q in json.loads((HERE / "demo_data/demo.json").read_text(encoding="utf-8"))["photos"] if q["file"] == name)
                expect(shown).to_have_count(sum(d["score"] >= 0.25 for d in p["results"][model]["detections"]))
    page.locator("#truth").click()
    assert page.locator(".truth rect.box").count() == len(p["truth"])
    page.locator("#truth").click()
    assert page.locator(".truth rect.box").count() == 0


def test_demo_run_previous_next_and_keys(page, url):
    page.goto(url + "/demo")
    step = page.locator('#steps [aria-pressed="true"]')
    page.locator("#run").click()
    for name in ("Baseline", "AdaFreq", "Static Haar"):
        expect(step).to_have_text(name, timeout=6000)
    expect(page.locator("#run")).to_have_text("Run")
    assert page.locator("#next").is_disabled()
    page.locator("#back").click()
    expect(step).to_have_text("AdaFreq")
    page.locator("#next").click()
    expect(step).to_have_text("Static Haar")
    for key, name in (("ArrowLeft", "AdaFreq"), ("ArrowLeft", "Baseline"), ("ArrowLeft", "Photo"), ("ArrowLeft", "Photo"), ("ArrowRight", "Baseline")):
        page.keyboard.press(key)
        expect(step).to_have_text(name)
    page.locator("#run").click()
    page.locator("#run").click()  # pause
    expect(page.locator("#run")).to_have_text("Run")


def test_demo_full_screen(page, url, shots):
    page.goto(url + "/demo")
    page.locator("#full").click()
    page.wait_for_function("document.fullscreenElement !== null")
    page.keyboard.press("ArrowRight")
    page.screenshot(path=str(shots / "demo-fullscreen.png"))
    page.locator("#full").click()
    page.wait_for_function("document.fullscreenElement === null")
    page.keyboard.press("f")
    page.wait_for_function("document.fullscreenElement !== null")


def test_demo_run_live(page, url):
    page.goto(url + "/demo")
    page.locator("#live").click()
    expect(page.locator("#origin")).to_contain_text("Live run", timeout=RUN)
    assert page.locator(".found rect.box").count() == sum(d["score"] >= 0.25 for d in photo()["results"]["baseline"]["detections"])


def test_app_without_models_demo_or_dataset(page, bare_url):
    page.allowed = ["503"]
    page.goto(bare_url + "/demo")
    expect(page.locator("#missing")).to_be_visible()
    page.goto(bare_url + "/data")
    expect(page.locator("#nodata")).to_be_visible()
    page.goto(bare_url + "/real")
    expect(page.locator("#noweights")).to_be_visible()
    from .test_app import png
    page.set_input_files("#file", {"name": "a.png", "mimeType": "image/png", "buffer": png((300, 200))})
    page.locator("#run").click()
    expect(page.locator("#problem")).to_contain_text("No model file")
    page.goto(bare_url + "/results")
    expect(page.locator("#table tbody tr")).to_have_count(3)


def test_real_slider_classes_and_labels(page, url):
    calls = []
    page.on("request", lambda r: calls.append(r.url) if "/api/detect" in r.url else None)
    sample(page, url)
    run(page)
    assert len(calls) == 3
    p = photo()
    count = lambda model: page.locator(f'article[data-model="{model}"] .found rect.box')
    for least in (0.05, 0.25, 0.6, 0.95):
        page.locator("#score").fill(str(least))
        for m in MODELS:
            expect(count(m)).to_have_count(sum(d["score"] >= least for d in p["results"][m]["detections"]))
            expect(page.locator(f'article[data-model="{m}"] .finds li')).to_have_count(sum(d["score"] >= least for d in p["results"][m]["detections"]))
    page.locator("#score").fill("0.25")
    for b in page.locator("#classes button").all():
        b.click()
        assert not pressed(b)
    for m in MODELS:
        expect(count(m)).to_have_count(0)
    page.locator('#classes button[data-value="car"]').click()
    for m in MODELS:
        expect(count(m)).to_have_count(sum(d["score"] >= 0.25 and d["name"] == "car" for d in p["results"][m]["detections"]))
    page.locator("#truth").click()
    expect(page.locator('article[data-model="baseline"] .truth rect.box')).to_have_count(sum(d["name"] == "car" for d in p["truth"]))
    assert len(calls) == 3, "filtering must not run the models again"


def test_real_highlight_compare_and_wavegate(page, url, shots):
    sample(page, url)
    run(page)
    card = page.locator('article[data-model="baseline"]')
    card.locator(".finds button").first.hover()
    expect(card.locator(".found .hot")).to_have_count(1)
    page.locator("#left").select_option("static_haar")
    page.locator("#right").select_option("baseline")
    expect(page.locator("#wipe .first img")).to_have_attribute("alt", "Static Haar boxes")
    page.locator("#split").fill("20")
    assert "20%" in page.locator("#wipe .second").get_attribute("style")
    page.locator("#rungate").click()
    expect(page.locator("#gateout img")).to_have_count(3, timeout=RUN)
    expect(page.locator("#gateout")).to_contain_text("0.0445")  # the trained gamma of seed 42
    page.screenshot(path=str(shots / "real-after-run.png"), full_page=True)


def test_real_seeds_upload_drop_and_bad_files(page, url):
    page.goto(url + "/real")
    assert page.locator("#run").is_disabled()
    page.set_input_files("#file", str(HERE / "demo_data/images" / photo()["file"]))
    for seed in (43, 44, 42):
        page.locator(f'#seeds button[data-value="{seed}"]').click()
        run(page)
        expect(page.locator('article[data-model="adafreq"] .text')).to_contain_text(f"seed {seed}")
    page.set_input_files("#file", {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"hello"})
    expect(page.locator("#problem")).to_contain_text("JPG, PNG")
    assert page.locator("#run").is_disabled()
    page.set_input_files("#file", {"name": "big.jpg", "mimeType": "image/jpeg", "buffer": b"0" * (16 * 1024 * 1024)})
    expect(page.locator("#problem")).to_contain_text("15 MB")
    page.allowed = ["400"]
    page.set_input_files("#file", {"name": "broken.jpg", "mimeType": "image/jpeg", "buffer": b"hello"})
    page.locator("#run").click()
    expect(page.locator("#problem")).to_contain_text("could not be opened")
    page.evaluate("""async () => {
      const c = Object.assign(document.createElement('canvas'), { width: 320, height: 200 });
      const blob = await new Promise((r) => c.toBlob(r));
      const t = new DataTransfer(); t.items.add(new File([blob], 'dropped.png', { type: 'image/png' }));
      document.getElementById('drop').dispatchEvent(new DragEvent('drop', { dataTransfer: t, bubbles: true, cancelable: true }));
    }""")
    expect(page.locator("#problem")).to_have_text("")
    run(page)
    expect(page.locator('article[data-model="baseline"] .count')).to_have_text("Finds nothing.")


def test_new_photo_while_running_drops_the_old_answer(page, url):
    sample(page, url)
    page.route("**/api/detect", lambda r: (page.wait_for_timeout(700), r.continue_()))
    page.locator("#run").click()
    page.locator("#samples button").nth(5).click()
    page.wait_for_timeout(2500)
    assert page.locator(".found rect.box").count() == 0 and page.locator("#run").is_enabled()


def test_data_browser(page, url):
    page.goto(url + "/data")
    truth = page.locator(".found rect.box")
    expect(page.locator("#where")).to_have_text("1 to 24 of 206")
    expect(truth.first).to_be_visible()
    page.locator("#next").click()
    expect(page.locator("#where")).to_have_text("25 to 48 of 206")
    page.locator("#prev").click()
    expect(page.locator("#prev")).to_be_disabled()
    page.locator("#gallery button").nth(3).click()
    expect(page.locator("#name")).to_have_text(page.locator("#gallery button").nth(3).get_attribute("data-value"))
    page.locator("#boxes").click()
    expect(truth).to_have_count(0)
    page.locator("#boxes").click()
    page.locator('#splits button[data-value="train"]').click()
    expect(page.locator("#where")).to_contain_text("of 821")
    page.locator('#splits button[data-value="rtts"]').click()
    expect(page.locator("#where")).to_contain_text("of 4,322")
    page.locator("#class").select_option("3")
    expect(page.locator("#where")).to_contain_text("of 645")
    expect(page.locator("#count")).to_contain_text("motorcycle")
    page.locator("#original").click()
    expect(page.locator("#count")).not_to_contain_text("motorcycle")
    name = page.locator("#name").inner_text()
    page.locator("#open").click()
    page.wait_for_url("**/real?split=rtts**")
    assert name.split(".")[0] in page.url
    run(page)
    page.locator("#truth").click()
    assert page.locator('article[data-model="baseline"] .truth rect.box').count() > 0


def test_results_controls_show_the_file_values(page, url):
    source = list(csv.DictReader(open(result_files.FOLDER / "summary_mean_sd.csv", encoding="utf-8")))
    page.goto(url + "/results")
    for metric in ("mAP50", "mAP50_95"):
        page.locator(f'#metric button[data-value="{metric}"]').click()
        for scoring in ("rtts_corrected_labels", "rtts_original_labels", "rtts_difficult_ignored", "dawn_val"):
            page.locator("#scoring").select_option(scoring)
            for i, m in enumerate(MODELS):
                r = next(x for x in source if (x["scoring"], x["metric"], x["class"], x["model"]) == (scoring, metric, "mean", m))
                cells = page.locator("#table tbody tr").nth(i).locator("td").all_inner_texts()
                assert cells == [f"{float(r[k]):.2f}" for k in ("seed42", "seed43", "seed44", "mean", "sd")]
            assert page.locator("#classes tbody tr").count() == (4 if scoring == "rtts_original_labels" else 5)
    for seed in (43, 44, 42):
        page.locator(f'#seed button[data-value="{seed}"]').click()
        assert page.locator("#curves path.line").count() == 3
    page.locator("summary").click()
    assert page.locator("#runs tbody tr").count() == 9
    page.locator("#plot circle").first.hover()
    expect(page.locator("#tip")).to_contain_text("seed 42")
    page.locator("#curves .hit").hover()
    expect(page.locator("#tip")).to_contain_text("epoch")


def test_questions_open(page, url):
    page.goto(url + "/questions")
    for d in page.locator("details").all():
        if d.get_attribute("open") is None:
            d.locator("summary").click()
        expect(d.locator("p").first).to_be_visible()


def test_keyboard_reaches_the_controls(page, url):
    page.goto(url + "/demo")
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.className") == "skip"
    seen = set()
    for _ in range(45):
        page.keyboard.press("Tab")
        seen.add(page.evaluate("document.activeElement.id || document.activeElement.dataset.value || document.activeElement.textContent"))
    assert {"theme", "fog", "baseline", "run", "next", "truth", "live", "full"} <= seen


def test_behind_the_scenes_live(page, url, shots):
    asked = []
    page.on("request", lambda r: asked.append(r.url) if r.url.endswith("/api/gpu") else None)
    sample(page, url)
    page.wait_for_timeout(1500)
    assert not asked, "the GPU must not be read while the panel is closed"
    page.locator("#behind summary").click()
    expect(page.locator("#gpu svg")).to_be_visible(timeout=15000)
    for model in MODELS:
        page.locator("#which").select_option(model)
        page.locator("#runbehind").click()
        expect(page.locator("#behindout pre")).to_contain_text(MODELS[model], timeout=RUN)
        steps = page.locator("#behindout .step")
        assert steps.count() == (7 if model == "baseline" else 8)
        for s in steps.all():
            s.click()
            assert pressed(s)
        expect(page.locator("#behindout .frame .found rect.box").first).to_be_visible()
    rows, chosen = page.locator("#behindout tbody tr"), page.locator("#behindout .group button")
    total = rows.count()
    chosen.filter(has_text="Kept").click()
    kept = rows.count()
    chosen.filter(has_text="Dropped").click()
    assert rows.count() + kept == total and kept > 0
    rows.first.hover()
    expect(page.locator("#behindout .two .hot")).to_have_count(1)
    page.locator("#behindout .play").click()
    expect(steps.last).to_have_attribute("aria-pressed", "true", timeout=20000)
    with page.expect_download() as d:
        page.locator("#behindout .json").click()
    record = json.loads(open(d.value.path(), encoding="utf-8").read())
    assert record["counts"]["candidates"] == total and "maps" not in record
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    page.locator("#behindout .copy").click()
    expect(page.locator("#behindout [role=status]")).to_have_text("Copied.")
    assert json.loads(page.evaluate("navigator.clipboard.readText()")) == record
    page.screenshot(path=str(shots / "real-behind.png"), full_page=True)
    page.locator("#behind summary").click()
    page.wait_for_timeout(500)
    count = len(asked)
    page.wait_for_timeout(2500)
    assert len(asked) == count


def test_keep_running_for_ten_seconds(page, url, shots):
    sample(page, url)
    page.locator("#behind summary").click()
    page.locator("#work").click()
    expect(page.locator("#workout")).to_contain_text("times in 10 seconds", timeout=60000)
    page.locator("#behind").screenshot(path=str(shots / "real-gpu.png"))


def test_behind_the_scenes_in_the_demo(page, url):
    page.goto(url + "/demo")
    page.locator("#behind summary").click()
    for model in MODELS:
        page.locator(f'#which button[data-value="{model}"]').click()
        expect(page.locator("#behindout pre")).to_contain_text(MODELS[model])
    page.locator("#photos button").nth(1).click()
    expect(page.locator("#behindout .stage img").first).to_have_attribute("src", page.locator("#photos img").nth(1).get_attribute("src"))


def test_several_photos_pictures_and_csv(page, url, shots):
    files = sorted((HERE / "demo_data/images").iterdir())[:3]
    page.goto(url + "/real")
    page.set_input_files("#file", [str(f) for f in files])
    assert page.locator("#mine button").count() == 3
    page.locator("#runall").click()
    expect(page.locator("#state")).to_have_text("Done. 3 of 3 photos finished.", timeout=RUN)
    with page.expect_download() as d:
        page.locator("#csv").click()
    rows = list(csv.DictReader(open(d.value.path(), encoding="utf-8", newline="")))
    saved = {p["file"]: p for p in json.loads((HERE / "demo_data/demo.json").read_text(encoding="utf-8"))["photos"]}
    want = [(f.name, m, x["name"], x["score"]) for f in files for m in MODELS for x in saved[f.name]["results"][m]["detections"] if x["score"] >= 0.25]
    assert [(r["photo"], r["model"], r["class"], float(r["score"])) for r in rows] == want
    page.locator("#mine button").first.click()  # results are remembered
    expect(page.locator('article[data-model="adafreq"] .count')).to_be_visible()
    with page.expect_download() as d:
        page.locator('article[data-model="adafreq"] .picture').click()
    assert d.value.suggested_filename == f"{files[0].stem}-adafreq-seed42.png"
    from PIL import Image
    assert Image.open(d.value.path()).size == Image.open(files[0]).size
    d.value.save_as(shots / "saved-picture.png")


def test_training_replay(page, url, shots):
    page.goto(url + "/results")
    now = page.locator("#now")
    for run in page.locator("#which option").all():
        name = run.get_attribute("value")
        page.locator("#which").select_option(name)
        rows = list(csv.DictReader(open(result_files.FOLDER / "training_runs" / name / "results.csv", encoding="utf-8")))
        expect(now).to_contain_text(f"Epoch {len(rows)} of {len(rows)}")
        page.locator("#epoch").fill("10")
        expect(now).to_contain_text(f"mAP50 {100 * float(rows[9]['metrics/mAP50(B)']):.2f},")
    page.locator("#which").select_option("adafreq_100ep_seed42")
    expect(page.locator("#replaygpu")).to_contain_text("was not logged")
    page.locator("#which").select_option("baseline_100ep_seed43")
    page.locator("#epoch").fill("3")
    expect(now).to_contain_text("no GPU reading")
    page.locator("#which").select_option("adafreq_100ep_seed44")
    page.locator("#replay").screenshot(path=str(shots / "results-replay.png"))
    page.locator("#play").click()
    page.wait_for_timeout(700)
    page.locator("#play").click()  # pause
    held = now.inner_text()
    page.wait_for_timeout(500)
    assert now.inner_text() == held and "Epoch 100 of" not in held
    page.locator("#play").click()
    expect(now).to_contain_text("Epoch 100 of 100", timeout=20000)
    expect(page.locator("#play")).to_have_text("Play")
