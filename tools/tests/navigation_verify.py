"""Offline navigation regression for ten core routes and separate extension reading."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import tempfile
from urllib.parse import quote

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / ".qa" / "deps"))
from playwright.sync_api import sync_playwright, expect

URL = (ROOT / "index.html").as_uri()
OUT = Path(tempfile.mkdtemp(prefix="hylee-navigation-test-"))
# This is the curriculum contract: do not derive expectations from app route definitions.
EXPECTED = {'foundations': ['ml-problem',
                 'neural-network-modeling',
                 'training-diagnosis',
                 'gradient-optimization',
                 'backpropagation',
                 'adaptive-optimizers',
                 'generalization-validation',
                 'regularization-dropout',
                 'pytorch-training-loop',
                 'cnn',
                 'attention-basics'],
 'linear-algebra': ['vectors-matrices-products-2016',
                    'span-linear-combinations-2016',
                    'solving-linear-equations-2016',
                    'basis-dimension-2016',
                    'matrix-inverse-2016',
                    'orthogonal-projection',
                    'eigenvalues',
                    'diagonalization',
                    'pca',
                    'svd-low-rank'],
 'local-llm': ['genai-principles-2025',
               'llm-pretraining-2024',
               'llm-instruction-tuning-2024',
               'attention-basics',
               'position-encoding',
               'transformer-generation',
               'kv-cache',
               'flash-attention',
               'long-context',
               'linear-attention-mamba',
               'reasoning-scaling',
               'compression'],
 'train-small-model': ['training-diagnosis',
                       'generalization-validation',
                       'pytorch-training-loop',
                       'adaptive-optimizers',
                       'normalization',
                       'regularization-dropout',
                       'training-transformer-workshop',
                       'pretrain-alignment',
                       'finetuning-workshop',
                       'finetuning-forgetting',
                       'compression',
                       'multi-gpu-training'],
 'coding-agent': ['agent-tool-loop',
                  'agent-principles-2024',
                  'context-selection',
                  'rag-workshop',
                  'context-memory',
                  'agent-runtime',
                  'harness-feedback',
                  'agent-planning-2025',
                  'evaluation-agent',
                  'self-correction',
                  'llm-evaluation-pitfalls-2025'],
 'generation': ['cnn',
                'autoencoder-2016',
                'vae',
                'gan',
                'gan-wasserstein',
                'diffusion-basics',
                'diffusion-objective',
                'diffusion-posterior',
                'diffusion-sampling',
                'flow-matching',
                'diffusion-image-generation-workshop'],
 'speech': ['asr-overview-2020',
            'rnn',
            'seq2seq-rnn-attention-2017',
            'hmm-foundations-ocw2016',
            'asr-hmm-2020',
            'asr-listen-attend-spell-2020',
            'asr-ctc-transducers-2020',
            'speech-representation',
            'speech-model-evolution',
            'speech-generation',
            'speech-generation-workshop'],
 'reinforcement': ['reinforcement-basics',
                   'policy-gradient-supplement-2018',
                   'q-learning-dqn-2018',
                   'q-learning-continuous-actions-2018',
                   'actor-critic',
                   'reinforcement-learning-workshop',
                   'imitation-learning',
                   'sparse-reward-shaping'],
 'circuits': ['circuit-variables-laws-2014',
              'circuit-node-analysis-2014',
              'circuit-mesh-analysis-2014',
              'circuit-superposition-2014',
              'circuit-controlled-sources-2014',
              'circuit-controlled-analysis-2014',
              'circuit-equivalence-2014',
              'circuit-thevenin-norton-2014'],
 'research-engineering': ['research-problem-contract',
                          'research-split-stress-tests',
                          'research-uncertainty-and-selection',
                          'agent-research',
                          'research-path-dependence',
                          'research-numerical-stability',
                          'research-roofline-and-serving',
                          'research-calibration-and-routing',
                          'research-capstone']}
RESEARCH_EXTENSIONS = [
    "generalization-validation", "training-diagnosis", "pytorch-training-loop",
    "adaptive-optimizers", "normalization", "domain-adaptation", "multi-gpu-training",
    "kv-cache", "flash-attention", "compression", "evaluation-agent",
    "llm-evaluation-pitfalls-2025", "harness-feedback", "rag-workshop",
]


def link(identifier, route):
    return f"#/lesson/{identifier}?route={route}"


def run():
    report = {"ok": False, "routes": {}, "checks": [], "javascript_errors": []}
    with sync_playwright() as p:
        paths = [Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
                 Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")]
        browser = p.chromium.launch(
            executable_path=str(next(path for path in paths if path.exists())), headless=True)
        context = browser.new_context(
            viewport={"width": 1536, "height": 1024}, reduced_motion="reduce", offline=True)
        page = context.new_page()
        page.set_default_timeout(20000)
        page.on("pageerror", lambda error: report["javascript_errors"].append(str(error)))
        page.goto(URL)
        expect(page.locator("#main h1")).to_have_text("今日學習")
        titles = page.evaluate("Object.fromEntries(window.LESSONS.map(x => [x.id, x.title]))")
        expect(page.locator(".entry-grid")).to_contain_text("694 篇講義")
        page.locator('.entry-grid a[href="#/map"]').click()
        expect(page.locator(".map-card")).to_have_count(10)
        for route, ids in EXPECTED.items():
            card = page.locator(f'.map-card[href="#/route/{route}"]')
            expect(card.locator(".map-card-meta")).to_contain_text(f"{len(ids)} 篇核心")
        report["checks"].append("Homepage opens a map with ten routes and correct core counts")

        def expect_lesson(identifier):
            expect(page.locator(".reader h1")).to_have_text(titles[identifier])

        def expect_pager(ids, index, route):
            previous = page.locator(".lesson-pager a:not(.next)")
            following = page.locator(".lesson-pager a.next")
            if index:
                expect(previous).to_have_attribute("href", link(ids[index-1], route))
            else:
                expect(previous).to_have_count(0)
            if index + 1 < len(ids):
                expect(following).to_have_attribute("href", link(ids[index+1], route))
            else:
                expect(following).to_have_count(0)

        for route, ids in EXPECTED.items():
            page.goto(URL + "#/route/" + route)
            expect(page.locator(".route-start")).to_have_attribute("href", link(ids[0], route))
            actual = page.locator(".route-step .lesson-list > li > a").evaluate_all(
                "(anchors) => anchors.map(a => a.getAttribute('href'))")
            assert actual == [link(identifier, route) for identifier in ids], (route, actual)
            extensions = page.locator(".route-more .lesson-list > li > a").evaluate_all(
                "(anchors) => anchors.map(a => a.getAttribute('href'))")
            assert not set(extensions).intersection(actual), route

            page.locator(".route-start").click()
            expect_lesson(ids[0])
            expect_pager(ids, 0, route)
            expect(page.locator(f'#breadcrumbs a[href="#/route/{route}"]')).to_be_visible()
            expect(page.locator(".reader-end > a")).to_have_attribute("href", "#/route/" + route)

            contents = page.locator(".toc [data-scroll]").first
            section = contents.get_attribute("data-scroll")
            contents.click()
            assert page.evaluate("location.hash") == link(ids[0], route) + "&section=" + section
            page.reload()
            expect_lesson(ids[0])
            expect_pager(ids, 0, route)
            expect(page.locator(f'#breadcrumbs a[href="#/route/{route}"]')).to_be_visible()
            expect(page.locator(f"#section-{section} h2")).to_be_in_viewport()

            # Exercise actual pager clicks as well as direct links.
            page.locator(".lesson-pager a.next").click()
            expect_lesson(ids[1])
            expect_pager(ids, 1, route)
            for index in [len(ids)//2, len(ids)-1]:
                page.goto(URL + link(ids[index], route))
                expect_lesson(ids[index])
                expect_pager(ids, index, route)

            # An extension page navigates only among extensions and keeps its route.
            if extensions:
                page.goto(URL + extensions[0])
                expect_lesson(extensions[0].split("/lesson/")[1].split("?")[0])
                neighbors = page.locator(".lesson-pager a").evaluate_all(
                    "(anchors) => anchors.map(a => a.getAttribute('href'))")
                assert all(url in extensions for url in neighbors), (route, neighbors)
                next_link = page.locator(".lesson-pager a.next")
                if next_link.count():
                    next_url = next_link.get_attribute("href")
                    next_link.click()
                    expect_lesson(next_url.split("/lesson/")[1].split("?")[0])
                    expect(page.locator(".lesson-pager a:not(.next)")).to_have_attribute(
                        "href", extensions[0])
                expect(page.locator(".reader-end > a")).to_have_attribute("href", "#/route/" + route)
            report["routes"][route] = {
                "core_count": len(ids), "extension_count": len(extensions),
                "first_middle_last": True, "section_reload": True, "separate_extensions": True}
            print("PASS route", route, flush=True)
        report["checks"].append("Ten fixed core curricula: exact order, first/middle/last, section reload and extension boundaries")

        route = "research-engineering"
        for index in [0, len(RESEARCH_EXTENSIONS)//2, len(RESEARCH_EXTENSIONS)-1]:
            page.goto(URL + link(RESEARCH_EXTENSIONS[index], route))
            expect_lesson(RESEARCH_EXTENSIONS[index])
            expect_pager(RESEARCH_EXTENSIONS, index, route)
        page.goto(URL + link(RESEARCH_EXTENSIONS[0], route))
        expect_lesson(RESEARCH_EXTENSIONS[0])
        page.locator(".lesson-pager a.next").click()
        expect_lesson(RESEARCH_EXTENSIONS[1])
        page.locator(".lesson-pager a:not(.next)").click()
        expect_lesson(RESEARCH_EXTENSIONS[0])
        page.goto(URL + "#/")
        expect(page.locator(".continue-row a").first).to_have_attribute(
            "href", link(RESEARCH_EXTENSIONS[0], route))
        page.locator(".continue-row a").first.click()
        expect_lesson(RESEARCH_EXTENSIONS[0])
        expect(page.locator(f'#breadcrumbs a[href="#/route/{route}"]')).to_be_visible()
        report["checks"].append("Research extension order, boundary pagers and homepage resume")

        # A route that does not contain this lesson falls back to its normalized subject.
        page.goto(URL + "#/lesson/eigenvalues?route=speech")
        expect_lesson("eigenvalues")
        expected_topic = "#/topic/" + quote("線性代數")
        expect(page.locator(".reader-end > a")).to_have_text("回到主題")
        expect(page.locator(".reader-end > a")).to_have_attribute("href", expected_topic)
        topic_neighbors = page.locator(".lesson-pager a").evaluate_all(
            "(anchors) => anchors.map(a => a.getAttribute('href'))")
        assert all("?route=" not in href for href in topic_neighbors)
        page.locator(".reader-end > a").click()
        expect(page.locator("#main h1")).to_have_text("線性代數")
        expect(page.locator('.lesson-list a[href="#/lesson/eigenvalues"]')).to_be_visible()
        report["checks"].append("Invalid route falls back to the normalized subject and independent topic navigation")

        page.set_viewport_size({"width": 390, "height": 844})
        page.goto(URL + link("context-selection", "coding-agent"))
        expect_lesson("context-selection")
        expect(page.locator('#breadcrumbs a[href="#/route/coding-agent"]')).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2")
        toc = page.locator(".mobile-toc")
        toc.locator("summary").click()
        toc.locator('[data-scroll="exercises"]').click()
        assert page.evaluate("location.hash") == link("context-selection", "coding-agent") + "&section=exercises"
        expect(page.locator("#section-exercises h2")).to_be_in_viewport()
        page.locator("#open-sidebar").click()
        expect(page.locator("#open-sidebar")).to_have_attribute("aria-expanded", "true")
        page.locator('#primary-nav a[href="#/map"]').click()
        expect(page.locator("#main h1")).to_have_text("學習地圖")
        expect(page.locator("#open-sidebar")).to_have_attribute("aria-expanded", "false")
        expect(page.locator(".map-card")).to_have_count(10)
        page.locator('.map-card[href="#/route/research-engineering"]').click()
        page.locator(".route-start").click()
        expect_lesson("research-problem-contract")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2")
        report["checks"].append("390px mobile contents, sidebar, map and route-start navigation")

        # Keep screenshots small and focused on the new route and its reading layout.
        OUT.mkdir(exist_ok=True)
        for width, height, destination, title, filename in [
            (1536, 1024, "#/map", "學習地圖", "ui-map-desktop.png"),
            (390, 844, link("research-problem-contract", "research-engineering"),
             titles["research-problem-contract"], "ui-research-reader-mobile.png"),
        ]:
            clean = browser.new_context(viewport={"width": width, "height": height},
                                        device_scale_factor=1, reduced_motion="reduce", offline=True)
            shot = clean.new_page()
            shot.on("pageerror", lambda error: report["javascript_errors"].append(str(error)))
            shot.goto(URL + destination)
            expect(shot.locator("#main h1")).to_have_text(title, timeout=30000)
            shot.screenshot(path=str(OUT / filename))
            clean.close()
        report["checks"].append("Desktop map and mobile research reader screenshots")
        assert not report["javascript_errors"], report["javascript_errors"]
        context.close()
        browser.close()
    report["ok"] = True
    (OUT / "navigation-verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
