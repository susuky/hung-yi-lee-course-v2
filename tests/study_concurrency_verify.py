"""Deterministic concurrent DOM input and immediate durable-state review."""
import json,time
import study_ui_verify as t
from playwright.sync_api import sync_playwright
def arm(p, value, at):
    p.evaluate("""({value,at}) => {
      window.__reviewInputAt=null;
      setTimeout(()=>{const el=document.getElementById('lesson-note');el.value=value;el.dispatchEvent(new Event('input',{bubbles:true}));window.__reviewInputAt=Date.now()},Math.max(0,at-Date.now()));
    }""",dict(value=value,at=at))
def traces(p):
    p.evaluate("""()=>{window.__reviewStorage=[];addEventListener('storage',e=>{if(e.key==='hylee-study-notes-v1'){const s=JSON.parse(e.newValue||'{}');window.__reviewStorage.push({at:Date.now(),note:s.notes?.['ml-problem'],conflicts:s.noteConflicts?.length||0})}})}""")
def run():
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=str(t.BROWSER),headless=True)
        ctx=t.context(browser);a=ctx.new_page();b=ctx.new_page()
        t.lesson(a);a.locator('#lesson-note').fill('共同基底');a.wait_for_timeout(500);t.lesson(b)
        a.locator('#lesson-note').focus();b.locator('#lesson-note').focus();traces(a);traces(b)
        at=int(time.time()*1000)+700
        arm(a,'同時輸入 A',at);arm(b,'同時輸入 B',at);a.wait_for_timeout(1500)
        a_at=a.evaluate('window.__reviewInputAt');b_at=b.evaluate('window.__reviewInputAt')
        data=t.state(a);conflicts=data.get('noteConflicts',[])
        variants={data.get('notes',{}).get('ml-problem')}
        for c in conflicts:variants.update([c.get('local'),c.get('incoming')])
        t.record('simultaneous-input-time',a_at is not None and b_at is not None and abs(a_at-b_at)<50,a_at=a_at,b_at=b_at,delta_ms=abs(a_at-b_at))
        t.record('simultaneous-conflict-durable-before-navigation',bool(conflicts) and {'同時輸入 A','同時輸入 B'}.issubset(variants),state=data.get('notes'),conflicts=conflicts,traces_a=a.evaluate('window.__reviewStorage'),traces_b=b.evaluate('window.__reviewStorage'))
        a.reload();a.locator('#lesson-note').wait_for()
        t.record('simultaneous-conflict-survives-reload',bool(t.state(a).get('noteConflicts')),conflicts=t.state(a).get('noteConflicts',[]))
        t.go(a,'#/notes')
        if a.locator('[data-choice="both"]').count():
            a.locator('[data-choice="both"]').first.click();a.wait_for_timeout(400)
            b.locator('[data-bookmark]').first.click();b.wait_for_timeout(400)
            merged=t.state(a)
            t.record('simultaneous-resolution-stays-resolved',not merged.get('noteConflicts') and all(x in merged['notes']['ml-problem'] for x in ['同時輸入 A','同時輸入 B']),conflicts=merged.get('noteConflicts'),note=merged.get('notes',{}).get('ml-problem'))
            t.snap(a,'final-concurrent-notes')
        ctx.close()
        ctx=t.context(browser);a=ctx.new_page();b=ctx.new_page()
        t.lesson(a);a.locator('#lesson-note').fill('baseline');a.wait_for_timeout(500);t.lesson(b)
        at=int(time.time()*1000)+700
        arm(a,'只有 A 修改筆記',at)
        b.evaluate("""(at)=>setTimeout(()=>{document.querySelector('[data-bookmark]').click();window.__reviewBookmarkAt=Date.now()},Math.max(0,at-Date.now()))""",at)
        a.wait_for_timeout(1500)
        data=t.state(a)
        t.record('concurrent-note-and-bookmark-clean-merge',data.get('notes',{}).get('ml-problem')=='只有 A 修改筆記' and not data.get('noteConflicts') and any(x.get('active') for x in data.get('bookmarks',{}).values()),conflicts=data.get('noteConflicts'),note=data.get('notes',{}).get('ml-problem'),input_at=a.evaluate('window.__reviewInputAt'),bookmark_at=b.evaluate('window.__reviewBookmarkAt'))
        ctx.close();browser.close()
    path=t.ART/'results-concurrency-deterministic.json';path.write_text(json.dumps(t.RESULTS,ensure_ascii=False,indent=2),encoding='utf8');print('RESULT_FILE '+str(path),flush=True)
if __name__=='__main__':run()

# Acceptance failures return a nonzero exit status.
if __name__ == "__main__":
    raise SystemExit(0 if all(row.get("passed") is True for row in t.RESULTS) else 1)
