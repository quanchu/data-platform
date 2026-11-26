'use strict';
const $ = id => document.getElementById(id);
let task = 'segmentation', busy = false, loading = false, currentRun = null;
let sourceName = 'article.md', examples = [], eventCount = 0, previewVersion = 0;
let started = 0, clock = null;

async function api(path, options = {}) {
    const response = await fetch(path, options);
    const body = await response.json();
    if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail || body));
    return body;
}
function post(path, body = {}) {
    return api(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
}
function error(message = '') { $('error').textContent = message; $('error').hidden = !message; }
function node(tag, text, className) {
    const element = document.createElement(tag);
    if (text != null) element.textContent = text;
    if (className) element.className = className;
    return element;
}
function controls() {
    const locked = busy || loading;
    for (const id of ['source', 'documents', 'refresh', 'open-file', 'file', 'load-example', 'segment-tab', 'claimify-tab', 'generation-model', 'decision-model', 'concurrency', 'question']) $(id).disabled = locked;
    $('run').disabled = locked || !$('source').value.trim();
    $('cancel').hidden = !busy;
    $('cancel').disabled = !currentRun || currentRun.status === 'cancelling';
    for (const id of ['download', 'save', 'use-result']) $(id).disabled = locked;
}
function clearResult() {
    previewVersion++;
    currentRun = null;
    $('preview').srcdoc = '';
    for (const id of ['preview', 'markdown', 'claims', 'result-actions', 'result-views', 'json-details']) $(id).hidden = true;
    $('claims').replaceChildren();
    $('empty').hidden = false;
    $('save-status').textContent = '';
    $('elapsed').textContent = '';
    $('events').replaceChildren();
    $('activity-count').textContent = '';
    eventCount = 0;
    history.replaceState(null, '', location.pathname);
}
function selectTask(next, reset = true) {
    if (busy || loading) return;
    task = next;
    if (reset) clearResult();
    error();
    const claims = task === 'claimify';
    $('segment-tab').classList.toggle('active', !claims);
    $('claimify-tab').classList.toggle('active', claims);
    $('segment-tab').setAttribute('aria-pressed', String(!claims));
    $('claimify-tab').setAttribute('aria-pressed', String(claims));
    $('result-title').textContent = claims ? 'Extracted claims' : 'Segmented article';
    $('run').textContent = claims ? 'Extract claims →' : 'Segment article →';
    $('empty').querySelector('h3').textContent = claims ? 'Facts, one claim at a time.' : 'A little structure goes a long way.';
    $('empty').querySelector('p').textContent = claims ? 'Use a document with one H1 title and H2 section headings. Claims and sentences needing review will appear here.' : 'Sections and headings will appear here. Your article’s wording stays intact.';
    $('task-description').textContent = claims ? 'Jev checks each sentence; the generation model writes standalone claims.' : 'One LLM pass for boundaries and headings, including plain source labels.';
    document.querySelectorAll('[data-claimify]').forEach(el => { el.hidden = !claims; });
    $('status').textContent = claims ? 'Review the source, then extract claims.' : 'Choose an article or paste your own.';
    controls();
}
function setSource(source, name) {
    clearResult();
    $('source').value = source;
    sourceName = name || 'article.md';
    $('source-name').textContent = sourceName;
    $('source-count').textContent = `${Array.from(source).length.toLocaleString()} characters`;
    controls();
}
async function loadDocument() {
    const value = $('documents').value;
    if (!value || busy || loading) return;
    loading = true; controls(); error();
    try {
        const item = value.startsWith('example:') ? examples[Number(value.slice(8))]
            : await api('/api/documents/content?path=' + encodeURIComponent(value.slice(5)));
        setSource(item.source, item.name);
    } catch (e) { error(e.message); }
    finally { loading = false; controls(); }
}
async function refreshDocuments() {
    const previous = $('documents').value;
    const [documents, bundled] = await Promise.all([api('/api/documents'), api('/api/examples')]);
    examples = bundled;
    $('documents').replaceChildren(new Option('Choose an article…', ''));
    for (const item of documents) $('documents').append(new Option(item.name || item.path, 'data:' + (item.path || item.name)));
    const group = node('optgroup'); group.label = 'Examples';
    examples.forEach((item, i) => group.append(new Option(item.name, `example:${i}`)));
    $('documents').append(group);
    if ([...$('documents').options].some(o => o.value === previous)) $('documents').value = previous;
}
function appendEvent(event) {
    eventCount++;
    $('activity-count').textContent = `· ${eventCount} events`;
    const item = node('li', stageLabel(event) + ' — ' + event.status);
    $('events').append(item);
    if ($('events').children.length > 100) $('events').firstChild.remove();
    if (event.stage !== 'run') $('status').textContent = stageLabel(event);
}
function stopClock() { clearInterval(clock); clock = null; }
function startClock() {
    stopClock(); started = performance.now();
    const tick = () => { $('elapsed').textContent = `${Math.floor((performance.now() - started) / 1000)}s`; };
    tick(); clock = setInterval(tick, 1000);
}
async function showResult(run) {
    const version = ++previewVersion;
    const result = run.result;
    $('empty').hidden = true;
    $('result-actions').hidden = false;
    $('json-details').hidden = false;
    $('result-json').textContent = JSON.stringify(result, null, 2);
    $('use-result').hidden = run.task !== 'segmentation';
    if (run.task === 'segmentation') {
        $('markdown').textContent = result.markdown;
        $('result-views').hidden = false;
        showMarkdown(true);
        try {
            const preview = await post('/api/preview', {task: 'segmentation', source: result.markdown});
            if (version !== previewVersion) return;
            $('preview').srcdoc = preview.html;
            showMarkdown(false);
        } catch (e) { if (version === previewVersion) error('Preview unavailable. Markdown is shown. ' + e.message); }
    } else {
        $('claims').hidden = false;
        const summary = claimSummary(result);
        $('claims').replaceChildren(node('p', `${summary.claims} claim${summary.claims === 1 ? "" : "s"} · ${summary.sentences} sentence${summary.sentences === 1 ? "" : "s"} · ${summary.review.length} need review`, 'claims-summary'));
        for (const [index, claim] of (result.claims || []).entries()) {
            const row = node('div', null, 'claim');
            const content = node('div'); content.append(node('p', claim.text));
            const label = result.document?.sections?.find(s => s.index === claim.section_index)?.subtitle;
            content.append(node('small', label || `Sentence ${claim.sentence_index + 1}`));
            row.append(node('span', String(index + 1).padStart(2, '0'), 'claim-number'), content);
            $('claims').append(row);
        }
        if (!summary.claims) $('claims').append(node('p', 'No claims were extracted. Review the sentence outcomes below or the complete result JSON.', 'muted'));
        for (const sentence of summary.review) {
            const detail = node('details', null, 'sentence-review');
            detail.append(node('summary', `Sentence ${sentence.index + 1} · ${sentence.status.replaceAll('_', ' ')}`), node('p', sentence.text));
            detail.append(node('pre', JSON.stringify(sentence.stages, null, 2)));
            $('claims').append(detail);
        }
    }
}
function showMarkdown(raw) {
    $('markdown').hidden = !raw;
    $('preview').hidden = raw;
    $('markdown-view').setAttribute('aria-pressed', String(raw));
    $('preview-view').setAttribute('aria-pressed', String(!raw));
    $('markdown-view').classList.toggle('active', raw);
    $('preview-view').classList.toggle('active', !raw);
}
function finish(run) {
    currentRun = run; busy = false; stopClock(); controls();
    $('status').textContent = run.status === 'completed' ? 'Done. Review your result.' : run.status === 'cancelled' ? 'Stopped. Your source is unchanged.' : 'The run failed. You can retry.';
    if (run.status === 'completed') { error(); void showResult(run); }
    else if (run.error) error(run.error);
}
const session = new RunSession({fetchRun: id => api('/api/runs/' + id), openStream: id => new EventSource('/api/runs/' + id + '/events'), onEvent: appendEvent, onFinish: finish,
    onError: e => error('Connection interrupted. Checking run status… ' + e.message)});
async function runTask() {
    if (busy || loading || !$('source').value.trim()) return;
    clearResult(); error(); busy = true; controls(); startClock();
    $('status').textContent = 'Starting…';
    try {
        currentRun = await post('/api/runs', {task, source: $('source').value, source_name: sourceName,
            method: 'llm', generation_model: $('generation-model').value,
            decision_model: $('decision-model').value, max_concurrency: Number($('concurrency').value),
            question: $('question').value || null});
        history.replaceState(null, '', '?run=' + encodeURIComponent(currentRun.id));
        controls(); session.watch(currentRun);
    } catch (e) { busy = false; stopClock(); controls(); error(e.message); $('status').textContent = 'Could not start. Check your input and settings.'; }
}
$('run').onclick = runTask;
$('cancel').onclick = async () => {
    if (!currentRun || !busy) return;
    const run = currentRun;
    run.status = 'cancelling'; controls(); $('status').textContent = 'Stopping…';
    try { await post('/api/runs/' + run.id + '/cancel'); }
    catch (e) { if (currentRun === run && busy) { run.status = 'running'; controls(); error(e.message); } }
};
$('segment-tab').onclick = () => selectTask('segmentation');
$('claimify-tab').onclick = () => selectTask('claimify');
$('source').oninput = () => { clearResult(); $('source-count').textContent = `${Array.from($('source').value).length.toLocaleString()} characters`; controls(); };
$('documents').onchange = loadDocument;
$('refresh').onclick = async () => { loading = true; controls(); try { await refreshDocuments(); } catch (e) { error(e.message); } finally { loading = false; controls(); } };
$('open-file').onclick = () => $('file').click();
$('file').onchange = async () => {
    const file = $('file').files[0]; if (!file) return;
    loading = true; controls();
    try { if (file.size > 1000000) throw new Error('Choose a file under 1 MB.'); setSource(await file.text(), file.name); }
    catch (e) { error(e.message); }
    finally { loading = false; $('file').value = ''; controls(); }
};
$('load-example').onclick = () => {
    const index = examples.findIndex(e => e.name === 'claims-demo.md');
    if (examples.length) { $('documents').value = `example:${Math.max(index, 0)}`; void loadDocument(); }
};
$('use-result').onclick = () => {
    if (busy || !currentRun?.result?.markdown) return;
    const markdown = currentRun.result.markdown;
    const name = sourceName.replace(/\.(md|txt)$/i, '') + '-segmented.md';
    selectTask('claimify'); setSource(markdown, name); $('source').focus();
};
$('preview-view').onclick = () => showMarkdown(false);
$('markdown-view').onclick = () => showMarkdown(true);
$('download').onclick = () => {
    if (!currentRun?.result) return;
    const markdown = currentRun.task === 'segmentation';
    const data = markdown ? currentRun.result.markdown : JSON.stringify(currentRun.result, null, 2);
    const url = URL.createObjectURL(new Blob([data], {type: markdown ? 'text/markdown' : 'application/json'}));
    const link = node('a'); link.href = url; link.download = markdown ? 'segmented.md' : 'claims.json'; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$('save').onclick = async () => {
    if (!currentRun?.result) return;
    const run = currentRun;
    $('save').disabled = true;
    try {
        const saved = await post('/api/runs/' + run.id + '/save', {directory: $('save-directory').value || null});
        if (currentRun === run) $('save-status').textContent = 'Saved: ' + saved.files.join(', ');
    } catch (e) { if (currentRun === run) error(e.message); }
    finally { controls(); }
};
window.addEventListener('beforeunload', () => { session.close(); stopClock(); });
(async function initialize() {
    const runId = new URLSearchParams(location.search).get('run');
    selectTask('segmentation', false); loading = true; controls();
    try {
        const [capabilities] = await Promise.all([api('/api/capabilities'), refreshDocuments()]);
        $('readiness').textContent = Object.entries(capabilities.providers).map(([name, ready]) => `${name.replace('_API_KEY', '')}: ${ready ? 'ready' : 'not configured'}`).join(' · ');
        $('save-directory').placeholder = capabilities.result_root;
        if (runId) {
            const run = await api('/api/runs/' + encodeURIComponent(runId));
            if (!['segmentation', 'claimify'].includes(run.task)) throw new Error('This simplified workspace supports segmentation and Claimify runs.');
            loading = false; selectTask(run.task, false);
            $('source').value = run.source; sourceName = run.source_name;
            $('source-name').textContent = sourceName;
            $('source-count').textContent = `${Array.from(run.source).length.toLocaleString()} characters`;
            currentRun = run; busy = !['completed', 'failed', 'cancelled'].includes(run.status);
            if (busy) startClock();
            session.watch(run);
        }
    } catch (e) { error(e.message); $('readiness').textContent = 'Connection needs attention'; }
    finally { loading = false; controls(); }
})();
