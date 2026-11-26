'use strict';

/** Convert backend stage names into concise progress labels. */
function stageLabel(event) {
    const names = {input_block: 'Reading article', block_headings: 'Organizing sections',
        heading_generation: 'Formatting headings', source_parsing: 'Reading sentences',
        selection: 'Selecting facts', filter: 'Filtering sentence', filter_check: 'Checking filtered text',
        ambiguity: 'Checking references', clarify: 'Clarifying sentence', clarify_check: 'Checking clarification',
        generate: 'Writing claims', claim_check: 'Checking claim', coverage: 'Checking coverage', run: 'Run'};
    const sentence = event.data?.sentence_index;
    return (names[event.stage] || event.stage.replaceAll('_', ' '))
        + (Number.isInteger(sentence) ? ` · sentence ${sentence + 1}` : '')
        + (event.status === 'retrying' ? ' · retrying' : '');
}

function claimSummary(result) {
    const sentences = result.sentences || [];
    return {claims: (result.claims || []).length, sentences: sentences.length,
        review: sentences.filter(s => ['validation_failed', 'unresolved_ambiguity'].includes(s.status))};
}

/** Own one stream and status poller; stale callbacks cannot update a newer run. */
class RunSession {
    constructor({fetchRun, openStream, onEvent, onFinish, onError, schedule = (fn, ms) => setInterval(fn, ms), unschedule = id => clearInterval(id)}) {
        Object.assign(this, {fetchRun, openStream, onEvent, onFinish, onError, schedule, unschedule});
        this.version = 0;
    }
    close() {
        this.version++;
        this.stream?.close();
        this.stream = null;
        if (this.poller != null) this.unschedule(this.poller);
        this.poller = null;
    }
    watch(run) {
        this.close();
        const version = this.version;
        let polling = false;
        const seen = new Set();
        const finish = current => {
            if (version !== this.version) return;
            if (!['completed', 'failed', 'cancelled'].includes(current.status)) return;
            this.close();
            this.onFinish(current);
        };
        this.poll = async () => {
            if (polling || version !== this.version) return;
            polling = true;
            try {
                const current = await this.fetchRun(run.id);
                if (version !== this.version) return;
                finish(current);
            } catch (error) {
                if (version === this.version) this.onError(error);
            } finally { polling = false; }
        };
        if (['completed', 'failed', 'cancelled'].includes(run.status)) { finish(run); return; }
        this.stream = this.openStream(run.id);
        this.stream.onmessage = message => {
            if (version !== this.version) return;
            try {
                const event = JSON.parse(message.data);
                if (!seen.has(event.sequence)) {
                    seen.add(event.sequence);
                    this.onEvent(event);
                }
                if (event.stage === 'run' && ['completed', 'failed', 'cancelled'].includes(event.status)) void this.poll();
            } catch (error) { this.onError(error); }
        };
        this.stream.onerror = () => { if (version === this.version) void this.poll(); };
        this.poller = this.schedule(() => void this.poll(), 1500);
        void this.poll();
    }
}
