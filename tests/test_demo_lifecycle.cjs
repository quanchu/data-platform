const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const context = vm.createContext({});
vm.runInContext(fs.readFileSync(path.resolve(__dirname, '../src/data_platform/demo/static/presentation.js'), 'utf8') + '\nglobalThis.RunSession = RunSession;', context);
const streams = [], requests = [], completed = [], errors = [], events = [], intervals = new Set();
const session = new context.RunSession({
    fetchRun: id => new Promise((resolve,reject) => requests.push({id,resolve,reject})),
    openStream: id => {const stream={id,close(){this.closed=true;}};streams.push(stream);return stream;},
    onEvent: e => events.push(e), onFinish: run => completed.push(run), onError: e => errors.push(e),
    schedule: fn => {intervals.add(fn);return fn;}, unschedule: fn => intervals.delete(fn)
});
const tick = () => new Promise(resolve=>setImmediate(resolve));
(async () => {
    session.watch({id:'old',status:'running'});
    session.watch({id:'new',status:'running'});
    assert.equal(streams[0].closed,true);
    requests[0].resolve({id:'old',status:'completed'}); await tick();
    assert.equal(completed.length,0,'Stale status cannot complete a newer run');
    streams[0].onmessage({data:JSON.stringify({sequence:0,stage:'run',status:'completed'})});
    assert.equal(events.length,0);
    requests[1].resolve({id:'new',status:'running'}); await tick();
    const event={sequence:1,stage:'selection',status:'completed'};
    streams[1].onmessage({data:JSON.stringify(event)});
    streams[1].onmessage({data:JSON.stringify(event)});
    assert.equal(events.length,1,'Reconnect events are deduplicated');
    streams[1].onerror();
    requests.at(-1).resolve({id:'new',status:'completed',result:{claims:[]}}); await tick();
    assert.equal(completed.length,1,'Polling recovers a missed terminal event');
    assert.equal(intervals.size,0); assert.equal(streams[1].closed,true);
    session.watch({id:'saved',status:'completed',result:{}});
    assert.equal(completed.at(-1).id,'saved');assert.equal(intervals.size,0);
    session.watch({id:'cancel',status:'running'});
    requests.at(-1).resolve({id:'cancel',status:'cancelled'});await tick();
    assert.equal(completed.at(-1).status,'cancelled'); assert.equal(intervals.size,0);
    assert.equal(errors.length,0);
    console.log('Stream isolation, deduplication, polling recovery, saved results and cancellation passed.');
})().catch(e=>{console.error(e);process.exitCode=1;});
