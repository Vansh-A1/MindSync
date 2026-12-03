import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const source=readFileSync(new URL('../../../src/mindsync/mentor/web/voice.js',import.meta.url),'utf8');
const {BrowserVoice}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
let requests=0,stops=0,aborts=0,cancels=0,spoken=[];
const texts=[],interims=[],states=[],errors=[];
class Recognition{start(){this.started=true}abort(){aborts++}}
class Audio{state='running';resume(){return Promise.resolve()}close(){return Promise.resolve()}createAnalyser(){return {fftSize:512,getFloatTimeDomainData(a){a.fill(0)}}}createMediaStreamSource(){return {connect(){}}}}
globalThis.isSecureContext=true;
globalThis.window={SpeechRecognition:Recognition,AudioContext:Audio,speechSynthesis:{cancel(){cancels++},getVoices(){return []},speak(u){spoken.push(u)}}};
globalThis.speechSynthesis=window.speechSynthesis;
globalThis.SpeechSynthesisUtterance=class{constructor(text){this.text=text}};
Object.defineProperty(globalThis,'navigator',{value:{mediaDevices:{async getUserMedia(){requests++;return {getTracks(){return [{stop(){stops++}}]}}}}},configurable:true});
globalThis.requestAnimationFrame=()=>1;globalThis.cancelAnimationFrame=()=>{};
const voice=new BrowserVoice({onText:t=>texts.push(t),onInterim:t=>interims.push(t),onState:t=>states.push(t),onError:t=>errors.push(t),onLevel:()=>{}});
assert.equal(requests,0,'Constructing the adapter must never activate a microphone');
await voice.start('en-IN');assert.equal(requests,1);assert.equal(voice.enabled,true);
voice.recognition.onresult({resultIndex:0,results:[Object.assign([{transcript:'I have a fictional exam'}],{isFinal:true})]});
assert.deepEqual(texts,['I have a fictional exam']);
voice.setBusy(true);assert.ok(aborts>0);
voice.setBusy(false);voice.speak('First sentence. Second sentence.');
assert.equal(voice.speaking,true);assert.equal(spoken.length,1);spoken[0].onend();assert.equal(spoken.length,2);
voice.interrupt();assert.equal(voice.speaking,false);assert.ok(cancels>=2);
voice.recognition.onerror({error:'network'});assert.equal(voice.enabled,false);assert.equal(stops,1);assert.ok(errors[0].includes('offline'));
isSecureContext=false;assert.equal(voice.supported,false);await assert.rejects(voice.start(),/localhost or HTTPS/);assert.equal(requests,1);
console.log('Voice adapter lifecycle checks passed (synthetic browser APIs; no microphone or provider claimed).');
