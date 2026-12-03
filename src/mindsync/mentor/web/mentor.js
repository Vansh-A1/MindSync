import {BrowserVoice} from './voice.js';
const $=id=>document.getElementById(id);
// Dashboard navigation stays on this computer when opened from another device.
for(const link of document.querySelectorAll('a[data-dashboard]')){
 const dashboard=new URL(location.href);dashboard.port='8501';dashboard.pathname='/';dashboard.search='';dashboard.hash='';link.href=dashboard.href;
}
let state=null,csrf='',activeCall=null,incomingCall=null,sending=false,events=null,ringAudio=null,ringTimer=null,noticesSeen=new Set();
let conversationId=null,chatBusy=false;
const goodOutcomes=new Set(['general_answer','contextual_answer','limited_evidence_answer','partial_contextual_answer','partial_context_summary','urgent_support','unscored_response']);
const voice=new BrowserVoice({onText:text=>sendTurn(text),onInterim:text=>$('interim').textContent=text,
 onState:text=>{$('call-status').textContent=text;$('toggle-mic').textContent=voice.enabled?'Mute / stop microphone':'Enable voice'},
 onError:text=>message(text,true),onLevel:level=>{for(const [i,bar]of [...$('voice-meter').children].entries())bar.style.setProperty('--level',String(.18+level*(.45+Math.sin(i*1.7)**2)*1.7))}});
function message(text,error=false){$('message').textContent=text;$('message').classList.toggle('error',error);$('message').hidden=false;if($('active-dialog').open){$('call-error').textContent=text;$('call-error').hidden=false}}
function clearMessage(){$('message').hidden=true}
function el(tag,text,className){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(className)node.className=className;return node}
function date(value){return new Date(value).toLocaleString(undefined,{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'})}
async function api(path,{method='GET',body}={}){
 const response=await fetch('/api/mentor'+path,{method,headers:{'Content-Type':'application/json',...(method==='GET'?{}:{'X-MindSync-CSRF':csrf})},credentials:'same-origin',body:body===undefined?undefined:JSON.stringify(body)});
 let data;try{data=await response.json()}catch{throw new Error('MindSync could not complete the request. Please reconnect.')}
 if(!response.ok){if(response.status===401){voice.stop();$('connection').textContent='Reconnect needed'}throw new Error(typeof data.detail==='string'?data.detail:'Check the entered values and try again.')}return data;
}
const narrow=matchMedia('(max-width:720px)');
function closeSidebar(){const open=$('sidebar').classList.contains('open');$('sidebar').classList.remove('open');$('sidebar-backdrop').hidden=true;$('sidebar-toggle').setAttribute('aria-expanded','false');$('sidebar').inert=narrow.matches;if(open&&narrow.matches)$('sidebar-toggle').focus()}
function openSidebar(){$('sidebar').inert=false;$('sidebar').classList.add('open');$('sidebar-backdrop').hidden=false;$('sidebar-toggle').setAttribute('aria-expanded','true');$('new-chat').focus()}
$('sidebar-toggle').onclick=()=>{$('sidebar').classList.contains('open')?closeSidebar():openSidebar()};$('sidebar-backdrop').onclick=closeSidebar;
narrow.addEventListener('change',()=>{closeSidebar();$('sidebar').inert=narrow.matches});$('sidebar').inert=narrow.matches;
document.addEventListener('keydown',event=>{if(!$('sidebar').classList.contains('open')||!narrow.matches)return;if(event.key==='Escape'){event.preventDefault();closeSidebar()}else if(event.key==='Tab'){const nodes=[...$('sidebar').querySelectorAll('a,button:not(:disabled)')],first=nodes[0],last=nodes.at(-1);if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus()}else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus()}}});
function showView(id){for(const panel of document.querySelectorAll('.view'))panel.hidden=panel.id!==id;for(const button of document.querySelectorAll('[data-view]')){const selected=button.dataset.view===id;button.classList.toggle('selected',selected);if(selected)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current')}$('page-title').textContent=({'chat-view':'MindSync',today:'AI Mentor','vitals-view':'Vitals',preferences:'Settings'})[id];clearMessage();closeSidebar();if(id==='vitals-view')loadVitals();}
for(const button of document.querySelectorAll('[data-view]'))button.onclick=()=>showView(button.dataset.view);
function newChat(){if(chatBusy)return;conversationId=null;$('chat-transcript').replaceChildren();$('chat-view').classList.remove('has-messages');$('chat-text').value='';$('chat-text').style.height='';showView('chat-view');$('chat-text').focus();loadChats()}
$('new-chat').onclick=newChat;
async function loadChats(){try{const chats=await api('/conversations'),list=$('chat-list');list.replaceChildren();for(const chat of chats){const row=el('button',chat.title,'chat-item');row.classList.toggle('selected',chat.id===conversationId);row.title=chat.title;row.disabled=chatBusy;row.onclick=()=>openChat(chat.id);list.append(row)}if(!chats.length)list.append(el('p','Your conversations appear here.','sidebar-muted'))}catch(error){message(error.message,true)}}
async function openChat(id){if(chatBusy)return;try{const chat=await api('/conversations/'+id);conversationId=id;$('chat-transcript').replaceChildren();for(const turn of chat.turns){appendTurn('user',turn.user,null,'chat-transcript');appendTurn('assistant',turn.assistant,turn.response?{...turn.response,outcome:turn.outcome}:null,'chat-transcript')}$('chat-view').classList.toggle('has-messages',chat.turns.length>0);showView('chat-view');await loadChats()}catch(error){message(error.message,true)}}
async function sendChat(text){if(chatBusy||!text.trim())return;chatBusy=true;$('chat-send').disabled=true;$('new-chat').disabled=true;clearMessage();$('chat-view').classList.add('has-messages');appendTurn('user',text.trim(),null,'chat-transcript');$('chat-text').value='';$('chat-text').style.height='';const pending=el('p','Thinking…','thinking');pending.setAttribute('role','status');$('chat-transcript').append(pending);
 try{const result=await api('/chat',{method:'POST',body:{message:text.trim(),conversation_id:conversationId}});conversationId=result.conversation_id;appendTurn('assistant',result.reply,result,'chat-transcript')}
 catch(error){appendTurn('assistant',error.message,{outcome:'request_failed'},'chat-transcript')}
 finally{pending.remove();chatBusy=false;$('chat-send').disabled=false;$('new-chat').disabled=false;await loadChats();$('chat-text').focus()}}
$('chat-form').onsubmit=event=>{event.preventDefault();sendChat($('chat-text').value)};
$('chat-text').addEventListener('input',()=>{$('chat-text').style.height='auto';$('chat-text').style.height=Math.min(180,$('chat-text').scrollHeight)+'px'});
$('chat-text').addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();$('chat-form').requestSubmit()}});
async function loadVitals(){try{const data=await api('/vitals'),current=data.current||{},history=data.summary||{},list=$('vitals-data');list.replaceChildren();for(const [label,value,unit]of [['Pulse',current.heart_rate_bpm,'bpm'],['Oxygen',current.spo2_percent,'%'],['Breathing',current.respiratory_rate_per_min,'/ min'],['Activity',current.activity_level,'/ 1'],['Earlier sleep',history.earlier_sleep_avg_hours,'hours'],['Recent sleep',history.recent_sleep_avg_hours,'hours']]){const row=el('div',undefined,'vital-row');row.append(el('span',label),el('strong',value==null?'Unavailable':Number(value).toFixed(1).replace(/\.0$/,'')+' '+unit));list.append(row)}list.append(el('p',current.measured_at?'Recorded '+date(current.measured_at):'No current reading is available.','small muted'))}catch(error){message(error.message,true)}}
function chart(history,threshold){
  const container=$('stress-chart');container.replaceChildren();
  const points=history.filter(p=>p.score!==null&&p.measured_at).sort((a,b)=>new Date(a.measured_at)-new Date(b.measured_at));
  if(!points.length){container.append(el('p','Stress history starts after you enable monitoring and usable fresh observations arrive.','chart-empty'));$('trend-summary').textContent='No invented historical scores';return}
  const scores=points.map(p=>p.score);const first=scores[0],latest=scores.at(-1);
  $('trend-summary').textContent=`${points.length} observed samples · ${latest-first>=0?'+':''}${latest-first} points since first observation`;
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 900 190');svg.setAttribute('role','img');svg.setAttribute('aria-label',`Illustrative stress history, ${points.length} observations. Latest score ${latest} out of 100.`);
  const t0=new Date(points[0].measured_at).getTime(),t1=new Date(points.at(-1).measured_at).getTime();
  const x=p=>55+(t1===t0 ? .5 : (new Date(p.measured_at).getTime()-t0)/(t1-t0))*825;
  const y=score=>155-score*1.35;
  const add=(name,attrs,text)=>{const node=document.createElementNS(ns,name);for(const [k,v]of Object.entries(attrs))node.setAttribute(k,String(v));if(text)node.textContent=text;svg.append(node);return node};
  for(const v of [0,50,100]){add('line',{x1:55,y1:y(v),x2:880,y2:y(v),stroke:'#ded5cb'});add('text',{x:8,y:y(v)+4,fill:'#6f655e','font-size':12},String(v))}
  add('line',{x1:55,y1:y(threshold),x2:880,y2:y(threshold),stroke:'#b89272','stroke-dasharray':'5 5'});
  add('path',{d:points.map((p,i)=>(i?'L':'M')+x(p).toFixed(1)+' '+y(p.score).toFixed(1)).join(' '),fill:'none',stroke:'#a96949','stroke-width':2.5});
  for(const point of points){const circle=add('circle',{cx:x(point),cy:y(point.score),r:3,fill:'#a96949'});const title=document.createElementNS(ns,'title');title.textContent=`${date(point.measured_at)}: ${point.score}, ${point.category}`;circle.append(title)}
  add('text',{x:55,y:185,fill:'#6f655e','font-size':12},date(points[0].measured_at));
  if(points.length>1)add('text',{x:880,y:185,fill:'#6f655e','font-size':12,'text-anchor':'end'},date(points.at(-1).measured_at));
  container.append(svg);
}


function renderPreferences(){const form=$('preferences-form');for(const [key,value]of Object.entries(state.preferences)){const field=form.elements.namedItem(key);if(!field)continue;if(field.type==='checkbox')field.checked=value;else field.value=Array.isArray(value)?value.join(', '):value}}
function render(){const p=state.preferences,s=state.stress;
 $('profile-name').textContent=state.profile_id.replace(/_/g,' ').replace(/\b\w/g,c=>c.toUpperCase());
 $('stress-value').textContent=s?.score??'—';$('stress-category').textContent=!p.monitoring_enabled?'Monitoring is off':s?.category||'Waiting for fresh data';$('stress-confidence').textContent=s?.score!=null?`${s.confidence_label} · ${Math.round(s.confidence*100)}% input coverage`:'No estimate without enough fresh data.';
 $('mentor-status').textContent=!p.proactive_calls_enabled?'Check-ins are available when you choose.':!p.available?'Automatic check-ins are paused.':`Automatic check-ins on · up to ${p.max_calls_per_day} per day.`;
 $('monitor-status').textContent=p.monitoring_enabled?`Monitoring ${state.monitor.running?'on':'unavailable'} · ${p.round_the_clock?'any-hour calls permitted':'quiet hours '+p.quiet_start+'–'+p.quiet_end}`:'Monitoring starts only with your permission in Settings.';
 if(state.monitor.error)message(state.monitor.error,true);
 $('medical-notices').replaceChildren(...(state.notices||[]).map(n=>el('p',n.message,'medical-notice')));chart(state.stress_history||[],p.stress_threshold);
 $('insights').replaceChildren(...(s?.components||[]).map(c=>el('li',c.observation)));
 const base=s?.baseline;$('baseline').textContent=base?.hourly_samples?`${base.hourly_samples} hourly observations over ${base.span_days} days. ${base.established?'Personal baseline established.':'Baseline is provisional.'} Not a confirmed resting baseline.`:'No baseline observations yet.';
 $('limitations').replaceChildren(...(s?.limitations||[]).map(t=>el('li',t)));
 for(const input of $('signals-form').elements)input.disabled=!p.monitoring_enabled;
 $('memory-status').textContent=p.automatic_memory_enabled?'Useful details are remembered automatically. Only explicit user statements are saved.':'Automatic remembering is off.';
 const memories=$('memory-list');memories.replaceChildren();for(const note of state.memories){const row=el('div',undefined,'memory-row'),body=el('div');body.append(el('p',note.text),el('small',note.kind+' · '+date(note.created_at)));const remove=el('button','Delete');remove.type='button';remove.setAttribute('aria-label','Delete saved detail');remove.onclick=async()=>{try{await api('/memory/'+note.id,{method:'DELETE'});await refresh()}catch(error){message(error.message,true)}};row.append(body,remove);memories.append(row)}
 if(!state.memories.length)memories.append(el('p','No saved details.','small muted'));
 $('call-history').replaceChildren();for(const call of state.calls){const row=el('div',undefined,'history-row');row.append(el('span',({stress:'Pattern check-in',daily:'Daily check-in',follow_up:'Follow-up',manual:'Your call'})[call.kind]||'Check-in'),el('span',call.status+' · '+date(call.created_at),'status'));$('call-history').append(row)}
 if(!state.calls.length)$('call-history').append(el('p','No calls yet.','small muted'));
 if(activeCall){const current=state.calls.find(c=>c.id===activeCall.id);if(!current||current.status!=='active'){voice.stop();activeCall=null;$('active-dialog').close();message('The call ended.')}}
 const ringing=state.calls.find(c=>c.status==='ringing');$('incoming-badge').hidden=!ringing;
 if(ringing&&!activeCall){if(incomingCall?.id!==ringing.id){incomingCall=ringing;$('incoming-reason').textContent=ringing.kind==='stress'?'Some recent recorded patterns have changed. Would talking help?':'An optional check-in, at your pace.';ring();if(window.Notification&&Notification.permission==='granted'&&!noticesSeen.has(ringing.id)){noticesSeen.add(ringing.id);const n=new Notification('MindSync is checking in',{body:'Open MindSync to answer.',tag:'mindsync-check-in'});n.onclick=()=>window.focus()}}if(!$('incoming-dialog').open)$('incoming-dialog').showModal()}else if(!ringing){incomingCall=null;stopRing();$('incoming-dialog').close()}
 $('push-status').textContent=state.capabilities.closed_browser_delivery?`${state.capabilities.push_subscriptions} subscribed devices. Delivery depends on your browser and OS.`:'Background notifications are not configured.';
 $('backend-warning').hidden=state.capabilities.backend==='live';$('backend-warning').textContent=state.capabilities.backend==='live'?'':state.capabilities.backend+' mode · no live model';
}
let refreshing=false;async function refresh(){if(refreshing)return;refreshing=true;try{state=await api('/state');csrf=state.csrf;render();$('connection').textContent='Connected'}catch(error){message(error.message,true)}finally{refreshing=false}}
$('preferences-form').onsubmit=async event=>{event.preventDefault();const form=event.currentTarget,body={...state.preferences};for(const [key,value]of Object.entries(body)){const field=form.elements.namedItem(key);if(!field)continue;body[key]=field.type==='checkbox'?field.checked:typeof value==='number'?Number(field.value):Array.isArray(value)?field.value.split(',').map(v=>v.trim()).filter(Boolean):field.value}body.memory_enabled=body.automatic_memory_enabled;if(!body.memory_enabled)body.save_conversations=false;try{await api('/preferences',{method:'PUT',body});await refresh();renderPreferences();message('Settings saved.')}catch(error){message(error.message,true)}};
$('signals-form').onsubmit=async event=>{event.preventDefault();const body={simulated:true};for(const [key,value]of new FormData(event.currentTarget))if(value!=='')body[key]=Number(value);try{await api('/signals',{method:'POST',body});await refresh();message('Check-in saved.')}catch(error){message(error.message,true)}};
$('forget-memory').onclick=async()=>{if(!confirm('Delete saved details and conversation text for this profile?'))return;try{await api('/memory',{method:'DELETE'});conversationId=null;$('chat-transcript').replaceChildren();$('chat-view').classList.remove('has-messages');await refresh();await loadChats();message('Saved details deleted.')}catch(error){message(error.message,true)}};
$('delete-data').onclick=async()=>{if(!confirm('Delete this profile’s mentor data and disable monitoring? Original simulator readings remain.'))return;try{await api('/data',{method:'DELETE'});conversationId=null;$('chat-transcript').replaceChildren();$('chat-view').classList.remove('has-messages');await refresh();renderPreferences();await loadChats();message('Mentor data deleted.')}catch(error){message(error.message,true)}};
async function startVoice(){try{const data=await api('/calls',{method:'POST'});incomingCall=data.call;await answer(true)}catch(error){message(error.message,true)}}
$('start-call').onclick=startVoice;$('chat-voice').onclick=startVoice;
function stopRing(){if(ringTimer)clearInterval(ringTimer);ringTimer=null}
function ring(){
  stopRing();if(!ringAudio||ringAudio.state!=='running')return;
  const pulse=()=>{const osc=ringAudio.createOscillator(),gain=ringAudio.createGain();osc.frequency.value=440;gain.gain.setValueAtTime(0,ringAudio.currentTime);gain.gain.linearRampToValueAtTime(.035,ringAudio.currentTime+.05);gain.gain.linearRampToValueAtTime(0,ringAudio.currentTime+.4);osc.connect(gain).connect(ringAudio.destination);osc.start();osc.stop(ringAudio.currentTime+.42)};
  pulse();ringTimer=setInterval(pulse,3000);
}
$('enable-notifications').onclick=async()=>{
  try{
    ringAudio=new (window.AudioContext||window.webkitAudioContext)();await ringAudio.resume();
    if(!window.Notification)throw new Error('This browser cannot show system notifications. Incoming calls still appear here.');
    const permission=await Notification.requestPermission();
    if(permission!=='granted')throw new Error('Notification permission was not granted. Ring sound and in-app calls remain available.');
    if(!state.preferences.push_notifications_enabled||!state.capabilities.push_public_key){message('Notifications and ring sound are enabled while this page is open. For background push, configure the server and enable Web Push in Settings.');return}
    if(!isSecureContext||!('serviceWorker'in navigator)||!('PushManager'in window))throw new Error('Background push requires a supported secure browser. In-app notifications remain available.');
    const registration=await navigator.serviceWorker.register('/mentor/sw.js',{scope:'/mentor'});
    await navigator.serviceWorker.ready;
    const key=state.capabilities.push_public_key,padded=key+'='.repeat((4-key.length%4)%4),bytes=Uint8Array.from(atob(padded.replace(/-/g,'+').replace(/_/g,'/')),c=>c.charCodeAt(0));
    const subscription=await registration.pushManager.getSubscription()||await registration.pushManager.subscribe({userVisibleOnly:true,applicationServerKey:bytes});
    const raw=subscription.toJSON();await api('/push',{method:'POST',body:{endpoint:raw.endpoint,keys:raw.keys}});
    message('This device is subscribed. Background push depends on your browser, network and OS settings; no telephone call is placed.');await refresh();
  }catch(error){message(error.message||'Notifications are unavailable. Incoming calls still appear on this page.',true)}
};
$('disable-notifications').onclick=async()=>{try{await api('/push',{method:'DELETE'});const registration=await navigator.serviceWorker?.getRegistration('/mentor');const subscription=await registration?.pushManager.getSubscription();await subscription?.unsubscribe();message('All push subscriptions for this profile were removed.');await refresh()}catch(error){message(error.message,true)}};

function appendTurn(role,text,response,target='transcript'){
  const block=el('div',undefined,'turn '+role);block.append(el('div',role==='user'?'You':'MindSync · AI','role'),el('p',text));
  if(response&&!goodOutcomes.has(response.outcome)&&response.outcome!=='context_permission_required'){block.classList.add('failure');block.append(el('small','This answer could not be completed.'))}
  if(response?.outcome==='context_permission_required'&&target==='chat-transcript'){
    const settings=el('button','Open health-data settings');settings.type='button';
    settings.onclick=()=>{renderPreferences();showView('preferences');const field=$('preferences-form').elements.namedItem('health_context_enabled');field.scrollIntoView({block:'center'});field.focus()};
    block.append(settings);
  }
  if(response?.sources?.length){const details=el('details'),summary=el('summary','Sources ('+response.sources.length+')');details.append(summary);for(const source of response.sources){try{const url=new URL(source.url);if(url.protocol!=='https:')continue;const link=el('a',source.publisher+' · '+source.title);link.href=url.href;link.target='_blank';link.rel='noopener noreferrer';details.append(link)}catch{}}block.append(details)}
  if(response?.tool_trace?.length){const details=el('details');details.append(el('summary','What information was checked'));for(const event of response.tool_trace)details.append(el('p',event.name+' · '+event.status+': '+event.summary));block.append(details)}
  $(target).append(block);$(target).scrollTop=$(target).scrollHeight;
}
async function answer(withVoice){
  if(!incomingCall)return;stopRing();const id=incomingCall.id;
  let voiceError=null;if(withVoice){try{await voice.start(state.preferences.language)}catch(error){voiceError=error.message}}
  try{
    const data=await api('/calls/'+id+'/action',{method:'POST',body:{action:'accept'}});activeCall=data.call;incomingCall=null;$('incoming-dialog').close();$('transcript').replaceChildren();$('call-error').hidden=true;$('active-dialog').showModal();appendTurn('assistant',data.greeting);$('call-status').textContent=withVoice&&voice.enabled?'Listening':'Connected · text conversation';
    $('voice-capability').textContent=voice.supported?'Hands-free browser speech is available.':'Browser voice is unavailable here. Type to continue.';
    $('toggle-mic').textContent=voice.enabled?'Mute / stop microphone':'Enable voice';
    if(voiceError)message(voiceError,true);if(voice.enabled)voice.speak(data.greeting);
  }catch(error){voice.stop();message(error.message,true);await refresh()}
}
$('accept-call').onclick=()=>answer(true);$('accept-text').onclick=()=>answer(false);
for(const [id,action]of [['decline-call','decline'],['snooze-call','snooze']])$(id).onclick=async()=>{if(!incomingCall)return;try{await api('/calls/'+incomingCall.id+'/action',{method:'POST',body:{action}});stopRing();$('incoming-dialog').close();incomingCall=null;await refresh()}catch(error){message(error.message,true)}};
$('incoming-dialog').addEventListener('cancel',event=>{event.preventDefault();$('decline-call').click()});
async function endCall(){
  voice.stop();const call=activeCall;activeCall=null;$('active-dialog').close();
  if(call)try{await api('/calls/'+call.id+'/action',{method:'POST',body:{action:'end'}})}catch(error){message(error.message,true)}
  await refresh();
}
$('end-call').onclick=endCall;$('active-dialog').addEventListener('cancel',event=>{event.preventDefault();endCall()});
$('toggle-mic').onclick=async()=>{if(voice.enabled){voice.stop();return}try{await voice.start(state.preferences.language)}catch(error){message(error.message,true)}};
$('interrupt').onclick=()=>voice.interrupt();
async function sendTurn(text){
  if(!activeCall||sending||!text.trim())return;
  const callId=activeCall.id;sending=true;$('send-turn').disabled=true;voice.setBusy(true);appendTurn('user',text.trim());$('turn-text').value='';$('call-status').textContent='Thinking…';
  try{const response=await api('/calls/'+callId+'/turn',{method:'POST',body:{message:text.trim()}});if(!activeCall||activeCall.id!==callId)return;appendTurn('assistant',response.reply,response);voice.setBusy(false);if(voice.enabled)voice.speak(response.reply);else $('call-status').textContent='Connected · text conversation'}
  catch(error){if(activeCall)message(error.message,true)}
  finally{sending=false;$('send-turn').disabled=false;voice.setBusy(false);if(activeCall&&!voice.enabled)$('call-status').textContent='Connected · text conversation'}
}
$('turn-form').onsubmit=event=>{event.preventDefault();sendTurn($('turn-text').value)};
window.addEventListener('pagehide',()=>{voice.stop();stopRing();events?.close()});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&voice.enabled){voice.stop();message('Microphone stopped when this page was hidden. Enable voice again when you return.')}});


async function init(){try{const fragment=new URLSearchParams(location.hash.slice(1)),ticket=fragment.get('ticket');if(ticket){const data=await api('/connect',{method:'POST',body:{ticket}});csrf=data.csrf;history.replaceState(null,'',location.pathname)}state=await api('/state');csrf=state.csrf;$('app').hidden=false;render();renderPreferences();$('connection').textContent='Connected';await loadChats();events=new EventSource('/api/mentor/events');events.addEventListener('refresh',refresh);events.onerror=()=>{$('connection').textContent='Reconnecting…'};events.onopen=()=>{$('connection').textContent='Connected'};setInterval(()=>{if(!document.hidden)refresh()},15000)}catch(error){$('connect-help').hidden=false;$('connection').textContent='Not connected';message(error.message,true)}}
init();
