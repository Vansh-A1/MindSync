/** Browser speech adapter. No audio recording, uploading to MindSync, or hidden microphone. */
export class BrowserVoice {
  constructor({onText,onInterim,onState,onError,onLevel}) {
    Object.assign(this,{onText,onInterim,onState,onError,onLevel});
    this.Recognition=window.SpeechRecognition||window.webkitSpeechRecognition;
    this.enabled=false; this.speaking=false; this.busy=false; this.language='en-IN';
    this.restartTimer=null; this.recognition=null; this.stream=null; this.frame=null;
    this.speechEpoch=0; this.lastFinal=''; this.lastFinalAt=0;
  }
  get supported(){return !!(isSecureContext&&navigator.mediaDevices?.getUserMedia&&this.Recognition&&window.speechSynthesis)}
  async start(language='en-IN') {
    if(!this.supported) throw new Error('Hands-free speech needs a supported browser on localhost or HTTPS. Text conversation remains available.');
    if(this.enabled)return;
    this.language=language;
    // Only called by an explicit Answer with voice / Enable voice click.
    this.stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false});
    this.enabled=true;
    try {
      this.audio=new (window.AudioContext||window.webkitAudioContext)(); await this.audio.resume();
      this.analyser=this.audio.createAnalyser(); this.analyser.fftSize=512;
      this.audio.createMediaStreamSource(this.stream).connect(this.analyser);
      this.samples=new Float32Array(this.analyser.fftSize); this.noise=.006; this.overThreshold=0;
      this.sample(); this.listen(); this.onState('Listening');
    } catch(error){this.stop();throw error}
  }
  listen() {
    clearTimeout(this.restartTimer);
    if(!this.enabled||this.speaking||this.busy)return;
    const recognition=new this.Recognition(); this.recognition=recognition;
    recognition.lang=this.language; recognition.continuous=true; recognition.interimResults=true;
    recognition.onresult=event=>{
      let interim='',final='';
      for(let i=event.resultIndex;i<event.results.length;i++){
        if(event.results[i].isFinal)final+=event.results[i][0].transcript;
        else interim+=event.results[i][0].transcript;
      }
      this.onInterim(interim);
      const text=final.trim();
      if(text&&this.enabled&&!this.speaking&&!this.busy){
        const now=Date.now(); if(text===this.lastFinal&&now-this.lastFinalAt<2500)return;
        this.lastFinal=text;this.lastFinalAt=now;this.onInterim('');this.onText(text);
      }
    };
    recognition.onerror=event=>{
      if(['not-allowed','service-not-allowed','audio-capture'].includes(event.error)){
        this.stop();this.onError('Microphone or speech-recognition permission is unavailable. You can continue by typing.');
      }else if(event.error==='network'){
        this.stop();this.onError('The browser speech service is unavailable or offline. Text conversation still works.');
      }
    };
    recognition.onend=()=>{
      if(this.recognition!==recognition)return;
      this.recognition=null;
      if(this.enabled&&!this.speaking&&!this.busy)this.restartTimer=setTimeout(()=>this.listen(),400);
    };
    try{recognition.start()}catch(error){this.restartTimer=setTimeout(()=>this.listen(),700)}
  }
  sample(){
    if(!this.enabled||!this.analyser)return;
    this.analyser.getFloatTimeDomainData(this.samples);
    const rms=Math.sqrt(this.samples.reduce((sum,v)=>sum+v*v,0)/this.samples.length);
    this.onLevel(Math.min(1,rms*14));
    if(!this.speaking)this.noise=.96*this.noise+.04*Math.min(rms,.03);
    if(this.speaking&&rms>Math.max(.055,this.noise*5)){
      if(!this.overThreshold)this.overThreshold=performance.now();
      if(performance.now()-this.overThreshold>300){this.interrupt();this.overThreshold=0}
    }else this.overThreshold=0;
    this.frame=requestAnimationFrame(()=>this.sample());
  }
  setBusy(value){this.busy=value;if(value){try{this.recognition?.abort()}catch{}this.onState('Thinking…')}else if(this.enabled&&!this.speaking)this.listen()}
  speak(text){
    if(!this.enabled||!window.speechSynthesis)return;
    this.speechEpoch++;const epoch=this.speechEpoch; speechSynthesis.cancel();this.speaking=true;
    try{this.recognition?.abort()}catch{}
    this.onState('Speaking');
    const clean=text.replace(/\[\d+\]/g,'').replace(/https?:\/\/\S+/g,'');
    const chunks=clean.match(/[^.!?]+[.!?]+|[^.!?]+$/g)||[clean];
    const bounded=chunks.flatMap(sentence=>sentence.length>280?(sentence.match(/.{1,250}(?:\s|$)/g)||[sentence]):[sentence]);
    let index=0;
    const next=()=>{
      if(epoch!==this.speechEpoch||!this.enabled)return;
      if(index>=bounded.length){this.speaking=false;this.onState('Listening');this.listen();return}
      const utterance=new SpeechSynthesisUtterance(bounded[index++]);utterance.lang=this.language;utterance.rate=.98;
      const voices=speechSynthesis.getVoices();const voice=voices.find(v=>v.lang===this.language)||voices.find(v=>v.lang.startsWith(this.language.split('-')[0]));
      if(voice)utterance.voice=voice;
      utterance.onend=next;utterance.onerror=event=>{if(event.error!=='canceled'&&event.error!=='interrupted'){this.onError('Spoken playback could not complete. The full answer is visible in the transcript.');this.interrupt()}};
      speechSynthesis.speak(utterance);
    };next();
  }
  interrupt(){this.speechEpoch++;window.speechSynthesis?.cancel();this.speaking=false;this.onState(this.enabled?'Listening':'Voice off');if(this.enabled&&!this.busy)this.listen()}
  stop(){
    this.enabled=false;this.speaking=false;this.speechEpoch++;clearTimeout(this.restartTimer);
    try{this.recognition?.abort()}catch{}this.recognition=null;
    if(window.speechSynthesis)speechSynthesis.cancel();if(this.frame)cancelAnimationFrame(this.frame);
    this.stream?.getTracks().forEach(track=>track.stop());this.stream=null;
    this.audio?.close().catch(()=>{});this.audio=null;this.analyser=null;
    this.onLevel(0);this.onInterim('');this.onState('Voice off. Text is available.');
  }
}
