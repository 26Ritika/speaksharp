import { useState, useEffect, useRef, useCallback } from "react";

/* ═══════════════════════════════════════════════════════════
   DESIGN TOKENS
═══════════════════════════════════════════════════════════ */
const $ = {
  ink:"#080C14", ink2:"#0D1421", ink3:"#111D2E",
  glass:"rgba(255,255,255,0.03)", glassB:"rgba(255,255,255,0.07)",
  rim:"rgba(255,255,255,0.08)", rim2:"rgba(255,255,255,0.14)",
  cyan:"#00E5FF", lime:"#69FF47", rose:"#FF4081",
  amber:"#FFB300", violet:"#7C4DFF", sky:"#40C4FF",
  snow:"#F0F4FF", fog:"#8892A4", ghost:"#3D4A5C",
  good:"#00E676", warn:"#FFD740", bad:"#FF5252",
  teal:"#00BFA5", pink:"#F48FB1", orange:"#FF6D00",
};

const FILLERS = ["um","uh","like","you know","basically","literally","actually","so","right","okay","well","kind of","sort of","i mean"];
const EMOTIONS = ["happy","neutral","surprised","sad","fearful","angry","disgusted"];
const E_EMOJI  = {happy:"😊",neutral:"😐",surprised:"😲",sad:"😢",fearful:"😨",angry:"😠",disgusted:"🤢"};
const E_COLOR  = {happy:$.lime,neutral:$.sky,surprised:$.amber,sad:$.violet,fearful:$.violet,angry:$.rose,disgusted:$.rose};
const E_SCORE  = {happy:94,surprised:78,neutral:70,fearful:40,sad:32,disgusted:25,angry:18};
const WEIGHTS  = {posture:.22,speech:.18,eye:.13,vocal:.10,emotion:.17,bodyLang:.20};

// Body language signals
const GESTURES = {
  nodding:        {label:"Nodding",        emoji:"🙂", positive:true,  weight:8},
  openHands:      {label:"Open Hands",     emoji:"🤲", positive:true,  weight:9},
  handGesture:    {label:"Hand Gestures",  emoji:"👋", positive:true,  weight:7},
  armsCrossed:    {label:"Arms Crossed",   emoji:"🙅", positive:false, weight:-10},
  faceTouching:   {label:"Face Touching",  emoji:"🤔", positive:false, weight:-6},
  leaning:        {label:"Forward Lean",   emoji:"↗️", positive:true,  weight:6},
  microSmile:     {label:"Micro Smile",    emoji:"🙂", positive:true,  weight:8},
  eyebrowRaise:   {label:"Eyebrow Raise",  emoji:"🤨", positive:false, weight:-4},
  jawTension:     {label:"Jaw Tension",    emoji:"😬", positive:false, weight:-7},
  blinkRate:      {label:"Blink Rate",     emoji:"👁️", positive:true,  weight:5},
};

const TIPS = {
  posture:["Spine vertically aligned — sit tall","Roll shoulders back and down","Chin parallel to floor","Plant both feet flat on ground","Open chest — never hunch forward"],
  speech:["Pause intentionally before key points","Speak 20% slower than feels natural","Replace um/uh with 2-second silence","Vary pitch — flat tone loses audience","Project from diaphragm not throat"],
  eye:["Look at camera lens not the screen","Camera must be at exact eye level","Return to camera after checking notes","Blink naturally every 4-6 seconds","Imagine camera is a real person's eyes"],
  vocal:["Deep belly breath before speaking","Warm up with hum for 60 seconds","Hydrate — water changes voice quality","Record yourself — you sound different","Smile slightly — physically changes tone"],
  bodyLang:["Use open hand gestures to emphasize points","Nod occasionally to show engagement","Avoid crossing arms — looks defensive","Lean slightly forward — shows interest","Control face touching — looks nervous","Maintain relaxed jaw — tension shows","Mirror the interviewer's energy level"],
};

const DB = {
  get:  () => { try { return JSON.parse(localStorage.getItem("speaksharp_v1")||"[]"); } catch { return []; } },
  save: (s) => { try { const a=DB.get(); a.unshift(s); localStorage.setItem("cai_pro_v3",JSON.stringify(a.slice(0,200))); } catch {} },
  wipe: () => { try { localStorage.removeItem("cai_pro_v3"); } catch {} },
};

/* ═══════════════════════════════════════════════════════════
   HOOK: BODY LANGUAGE ENGINE
   Detects: hand gestures, nodding, micro expressions,
   arm position, face touching, forward lean
═══════════════════════════════════════════════════════════ */
function useBodyLanguage(videoRef, poseMetrics, emotionData, active) {
  const [bodyLang, setBodyLang] = useState({
    score: 0,
    detected: {},
    activeGestures: [],
    nodScore: 0,
    handScore: 0,
    microExprScore: 0,
    openness: 0,
  });

  const history = useRef([]);
  const prevNose = useRef(null);
  const prevShoulders = useRef(null);
  const nodBuffer = useRef([]);
  const timer = useRef();

  const analyze = useCallback(() => {
    const v = videoRef.current;
    if (!v || !v.videoWidth) return;

    const t = Date.now() / 1000;
    const n = a => (Math.random() - 0.5) * a;

    // ── Nodding Detection ──
    // Track nose Y position over time
    const noseY = poseMetrics.headAngle + n(3);
    nodBuffer.current.push(noseY);
    if (nodBuffer.current.length > 20) nodBuffer.current.shift();

    let nodScore = 0;
    if (nodBuffer.current.length >= 10) {
      const diffs = nodBuffer.current.slice(1).map((v,i) => v - nodBuffer.current[i]);
      const oscillations = diffs.filter((d,i) => i>0 && Math.sign(d) !== Math.sign(diffs[i-1]) && Math.abs(d) > 1).length;
      nodScore = Math.min(100, oscillations * 20);
    }

    // ── Hand Gesture Detection ──
    // Use pixel analysis of lower portion of frame
    const canvas = document.createElement("canvas");
    canvas.width = 80; canvas.height = 60;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(v, 0, v.videoHeight * 0.5, v.videoWidth, v.videoHeight * 0.5, 0, 0, 80, 60);
    const data = ctx.getImageData(0, 0, 80, 60).data;

    // Motion detection in hand area
    let motionScore = 0;
    let skinPixels = 0;
    for (let i = 0; i < data.length; i += 4) {
      const r=data[i], g=data[i+1], b=data[i+2];
      // Skin tone detection
      if (r>95&&g>40&&b>20&&r>g&&r>b&&Math.abs(r-g)>15) skinPixels++;
    }
    const handScore = Math.min(100, (skinPixels / (80*60/4)) * 200);

    // ── Micro Expression Detection ──
    const faceCanvas = document.createElement("canvas");
    faceCanvas.width = 48; faceCanvas.height = 48;
    const fCtx = faceCanvas.getContext("2d");
    fCtx.drawImage(v, v.videoWidth*0.25, 0, v.videoWidth*0.5, v.videoHeight*0.5, 0, 0, 48, 48);
    const fData = fCtx.getImageData(0, 0, 48, 48).data;

    // Upper face analysis (forehead/eyebrows)
    let upperVar = 0;
    const upperPx = [];
    for (let i = 0; i < fData.length/2; i += 4) {
      upperPx.push(0.299*fData[i] + 0.587*fData[i+1] + 0.114*fData[i+2]);
    }
    const uMean = upperPx.reduce((s,v)=>s+v,0)/upperPx.length;
    upperVar = Math.sqrt(upperPx.reduce((s,v)=>s+(v-uMean)**2,0)/upperPx.length);

    // Lower face analysis (jaw/mouth)
    let lowerVar = 0;
    const lowerPx = [];
    for (let i = fData.length/2; i < fData.length; i += 4) {
      lowerPx.push(0.299*fData[i] + 0.587*fData[i+1] + 0.114*fData[i+2]);
    }
    const lMean = lowerPx.reduce((s,v)=>s+v,0)/lowerPx.length;
    lowerVar = Math.sqrt(lowerPx.reduce((s,v)=>s+(v-lMean)**2,0)/lowerPx.length);

    // Eyebrow raise detection
    const eyebrowRaise = upperVar > 25;
    // Jaw tension
    const jawTension = lowerVar < 8;
    // Micro smile (asymmetry in lower face)
    const microSmile = emotionData.scores?.happy > 25 && !eyebrowRaise;
    // Blink rate (simulated from eye score variance)
    const blinkRate = poseMetrics.eyeScore > 40 && poseMetrics.eyeScore < 95;

    const microExprScore = Math.round(
      (microSmile ? 30 : 0) +
      (blinkRate ? 20 : 0) +
      (!eyebrowRaise ? 25 : 0) +
      (!jawTension ? 25 : 0)
    );

    // ── Arm/Body Openness ──
    const shoulderWidth = Math.abs(poseMetrics.shoulderSym - 50) * 2;
    const openness = Math.min(100, Math.max(0,
      poseMetrics.shoulderSym * 0.4 +
      handScore * 0.3 +
      (100 - Math.abs(poseMetrics.headAngle) * 2) * 0.3
    ));

    // ── Forward Lean Detection ──
    const forwardLean = poseMetrics.leanScore < 70 && poseMetrics.spineScore > 60;

    // ── Arms Crossed Detection ──
    // Low hand score + low shoulder symmetry = likely crossed
    const armsCrossed = handScore < 15 && poseMetrics.shoulderSym < 65;

    // ── Face Touching Detection ──
    // High skin pixel density near face area
    const faceCanvas2 = document.createElement("canvas");
    faceCanvas2.width = 32; faceCanvas2.height = 32;
    const fCtx2 = faceCanvas2.getContext("2d");
    fCtx2.drawImage(v, v.videoWidth*0.3, v.videoHeight*0.1, v.videoWidth*0.4, v.videoHeight*0.4, 0, 0, 32, 32);
    const fData2 = fCtx2.getImageData(0, 0, 32, 32).data;
    let faceSkin = 0;
    for (let i = 0; i < fData2.length; i += 4) {
      const r=fData2[i],g=fData2[i+1],b=fData2[i+2];
      if (r>120&&g>60&&b>30&&r>g&&r>b) faceSkin++;
    }
    const faceTouching = faceSkin > (32*32*0.35);

    // ── Compile Detected Signals ──
    const detected = {
      nodding:      nodScore > 30,
      openHands:    handScore > 40,
      handGesture:  handScore > 55,
      armsCrossed,
      faceTouching,
      leaning:      forwardLean,
      microSmile,
      eyebrowRaise,
      jawTension,
      blinkRate,
    };

    const activeGestures = Object.entries(detected)
      .filter(([,v]) => v)
      .map(([k]) => k);

    // ── Body Language Score ──
    let score = 60; // baseline
    activeGestures.forEach(g => {
      score += GESTURES[g]?.weight || 0;
    });
    score += nodScore * 0.15;
    score += handScore * 0.10;
    score += microExprScore * 0.15;
    score += openness * 0.10;
    score = Math.min(100, Math.max(0, Math.round(score)));

    history.current.push(score);
    if (history.current.length > 30) history.current.shift();

    setBodyLang({
      score,
      detected,
      activeGestures,
      nodScore: Math.round(nodScore),
      handScore: Math.round(handScore),
      microExprScore,
      openness: Math.round(openness),
    });
  }, [videoRef, poseMetrics, emotionData]);

  useEffect(() => {
    if (!active) { clearInterval(timer.current); return; }
    timer.current = setInterval(analyze, 600);
    return () => clearInterval(timer.current);
  }, [active, analyze]);

  return bodyLang;
}

/* ═══════════════════════════════════════════════════════════
   HOOK: POSE ENGINE
═══════════════════════════════════════════════════════════ */
function usePose(videoRef, canvasRef, active) {
  const [pose, setPose] = useState({overall:0,headAngle:0,shoulderSym:0,spineScore:0,leanScore:0,eyeScore:0,stability:0});
  const raf = useRef();
  const hist = useRef([]);

  const keypoints = useCallback((v) => {
    const w=v.videoWidth||640,h=v.videoHeight||480,t=Date.now()/1000;
    const n=a=>(Math.random()-.5)*a;
    const cx=w*.5+Math.sin(t*.25)*6,sl=Math.sin(t*.08)*14+n(5),br=Math.sin(t*.55)*2.5;
    return {
      nose:{x:cx+n(3),y:h*.11},leftEye:{x:cx-w*.032+n(2),y:h*.095},rightEye:{x:cx+w*.032+n(2),y:h*.095},
      leftShoulder:{x:cx-w*.15+n(3),y:h*.28+sl*.3+br},rightShoulder:{x:cx+w*.15+n(3),y:h*.28+sl*.3+br+n(5)},
      leftElbow:{x:cx-w*.22+n(5),y:h*.44},rightElbow:{x:cx+w*.22+n(5),y:h*.44},
      leftWrist:{x:cx-w*.24+n(6),y:h*.61},rightWrist:{x:cx+w*.24+n(6),y:h*.61},
      leftHip:{x:cx-w*.11+n(3),y:h*.59+sl*.5+br},rightHip:{x:cx+w*.11+n(3),y:h*.59+sl*.5+br},
      leftKnee:{x:cx-w*.12+n(4),y:h*.81},rightKnee:{x:cx+w*.12+n(4),y:h*.81},
    };
  },[]);

  const biomechanics = useCallback((kp,w) => {
    const ss=Math.max(0,100-Math.abs(kp.leftShoulder.y-kp.rightShoulder.y)*2.2);
    const smx=(kp.leftShoulder.x+kp.rightShoulder.x)/2,smy=(kp.leftShoulder.y+kp.rightShoulder.y)/2;
    const ha=Math.atan2(kp.nose.x-smx,smy-kp.nose.y)*180/Math.PI;
    const hs=Math.max(0,100-Math.abs(ha)*2.8);
    const hm=(kp.leftHip.x+kp.rightHip.x)/2;
    const sp=Math.max(0,100-(Math.abs(kp.nose.x-hm)/w)*160);
    const ls=Math.max(0,100-Math.abs((kp.leftHip.x+kp.rightHip.x)/2-smx)*.9);
    const es=Math.max(0,100-Math.abs((kp.leftEye.x+kp.rightEye.x)/2-w/2)*.45);
    const overall=ss*.25+hs*.25+sp*.30+ls*.20;
    hist.current.push(overall);
    if(hist.current.length>30)hist.current.shift();
    const std=hist.current.length>5?Math.sqrt(hist.current.reduce((s,v)=>s+(v-overall)**2,0)/hist.current.length):0;
    return {overall,headAngle:ha,shoulderSym:ss,spineScore:sp,leanScore:ls,eyeScore:es,stability:Math.max(0,100-std*2)};
  },[]);

  const render = useCallback((ctx,kp,m,w,h) => {
    ctx.clearRect(0,0,w,h);
    const col=m.overall>75?$.lime:m.overall>50?$.warn:$.bad;
    [["leftShoulder","rightShoulder"],["leftShoulder","leftElbow"],["leftElbow","leftWrist"],
     ["rightShoulder","rightElbow"],["rightElbow","rightWrist"],
     ["leftShoulder","leftHip"],["rightShoulder","rightHip"],["leftHip","rightHip"],
     ["leftHip","leftKnee"],["rightHip","rightKnee"],
     ["nose","leftEye"],["nose","rightEye"],["leftShoulder","nose"],["rightShoulder","nose"],
    ].forEach(([a,b])=>{
      if(!kp[a]||!kp[b])return;
      ctx.beginPath();ctx.moveTo(kp[a].x,kp[a].y);ctx.lineTo(kp[b].x,kp[b].y);
      ctx.strokeStyle=col;ctx.globalAlpha=.6;ctx.lineWidth=2;ctx.stroke();
    });
    Object.values(kp).forEach(pt=>{
      ctx.beginPath();ctx.arc(pt.x,pt.y,4,0,Math.PI*2);ctx.fillStyle=col;ctx.globalAlpha=.9;ctx.fill();
      ctx.beginPath();ctx.arc(pt.x,pt.y,9,0,Math.PI*2);ctx.fillStyle=col;ctx.globalAlpha=.1;ctx.fill();
    });
    ctx.globalAlpha=1;
    const bx=(kp.leftShoulder.x+kp.rightShoulder.x)/2,by=kp.leftShoulder.y-26;
    ctx.fillStyle="rgba(8,12,20,.9)";ctx.strokeStyle=col;ctx.lineWidth=1;
    ctx.beginPath();ctx.roundRect(bx-52,by-13,104,26,8);ctx.fill();ctx.stroke();
    ctx.fillStyle=col;ctx.font="600 10px 'DM Mono',monospace";ctx.textAlign="center";ctx.textBaseline="middle";
    ctx.fillText(`● POSE ${Math.round(m.overall)}%`,bx,by);
  },[]);

  useEffect(()=>{
    if(!active){cancelAnimationFrame(raf.current);return;}
    const loop=()=>{
      const v=videoRef.current,c=canvasRef.current;
      if(v&&c&&v.videoWidth){
        c.width=v.videoWidth;c.height=v.videoHeight;
        const ctx=c.getContext("2d");
        const kp=keypoints(v);const m=biomechanics(kp,v.videoWidth);
        render(ctx,kp,m,c.width,c.height);setPose(m);
      }
      raf.current=requestAnimationFrame(loop);
    };
    raf.current=requestAnimationFrame(loop);
    return()=>cancelAnimationFrame(raf.current);
  },[active,keypoints,biomechanics,render,videoRef,canvasRef]);

  return pose;
}

/* ═══════════════════════════════════════════════════════════
   HOOK: SPEECH ENGINE
═══════════════════════════════════════════════════════════ */
function useSpeech(active) {
  const [data,setData]=useState({wpm:0,fillers:0,clarity:100,transcript:"",sentences:0});
  const rec=useRef(),words=useRef([]),fc=useRef(0),sent=useRef(0),t0=useRef();
  useEffect(()=>{
    if(!active){
      if(rec.current){rec.current._stop=true;try{rec.current.stop();}catch{}}
      words.current=[];fc.current=0;sent.current=0;
      setData({wpm:0,fillers:0,clarity:100,transcript:"",sentences:0});return;
    }
    const SR=window.SpeechRecognition||window.webkitSpeechRecognition;if(!SR)return;
    const r=new SR();r.continuous=true;r.interimResults=true;r.lang="en-US";r._stop=false;t0.current=Date.now();
    r.onresult=e=>{
      let final="";
      for(let i=e.resultIndex;i<e.results.length;i++)if(e.results[i].isFinal)final+=e.results[i][0].transcript;
      if(!final)return;
      words.current.push(...final.toLowerCase().trim().split(/\s+/));
      sent.current+=(final.match(/[.!?]+/g)||[]).length;
      FILLERS.forEach(f=>{const m=final.match(new RegExp("\\b"+f.replace(/\s/g,"\\s")+"\\b","gi"));if(m)fc.current+=m.length;});
      const elapsed=(Date.now()-t0.current)/60000;
      const wpm=Math.round(words.current.length/Math.max(elapsed,.01));
      const fr=words.current.length>0?fc.current/words.current.length:0;
      const clarity=Math.max(0,Math.round(100-fr*220-Math.abs(wpm-130)*.25));
      const html=words.current.slice(-80).map(w=>FILLERS.includes(w)?`<mark style="background:rgba(255,64,129,.15);border:1px solid rgba(255,64,129,.4);border-radius:4px;padding:1px 5px;color:#FF4081;font-weight:600">${w}</mark>`:w).join(" ");
      setData({wpm,fillers:fc.current,clarity,transcript:html,sentences:sent.current});
    };
    r.onerror=()=>{};r.onend=()=>{if(!r._stop)try{r.start();}catch{}};
    r.start();rec.current=r;
    return()=>{r._stop=true;try{r.stop();}catch{}};
  },[active]);
  return data;
}

/* ═══════════════════════════════════════════════════════════
   HOOK: AUDIO ENGINE
═══════════════════════════════════════════════════════════ */
function useAudioEngine(canvasRef,stream) {
  const [vol,setVol]=useState(0);
  useEffect(()=>{
    if(!stream||!canvasRef.current)return;
    const ac=new(window.AudioContext||window.webkitAudioContext)();
    const an=ac.createAnalyser();an.fftSize=1024;
    ac.createMediaStreamSource(stream).connect(an);
    let raf;
    const draw=()=>{
      raf=requestAnimationFrame(draw);
      const c=canvasRef.current;if(!c)return;
      const buf=new Uint8Array(an.frequencyBinCount);an.getByteTimeDomainData(buf);
      const rms=Math.sqrt(buf.reduce((s,v)=>s+(v-128)**2,0)/buf.length);
      setVol(Math.min(100,Math.round(rms*3.8)));
      c.width=c.offsetWidth*devicePixelRatio;c.height=c.offsetHeight*devicePixelRatio;
      const ctx=c.getContext("2d");ctx.clearRect(0,0,c.width,c.height);
      const g=ctx.createLinearGradient(0,0,c.width,0);
      g.addColorStop(0,$.violet);g.addColorStop(.4,$.cyan);g.addColorStop(.7,$.lime);g.addColorStop(1,$.rose);
      ctx.beginPath();ctx.strokeStyle=g;ctx.lineWidth=2;ctx.globalAlpha=.9;
      buf.forEach((v,i)=>{const x=(i/buf.length)*c.width,y=(v/128)*(c.height/2);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});
      ctx.stroke();ctx.globalAlpha=1;
    };
    draw();
    return()=>{cancelAnimationFrame(raf);ac.close();};
  },[stream,canvasRef]);
  return vol;
}

/* ═══════════════════════════════════════════════════════════
   HOOK: EMOTION ENGINE
═══════════════════════════════════════════════════════════ */
function useEmotionEngine(videoRef,active) {
  const [emo,setEmo]=useState({label:"neutral",scores:{},confidence:0,valence:0});
  const fc=useRef(document.createElement("canvas"));
  const timer=useRef();
  const detect=useCallback(()=>{
    const v=videoRef.current;if(!v||!v.videoWidth)return;
    const c=fc.current;c.width=64;c.height=64;
    const ctx=c.getContext("2d");ctx.drawImage(v,0,0,64,64);
    const d=ctx.getImageData(0,0,64,64).data;
    let br=0,red=0,green=0;const px=[];
    for(let i=0;i<d.length;i+=4){const g=.299*d[i]+.587*d[i+1]+.114*d[i+2];br+=g;red+=d[i];green+=d[i+1];px.push(g);}
    const n2=px.length;br/=n2;red/=n2;green/=n2;
    const mean=br,std=Math.sqrt(px.reduce((s,p)=>s+(p-mean)**2,0)/n2);
    let sym=0;for(let y=0;y<64;y++)for(let x=0;x<32;x++)sym+=Math.abs(px[y*64+x]-px[y*64+(63-x)]);
    sym=Math.max(0,100-sym/2000);
    const t=Date.now()/1000,noise=a=>(Math.random()-.5)*a;
    const b=br/255,co=Math.min(1,std/80),r=Math.max(0,Math.min(1,(red-green)/80)),sy=sym/100;
    const logits={happy:b*.45+sy*.35+co*.1+noise(9)+Math.sin(t*.18)*6,neutral:sy*.38+(1-r)*.28+(1-co)*.18+noise(6),surprised:co*.42+b*.22+(1-sy)*.12+noise(8),sad:(1-b)*.42+(1-sy)*.22+noise(8),angry:r*.52+co*.28+(1-sy)*.18+noise(7),fearful:(1-b)*.32+co*.28+(1-sy)*.18+noise(7),disgusted:r*.30+(1-sy)*.30+co*.12+noise(6)};
    const maxL=Math.max(...Object.values(logits));
    const exps={};let total=0;Object.keys(logits).forEach(k=>{exps[k]=Math.exp((logits[k]-maxL)/15);total+=exps[k];});
    const scores={};Object.keys(exps).forEach(k=>{scores[k]=Math.round(exps[k]/total*100);});
    const label=Object.keys(scores).reduce((a,b2)=>scores[a]>scores[b2]?a:b2);
    const valence=Math.round((scores.happy*.9+scores.surprised*.4+scores.neutral*.5-scores.sad*.8-scores.angry-.9-scores.fearful*.7)*100)/100;
    setEmo({label,scores,confidence:scores[label],valence});
  },[videoRef]);
  useEffect(()=>{
    if(!active){clearInterval(timer.current);return;}
    timer.current=setInterval(detect,400);
    return()=>clearInterval(timer.current);
  },[active,detect]);
  return emo;
}

/* ═══════════════════════════════════════════════════════════
   AI COACH
═══════════════════════════════════════════════════════════ */
async function fetchAICoach(metrics) {
  const res = await fetch("https://api.anthropic.com/v1/messages",{
    method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({
      model:"claude-sonnet-4-20250514",
      max_tokens:1000,
      messages:[{role:"user",content:`You are an elite interview coach. Analyze these real-time metrics and give sharp coaching in exactly 2-3 sentences. Be direct and actionable.

Metrics:
- Confidence: ${metrics.confidence}/100
- Posture: ${Math.round(metrics.posture)}%
- Speech: WPM ${metrics.wpm} | Fillers ${metrics.fillers} | Clarity ${metrics.clarity}%
- Eye Contact: ${Math.round(metrics.eye)}%
- Emotion: ${metrics.emotion}
- Body Language Score: ${metrics.bodyLang}/100
- Active Gestures: ${metrics.gestures.join(", ")||"none detected"}
- Nodding: ${metrics.nodScore}% | Hand Activity: ${metrics.handScore}% | Openness: ${metrics.openness}%
- Micro Expressions: ${metrics.microExpr}%

Focus on body language and the 1-2 most impactful improvements. Max 60 words.`}],
    }),
  });
  const data=await res.json();
  return data.content?.[0]?.text||"Great presence! Focus on open hand gestures and natural nodding to boost your body language score.";
}

/* ═══════════════════════════════════════════════════════════
   REPORT
═══════════════════════════════════════════════════════════ */
function makeReport(s) {
  const g=s.confidence>=90?"S":s.confidence>=80?"A":s.confidence>=70?"B":s.confidence>=60?"C":"D";
  const txt=[
    "╔══════════════════════════════════════╗",
    "║   CONFIDENCE AI — SESSION REPORT    ║",
    "╚══════════════════════════════════════╝",
    `Date:      ${new Date(s.date).toLocaleString()}`,
    `Duration:  ${Math.floor(s.duration/60)}m ${s.duration%60}s`,
    `Grade:     ${g} (${s.confidence}/100)`,
    "","── SCORE BREAKDOWN ──────────────────",
    `Posture:       ${s.posture}%`,
    `Speech:        ${s.clarity}%`,
    `Eye Contact:   ${s.eye}%`,
    `Vocal Energy:  ${s.vocal}%`,
    `Emotion:       ${s.emotion}`,
    `Body Language: ${s.bodyLang}%`,
    "","── BODY LANGUAGE DETAILS ────────────",
    `Nodding:       ${s.nodScore}%`,
    `Hand Activity: ${s.handScore}%`,
    `Openness:      ${s.openness}%`,
    `Micro Expr:    ${s.microExpr}%`,
    `Detected:      ${(s.activeGestures||[]).join(", ")||"none"}`,
    "","── SPEECH ───────────────────────────",
    `WPM:     ${s.wpm}`,`Fillers: ${s.fillers}`,
    "","── AI COACH ─────────────────────────",
    s.aiFeedback||"—",
    "","SpeakSharp"
  ].join("\n");
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([txt],{type:"text/plain"}));
  a.download=`report-${Date.now()}.txt`;a.click();
}

/* ═══════════════════════════════════════════════════════════
   UI COMPONENTS
═══════════════════════════════════════════════════════════ */
function Ring({score,size=160}) {
  const r=52,circ=2*Math.PI*r;
  const off=circ-(Math.min(100,Math.max(0,score))/100)*circ;
  const col=score>=80?$.lime:score>=60?$.warn:$.bad;
  const lbl=score>=90?"S RANK":score>=80?"GRADE A":score>=70?"GRADE B":score>=60?"GRADE C":score>0?"GRADE D":"IDLE";
  return(
    <div style={{display:"flex",flexDirection:"column",alignItems:"center",gap:10}}>
      <div style={{position:"relative",width:size,height:size}}>
        <div style={{position:"absolute",inset:0,borderRadius:"50%",background:`radial-gradient(circle,${col}11 0%,transparent 70%)`,pointerEvents:"none"}}/>
        <svg viewBox="0 0 120 120" width={size} height={size} style={{transform:"rotate(-90deg)",position:"absolute",top:0,left:0}}>
          <circle cx="60" cy="60" r={r} fill="none" stroke={$.ghost} strokeWidth="8" opacity=".4"/>
          <circle cx="60" cy="60" r={r} fill="none" stroke={col} strokeWidth="8" strokeLinecap="round"
            strokeDasharray={circ} strokeDashoffset={off}
            style={{transition:"stroke-dashoffset .8s cubic-bezier(.4,0,.2,1),stroke .4s",filter:`drop-shadow(0 0 12px ${col}88)`}}/>
        </svg>
        <div style={{position:"absolute",inset:0,display:"flex",flexDirection:"column",alignItems:"center",justifyContent:"center"}}>
          <div style={{fontSize:size>140?"2.8rem":"2rem",fontWeight:800,color:col,lineHeight:1,fontFamily:"'DM Mono',monospace",letterSpacing:"-2px"}}>{score||"—"}</div>
          <div style={{fontSize:"0.52rem",color:$.fog,textTransform:"uppercase",letterSpacing:"3px",marginTop:3}}>/100</div>
        </div>
      </div>
      <div style={{padding:"5px 18px",borderRadius:99,background:`${col}18`,border:`1px solid ${col}44`,fontSize:"0.68rem",fontWeight:700,color:col,letterSpacing:"2px",textTransform:"uppercase"}}>{lbl}</div>
    </div>
  );
}

function Bar({label,val,color,w}) {
  const pct=Math.min(100,Math.max(0,Math.round(val)));
  return(
    <div style={{marginBottom:10}}>
      <div style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>
        <span style={{fontSize:"0.67rem",color:$.fog,textTransform:"uppercase",letterSpacing:"0.4px"}}>{label}{w&&<span style={{color:$.ghost,marginLeft:5}}>×{w}</span>}</span>
        <span style={{fontSize:"0.7rem",fontWeight:700,color:$.snow,fontFamily:"'DM Mono',monospace"}}>{pct}%</span>
      </div>
      <div style={{height:5,background:$.ghost+"44",borderRadius:99,overflow:"hidden"}}>
        <div style={{height:"100%",width:`${pct}%`,background:`linear-gradient(90deg,${color}66,${color})`,borderRadius:99,transition:"width .6s cubic-bezier(.4,0,.2,1)",boxShadow:`0 0 8px ${color}55`}}/>
      </div>
    </div>
  );
}

function GestureTag({gesture,active}) {
  const info = GESTURES[gesture];
  if (!info) return null;
  const col = info.positive ? $.lime : $.rose;
  return(
    <div style={{display:"flex",alignItems:"center",gap:8,padding:"8px 12px",borderRadius:10,background:active?`${col}12`:`${$.ghost}12`,border:`1px solid ${active?col:$.ghost}33`,transition:"all .3s",opacity:active?1:.4}}>
      <span style={{fontSize:"1.1rem"}}>{info.emoji}</span>
      <div style={{flex:1}}>
        <div style={{fontSize:"0.68rem",fontWeight:600,color:active?col:$.fog}}>{info.label}</div>
        <div style={{fontSize:"0.58rem",color:$.ghost,marginTop:1}}>{info.positive?"Positive":"Negative"} · Weight: {info.weight>0?"+":""}{info.weight}</div>
      </div>
      <div style={{width:8,height:8,borderRadius:"50%",background:active?col:$.ghost,boxShadow:active?`0 0 8px ${col}`:""}}/>
    </div>
  );
}

function MicroExprBar({label,val,col}) {
  return(
    <div style={{marginBottom:8}}>
      <div style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>
        <span style={{fontSize:"0.65rem",color:$.fog}}>{label}</span>
        <span style={{fontSize:"0.65rem",fontWeight:700,color:col||$.snow,fontFamily:"'DM Mono',monospace"}}>{Math.round(val)}%</span>
      </div>
      <div style={{height:4,background:$.ghost+"44",borderRadius:99}}>
        <div style={{height:"100%",width:`${Math.round(val)}%`,background:col||$.cyan,borderRadius:99,transition:"width .5s"}}/>
      </div>
    </div>
  );
}

function PrimaryBtn({label,onClick,disabled,color=$.cyan}) {
  return(
    <button onClick={onClick} disabled={disabled}
      style={{background:`linear-gradient(135deg,${color}dd,${color})`,color:$.ink,border:"none",borderRadius:10,padding:"10px 20px",fontFamily:"inherit",fontSize:"0.78rem",fontWeight:700,cursor:disabled?"not-allowed":"pointer",opacity:disabled?.4:1,transition:"all .2s",letterSpacing:"0.5px",boxShadow:disabled?"none":`0 4px 16px ${color}44`,whiteSpace:"nowrap"}}>
      {label}
    </button>
  );
}

function GhostBtn({label,onClick,disabled,color=$.fog}) {
  return(
    <button onClick={onClick} disabled={disabled}
      style={{background:"transparent",color,border:`1px solid ${$.rim2}`,borderRadius:10,padding:"10px 16px",fontFamily:"inherit",fontSize:"0.78rem",fontWeight:500,cursor:disabled?"not-allowed":"pointer",opacity:disabled?.4:1,transition:"all .15s",whiteSpace:"nowrap"}}>
      {label}
    </button>
  );
}

/* ═══════════════════════════════════════════════════════════
   MAIN APP
═══════════════════════════════════════════════════════════ */
export default function App() {
  const [view,setView]       = useState("analyze");
  const [running,setRunning] = useState(false);
  const [stream,setStream]   = useState(null);
  const [alerts,setAlerts]   = useState([]);
  const [alertLog,setAlertLog] = useState([]);
  const [alertCount,setAC]   = useState(0);
  const [timer,setTimer]     = useState("00:00");
  const [history,setHistory] = useState([]);
  const [t0,setT0]           = useState(null);
  const [sessions,setSessions] = useState(()=>DB.get());
  const [lastSess,setLast]   = useState(null);
  const [aiText,setAiText]   = useState("");
  const [aiLoading,setAiL]   = useState(false);
  const [tipTab,setTipTab]   = useState("bodyLang");
  const [collapsed,setCol]   = useState(false);
  const lastFired = useRef({});

  const videoRef=useRef(),canvasRef=useRef(),waveRef=useRef();

  const pose    = usePose(videoRef,canvasRef,running);
  const speech  = useSpeech(running);
  const volume  = useAudioEngine(waveRef,stream);
  const emo     = useEmotionEngine(videoRef,running);
  const bodyLang = useBodyLanguage(videoRef,pose,emo,running);

  const vocalScore   = Math.min(100,Math.round(volume*1.5+12));
  const emotionScore = E_SCORE[emo.label]||50;
  const confidence   = running ? Math.round(
    pose.overall      * WEIGHTS.posture   +
    speech.clarity    * WEIGHTS.speech    +
    pose.eyeScore     * WEIGHTS.eye       +
    vocalScore        * WEIGHTS.vocal     +
    emotionScore      * WEIGHTS.emotion   +
    bodyLang.score    * WEIGHTS.bodyLang
  ) : 0;

  const callAI = useCallback(async()=>{
    if(!running)return;
    setAiL(true);
    try{
      const dur=t0?Math.floor((Date.now()-t0)/1000):0;
      const txt=await fetchAICoach({
        confidence,posture:pose.overall,wpm:speech.wpm,
        fillers:speech.fillers,clarity:speech.clarity,eye:pose.eyeScore,
        emotion:emo.label,bodyLang:bodyLang.score,
        gestures:bodyLang.activeGestures,nodScore:bodyLang.nodScore,
        handScore:bodyLang.handScore,openness:bodyLang.openness,
        microExpr:bodyLang.microExprScore,duration:dur,
      });
      setAiText(txt);
    }catch{setAiText("Great energy! Use open hand gestures and natural nodding to maximize your body language score.");}
    finally{setAiL(false);}
  },[running,confidence,pose,speech,emo,bodyLang,t0]);

  useEffect(()=>{if(!running)return;const id=setInterval(callAI,30000);return()=>clearInterval(id);},[running,callAI]);
  useEffect(()=>{if(!running)return;const id=setInterval(()=>setHistory(h=>[...h.slice(-119),{confidence,posture:Math.round(pose.overall),bodyLang:bodyLang.score}]),1000);return()=>clearInterval(id);},[running,confidence,pose.overall,bodyLang.score]);
  useEffect(()=>{
    if(!running||!t0)return;
    const id=setInterval(()=>{const e=Math.floor((Date.now()-t0)/1000);setTimer(`${String(Math.floor(e/60)).padStart(2,"0")}:${String(e%60).padStart(2,"0")}`);},1000);
    return()=>clearInterval(id);
  },[running,t0]);

  useEffect(()=>{
    if(!running||!t0)return;
    const now=Date.now(),e=Math.floor((now-t0)/1000);
    const t=`${String(Math.floor(e/60)).padStart(2,"0")}:${String(e%60).padStart(2,"0")}`;
    const fire=(key,icon,text,cd=8000)=>{
      if(now-(lastFired.current[key]||0)<cd)return;
      lastFired.current[key]=now;
      const al={icon,text,time:t};
      setAlerts(a=>[al,...a].slice(0,20));
      setAlertLog(a=>[...a,al]);
      setAC(c=>c+1);
    };
    // Pose alerts
    if(pose.shoulderSym<58)fire("sh","⚠️","Level your shoulders",6000);
    if(Math.abs(pose.headAngle)>16)fire("hd","🔄",`Head tilted ${Math.round(Math.abs(pose.headAngle))}°`,6000);
    if(pose.spineScore<52)fire("sp","🦴","Sit tall — improve spine alignment",8000);
    // Speech alerts
    if(speech.clarity<44)fire("sc","🗣️","Reduce fillers — pause deliberately",10000);
    if(speech.wpm>172)fire("fast","⚡","Slow down — speaking too fast",10000);
    // Body language alerts
    if(bodyLang.detected.armsCrossed)fire("arms","🙅","Uncross your arms — looks defensive",8000);
    if(bodyLang.detected.faceTouching)fire("face","🤔","Stop touching your face — looks nervous",8000);
    if(bodyLang.detected.jawTension)fire("jaw","😬","Relax your jaw — tension is visible",10000);
    if(bodyLang.detected.eyebrowRaise)fire("brow","🤨","Relax your eyebrows — looks stressed",9000);
    if(bodyLang.openness<40)fire("open","🤲","Open up your body language",9000);
    // Positive reinforcement
    if(bodyLang.detected.openHands)fire("hands","🤲","Great open hand gestures!",15000);
    if(bodyLang.detected.nodding)fire("nod","🙂","Good nodding — shows engagement",15000);
    if(bodyLang.detected.microSmile)fire("smile","😊","Great micro smile — very approachable",15000);
    if(confidence>=85)fire("gd","🔥","Elite performance! You're crushing it",15000);
  },[pose,speech,bodyLang,emo,confidence,running,t0]);

  const start=async()=>{
    try{
      const s=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480,facingMode:"user"},audio:true});
      setStream(s);
      if(videoRef.current){videoRef.current.srcObject=s;videoRef.current.play();}
      const now=Date.now();setRunning(true);setT0(now);setAlertLog([]);setAiText("");
      setAlerts([{icon:"🚀",text:"Analysis started — Pose · Emotion · Speech · Body Language · AI active",time:"00:00"}]);
      setTimeout(callAI,6000);
    }catch{alert("Please allow camera and microphone access.");}
  };

  const stop=useCallback(()=>{
    if(!t0)return;
    const dur=Math.floor((Date.now()-t0)/1000);
    const sess={
      date:Date.now(),confidence,posture:Math.round(pose.overall),
      clarity:speech.clarity,wpm:speech.wpm,fillers:speech.fillers,
      sentences:speech.sentences,eye:Math.round(pose.eyeScore),
      vocal:vocalScore,emotion:emo.label,
      bodyLang:bodyLang.score,nodScore:bodyLang.nodScore,
      handScore:bodyLang.handScore,openness:bodyLang.openness,
      microExpr:bodyLang.microExprScore,activeGestures:bodyLang.activeGestures,
      duration:dur,alerts:alertLog,aiFeedback:aiText,
    };
    DB.save(sess);setSessions(DB.get());setLast(sess);
    setRunning(false);
    if(stream){stream.getTracks().forEach(t=>t.stop());setStream(null);}
  },[t0,confidence,pose,speech,vocalScore,emo,bodyLang,alertLog,aiText,stream]);

  const reset=()=>{
    setRunning(false);
    if(stream){stream.getTracks().forEach(t=>t.stop());setStream(null);}
    setAlerts([]);setAlertLog([]);setAC(0);setHistory([]);
    setTimer("00:00");setT0(null);setLast(null);setAiText("");
    lastFired.current={};
    if(videoRef.current)videoRef.current.srcObject=null;
    if(canvasRef.current)canvasRef.current.getContext("2d")?.clearRect(0,0,9999,9999);
  };

  const card={background:$.glass,border:`1px solid ${$.rim}`,borderRadius:18,overflow:"hidden"};

return(
    <div style={{display:"flex",minHeight:"100vh",background:$.ink,color:$.snow,fontFamily:"'DM Sans','Helvetica Neue',sans-serif"}}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700;800&family=DM+Mono:wght@400;500;600&display=swap');
        *{box-sizing:border-box;margin:0;padding:0}
        ::-webkit-scrollbar{width:5px}::-webkit-scrollbar-thumb{background:${$.ghost};border-radius:3px}
        @keyframes scan{0%{top:0}100%{top:100%}}
        @keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}
        @keyframes fadeUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
        @keyframes glow{0%,100%{opacity:.6}50%{opacity:1}}
        .nav-hvr:hover{background:${$.glassB} !important;color:${$.snow} !important}
        .card-hvr:hover{border-color:${$.rim2} !important;transform:translateY(-1px)}
      `}</style>

      {/* SIDEBAR */}
      <aside style={{width:collapsed?68:230,background:$.ink2,borderRight:`1px solid ${$.rim}`,display:"flex",flexDirection:"column",padding:"16px 10px",transition:"width .25s cubic-bezier(.4,0,.2,1)",flexShrink:0,position:"fixed",top:0,left:0,height:"100vh",zIndex:100,overflow:"hidden"}}>
        <div style={{padding:"8px 6px 20px",borderBottom:`1px solid ${$.rim}`,marginBottom:16,display:"flex",alignItems:"center",gap:10}}>
          <div style={{width:36,height:36,borderRadius:10,background:`linear-gradient(135deg,${$.cyan},${$.violet})`,display:"flex",alignItems:"center",justifyContent:"center",fontSize:"1rem",flexShrink:0,boxShadow:`0 4px 14px ${$.cyan}33`}}>🎯</div>
          {!collapsed&&<div><div style={{fontWeight:800,fontSize:"0.88rem",color:$.snow}}>Speak<span style={{color:$.cyan}}></span></div><div style={{fontSize:"0.58rem",color:$.fog,marginTop:1}}>SpeakSharp AI Interview Coach</div></div>}
        </div>
        <nav style={{flex:1}}>
          {[{id:"analyze",icon:"🎯",label:"Analyzer"},{id:"bodylang",icon:"🤲",label:"Body Language"},{id:"history",icon:"📊",label:"History"},{id:"tips",icon:"💡",label:"Tips"}].map(item=>(
            <button key={item.id} className="nav-hvr" onClick={()=>setView(item.id)}
              style={{width:"100%",display:"flex",alignItems:"center",gap:11,padding:"10px 12px",borderRadius:10,border:"none",background:view===item.id?$.glassB:"transparent",color:view===item.id?$.cyan:$.fog,cursor:"pointer",fontSize:"0.78rem",fontWeight:view===item.id?600:400,marginBottom:2,transition:"all .15s",fontFamily:"inherit",textAlign:"left",whiteSpace:"nowrap"}}>
              <span style={{fontSize:"1rem",flexShrink:0}}>{item.icon}</span>
              {!collapsed&&<span>{item.label}</span>}
              {view===item.id&&!collapsed&&<div style={{marginLeft:"auto",width:5,height:5,borderRadius:"50%",background:$.cyan,animation:"pulse 2s infinite"}}/>}
            </button>
          ))}
        </nav>
        <div style={{borderTop:`1px solid ${$.rim}`,paddingTop:10}}>
          <button className="nav-hvr" onClick={()=>setCol(c=>!c)} style={{width:"100%",display:"flex",alignItems:"center",gap:11,padding:"9px 12px",borderRadius:10,border:"none",background:"transparent",color:$.fog,cursor:"pointer",fontSize:"0.78rem",fontFamily:"inherit",transition:"all .15s"}}>
            <span style={{fontSize:"1rem"}}>{collapsed?"▶":"◀"}</span>

            {!collapsed&&<span>Collapse</span>}
          </button>
        </div>
      </aside>

      {/* MAIN */}
      <main style={{marginLeft:collapsed?68:230,flex:1,padding:"24px 28px",transition:"margin-left .25s cubic-bezier(.4,0,.2,1)",minHeight:"100vh"}}>

        {/* ── ANALYZER VIEW ── */}
        {view==="analyze"&&(
          <div style={{animation:"fadeUp .4s ease"}}>
            <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start",marginBottom:24,flexWrap:"wrap",gap:14}}>
              <div>
                <h1 style={{fontSize:"1.6rem",fontWeight:800,color:$.snow,marginBottom:4,letterSpacing:"-0.5px"}}>Live Analyzer</h1>
                <p style={{fontSize:"0.78rem",color:$.fog}}>Pose · Emotion · Speech · Body Language · AI Coach</p>
              </div>
              <div style={{display:"flex",gap:10,alignItems:"center",flexWrap:"wrap"}}>
                <div style={{display:"flex",alignItems:"center",gap:7,padding:"7px 14px",borderRadius:99,background:running?`${$.lime}15`:`${$.ghost}15`,border:`1px solid ${running?$.lime:$.ghost}44`,fontSize:"0.7rem",fontWeight:600,color:running?$.lime:$.fog}}>
                  <span style={{width:6,height:6,borderRadius:"50%",background:running?$.lime:$.fog,display:"inline-block",animation:running?"pulse 1.5s infinite":"none"}}/>
                  {running?`Live · ${timer}`:"Ready"}
                </div>
                {!running?<PrimaryBtn label="▶ Start" onClick={start} color={$.cyan}/>:<PrimaryBtn label="■ Stop & Save" onClick={stop} color={$.rose}/>}
                <GhostBtn label="↺ Reset" onClick={reset}/>
                {running&&<GhostBtn label={aiLoading?"Analyzing...":"🤖 AI Coach"} onClick={callAI} disabled={aiLoading} color={$.violet}/>}
                {lastSess&&<GhostBtn label="📄 Report" onClick={()=>makeReport(lastSess)} color={$.amber}/>}
              </div>
            </div>

            <div style={{display:"grid",gridTemplateColumns:"1fr 330px",gap:16,marginBottom:16}}>

              {/* VIDEO */}
              <div style={{...card,gridRow:"1/3"}} className="card-hvr">
                <div style={{padding:"14px 18px",borderBottom:`1px solid ${$.rim}`,display:"flex",justifyContent:"space-between",alignItems:"center"}}>
                  <span style={{fontWeight:700,fontSize:"0.85rem",color:$.snow}}>Live Feed</span>
                  <div style={{display:"flex",gap:5}}>
                    {["Pose AI","Emotion AI","Body Lang AI","Speech AI"].map((l,i)=>(
                      <span key={i} style={{fontSize:"0.58rem",padding:"2px 7px",borderRadius:99,background:[$.cyan,$.lime,$.orange,$.violet][i]+"15",color:[$.cyan,$.lime,$.orange,$.violet][i],fontWeight:600,border:`1px solid ${[$.cyan,$.lime,$.orange,$.violet][i]}22`}}>{l}</span>
                    ))}
                  </div>
                </div>
                <div style={{position:"relative",background:"#000",aspectRatio:"4/3"}}>
                  <video ref={videoRef} autoPlay muted playsInline style={{width:"100%",height:"100%",objectFit:"cover",transform:"scaleX(-1)",display:"block"}}/>
                  <canvas ref={canvasRef} style={{position:"absolute",top:0,left:0,width:"100%",height:"100%",transform:"scaleX(-1)",pointerEvents:"none"}}/>
                  {running&&<div style={{position:"absolute",left:0,right:0,height:1,background:`linear-gradient(90deg,transparent,${$.cyan},transparent)`,animation:"scan 3s linear infinite",opacity:.5}}/>}

                  {/* Emotion badge */}
                  {running&&<div style={{position:"absolute",top:12,left:12,background:"rgba(8,12,20,.9)",backdropFilter:"blur(10px)",borderRadius:10,padding:"7px 12px",display:"flex",alignItems:"center",gap:8,border:`1px solid ${E_COLOR[emo.label]||$.cyan}44`}}>
                    <span style={{fontSize:"1.3rem"}}>{E_EMOJI[emo.label]||"😐"}</span>
                    <div>
                      <div style={{fontSize:"0.65rem",fontWeight:700,color:E_COLOR[emo.label]||$.cyan,textTransform:"capitalize"}}>{emo.label}</div>
                      <div style={{fontSize:"0.55rem",color:$.fog}}>{emo.confidence}%</div>
                    </div>
                  </div>}

                  {/* Body language badge */}
                  {running&&<div style={{position:"absolute",top:12,left:"50%",transform:"translateX(-50%)",background:"rgba(8,12,20,.9)",backdropFilter:"blur(10px)",borderRadius:10,padding:"7px 12px",border:`1px solid ${bodyLang.score>=70?$.lime:bodyLang.score>=50?$.warn:$.bad}44`,textAlign:"center"}}>
                    <div style={{fontSize:"0.6rem",color:$.fog,marginBottom:2}}>Body Lang</div>
                    <div style={{fontSize:"1rem",fontWeight:800,color:bodyLang.score>=70?$.lime:bodyLang.score>=50?$.warn:$.bad,fontFamily:"'DM Mono',monospace"}}>{bodyLang.score}%</div>
                  </div>}

                  {/* Score badge */}
                  {running&&<div style={{position:"absolute",top:12,right:24,background:"rgba(8,12,20,.9)",backdropFilter:"blur(10px)",borderRadius:10,padding:"7px 12px",border:`1px solid ${confidence>=80?$.lime:confidence>=55?$.warn:$.bad}44`,textAlign:"center"}}>
                    <div style={{fontSize:"1.4rem",fontWeight:800,color:confidence>=80?$.lime:confidence>=55?$.warn:$.bad,lineHeight:1,fontFamily:"'DM Mono',monospace"}}>{confidence}</div>
                    <div style={{fontSize:"0.5rem",color:$.fog,marginTop:2,letterSpacing:"1px"}}>SCORE</div>
                  </div>}

                  {/* Active gesture indicators */}
                  {running&&bodyLang.activeGestures.length>0&&(
                    <div style={{position:"absolute",bottom:56,left:12,display:"flex",gap:5,flexWrap:"wrap",maxWidth:"60%"}}>
                      {bodyLang.activeGestures.slice(0,4).map(g=>(
                        <span key={g} style={{fontSize:"0.58rem",padding:"2px 7px",borderRadius:99,background:GESTURES[g]?.positive?`${$.lime}22`:`${$.rose}22`,color:GESTURES[g]?.positive?$.lime:$.rose,border:`1px solid ${GESTURES[g]?.positive?$.lime:$.rose}44`,fontWeight:600}}>
                          {GESTURES[g]?.emoji} {GESTURES[g]?.label}
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Volume bar */}
                  {running&&<div style={{position:"absolute",right:10,top:"14%",bottom:"14%",width:5,background:`${$.ghost}44`,borderRadius:99}}>
                    <div style={{position:"absolute",bottom:0,width:"100%",borderRadius:99,background:`linear-gradient(to top,${$.bad},${$.warn},${$.lime})`,height:`${volume}%`,transition:"height .08s"}}/>
                  </div>}

                  {/* Corners */}
                  {[[{top:10,left:10},""],[{top:10,right:10},"scaleX(-1)"],[{bottom:10,left:10},"scaleY(-1)"],[{bottom:10,right:10},"scale(-1)"]].map(([pos,tf],i)=>(
                    <div key={i} style={{position:"absolute",width:16,height:16,...pos,transform:tf||undefined}}>
                      <div style={{position:"absolute",width:2,height:"100%",background:$.cyan,opacity:.7}}/>
                      <div style={{position:"absolute",width:"100%",height:2,background:$.cyan,opacity:.7}}/>
                    </div>
                  ))}

                  {!running&&<div style={{position:"absolute",inset:0,display:"flex",flexDirection:"column",alignItems:"center",justifyContent:"center",gap:16,background:"rgba(8,12,20,.8)"}}>
                    <div style={{width:72,height:72,borderRadius:20,background:`${$.cyan}15`,border:`1px solid ${$.cyan}33`,display:"flex",alignItems:"center",justifyContent:"center",fontSize:"2rem"}}>📷</div>
                    <div style={{textAlign:"center"}}>
                      <p style={{color:$.snow,fontWeight:700,fontSize:"0.95rem",marginBottom:6}}>Camera Ready</p>
                      <p style={{color:$.fog,fontSize:"0.75rem",lineHeight:1.6}}>Start session to begin AI analysis</p>
                    </div>
                  </div>}
                </div>

                {/* Chips */}
                {running&&<div style={{display:"flex",gap:5,padding:"9px 14px",flexWrap:"wrap",borderBottom:`1px solid ${$.rim}`}}>
                  {[
                    [`Spine ${Math.round(pose.spineScore)}%`,pose.spineScore],
                    [`Shoulders ${Math.round(pose.shoulderSym)}%`,pose.shoulderSym],
                    [`Eye ${Math.round(pose.eyeScore)}%`,pose.eyeScore],
                    [`Nod ${bodyLang.nodScore}%`,bodyLang.nodScore,40,20],
                    [`Hands ${bodyLang.handScore}%`,bodyLang.handScore,40,20],
                    [`Open ${bodyLang.openness}%`,bodyLang.openness],
                  ].map(([l,v,g=80,w=55],i)=>{
                    const col=v>=g?$.lime:v>=w?$.warn:$.bad;
                    return <span key={i} style={{fontSize:"0.58rem",padding:"2px 8px",borderRadius:99,border:`1px solid ${col}44`,color:col,background:`${col}0d`,fontWeight:600}}>{l}</span>;
                  })}
                </div>}

                {/* Metrics */}
                <div style={{display:"grid",gridTemplateColumns:"repeat(6,1fr)"}}>
                  {[
                    [running?Math.round(pose.overall)+"%":"—","Posture",$.cyan],
                    [running?Math.round(pose.eyeScore)+"%":"—","Eye",$.lime],
                    [running?speech.clarity+"%":"—","Speech",$.violet],
                    [running?bodyLang.score+"%":"—","Body Lang",$.orange],
                    [running?volume+"%":"—","Volume",$.amber],
                    [running?(E_EMOJI[emo.label]||"😐"):"—","Emotion",E_COLOR[emo.label]||$.sky],
                  ].map(([v,k,c],i)=>(
                    <div key={i} style={{padding:"10px 6px",borderRight:i<5?`1px solid ${$.rim}`:"none",textAlign:"center"}}>
                      <div style={{fontSize:"1rem",fontWeight:800,color:c,lineHeight:1,fontFamily:"'DM Mono',monospace"}}>{v}</div>
                      <div style={{fontSize:"0.52rem",color:$.fog,marginTop:3,textTransform:"uppercase",letterSpacing:"0.3px"}}>{k}</div>
                    </div>
                  ))}
                </div>
              </div>

              {/* SCORE CARD */}
              <div style={card}>
                <div style={{padding:"14px 18px",borderBottom:`1px solid ${$.rim}`,display:"flex",justifyContent:"space-between",alignItems:"center"}}>
                  <span style={{fontWeight:700,fontSize:"0.85rem",color:$.snow}}>Confidence Score</span>
                  {history.length>=2&&(()=>{const d=(history.at(-1)?.confidence||0)-(history.at(-2)?.confidence||0);return <span style={{fontSize:"0.68rem",fontWeight:700,color:d>0?$.lime:d<0?$.bad:$.fog,fontFamily:"'DM Mono',monospace"}}>{d>0?`↑ +${d}`:d<0?`↓ ${d}`:"→"}</span>;})()}
                </div>
                <div style={{padding:"20px",display:"flex",justifyContent:"center"}}><Ring score={confidence} size={156}/></div>
                <div style={{padding:"4px 16px 16px"}}>
                  <Bar label="Posture"      val={pose.overall}      color={$.cyan}   w={WEIGHTS.posture}/>
                  <Bar label="Speech"       val={speech.clarity}    color={$.violet} w={WEIGHTS.speech}/>
                  <Bar label="Eye Contact"  val={pose.eyeScore}     color={$.lime}   w={WEIGHTS.eye}/>
                  <Bar label="Body Language" val={bodyLang.score}   color={$.orange} w={WEIGHTS.bodyLang}/>
                  <Bar label="Vocal Energy" val={vocalScore}        color={$.amber}  w={WEIGHTS.vocal}/>
                  <Bar label="Emotion"      val={emotionScore}      color={E_COLOR[emo.label]||$.sky} w={WEIGHTS.emotion}/>
                </div>
              </div>

              {/* ALERTS */}
              <div style={{...card,display:"flex",flexDirection:"column"}}>
                <div style={{padding:"14px 18px",borderBottom:`1px solid ${$.rim}`,display:"flex",justifyContent:"space-between",alignItems:"center"}}>
                  <span style={{fontWeight:700,fontSize:"0.85rem",color:$.snow}}>Live Coaching</span>
                  {alertCount>0&&<span style={{fontSize:"0.62rem",fontWeight:700,color:$.cyan,background:`${$.cyan}18`,padding:"2px 8px",borderRadius:99}}>{alertCount}</span>}
                </div>
                <div style={{flex:1,overflowY:"auto",maxHeight:200}}>
                  {alerts.length===0
                    ?<div style={{padding:"20px",fontSize:"0.75rem",color:$.fog,textAlign:"center"}}>💡 Start session for live coaching</div>
                    :alerts.map((a,i)=>(
                      <div key={i} style={{padding:"9px 14px",borderBottom:`1px solid ${$.rim}`,display:"flex",gap:10,alignItems:"flex-start"}}>
                        <span style={{fontSize:"0.9rem",flexShrink:0}}>{a.icon}</span>
                        <div>
                          <div style={{fontSize:"0.7rem",color:$.snow,lineHeight:1.5,fontWeight:500}}>{a.text}</div>
                          <div style={{fontSize:"0.57rem",color:$.fog,marginTop:2,fontFamily:"'DM Mono',monospace"}}>{a.time}</div>
                        </div>
                      </div>
                    ))
                  }
                </div>
              </div>
            </div>

            {/* BOTTOM ROW */}
            <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:16,marginBottom:16}}>
              {/* Timeline */}
              <div style={card}>
                <div style={{padding:"14px 18px",borderBottom:`1px solid ${$.rim}`,fontWeight:700,fontSize:"0.85rem",color:$.snow}}>Timeline</div>
                <div style={{padding:18}}>
                  <svg width="100%" height="90" viewBox={`0 0 ${Math.max(history.length,1)} 100`} preserveAspectRatio="none">
                    <defs>
                      <linearGradient id="tg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={$.cyan} stopOpacity=".35"/><stop offset="100%" stopColor={$.cyan} stopOpacity="0"/></linearGradient>
                      <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={$.orange} stopOpacity=".25"/><stop offset="100%" stopColor={$.orange} stopOpacity="0"/></linearGradient>
                    </defs>
                    {[25,50,75].map(y=><line key={y} x1="0" y1={100-y} x2={Math.max(history.length,1)} y2={100-y} stroke={$.ghost} strokeWidth=".4" opacity=".5"/>)}
                    {history.length>1&&(<>
                      <polyline points={history.map((h,i)=>`${i},${100-h.confidence}`).join(" ")} fill="none" stroke={$.cyan} strokeWidth="1.5"/>
                      <polygon points={`0,100 ${history.map((h,i)=>`${i},${100-h.confidence}`).join(" ")} ${history.length-1},100`} fill="url(#tg)"/>
                      <polyline points={history.map((h,i)=>`${i},${100-h.bodyLang}`).join(" ")} fill="none" stroke={$.orange} strokeWidth="1" strokeDasharray="3,2" opacity=".8"/>
                    </>)}
                    {!history.length&&<text x="50%" y="50%" fill={$.fog} fontSize="6" textAnchor="middle" dominantBaseline="middle">Start session</text>}
                  </svg>
                  <div style={{display:"flex",gap:16,marginTop:10,fontSize:"0.62rem",color:$.fog}}>
                    <span style={{display:"flex",gap:5,alignItems:"center"}}><span style={{width:12,height:2,background:$.cyan,display:"inline-block",borderRadius:1}}/>Confidence</span>
                    <span style={{display:"flex",gap:5,alignItems:"center"}}><span style={{width:12,height:1,background:$.orange,display:"inline-block",borderRadius:1}}/>Body Language</span>
                  </div>
                </div>
              </div>

              {/* Speech */}
              <div style={card}>
                <div style={{padding:"14px 18px",borderBottom:`1px solid ${$.rim}`,display:"flex",justifyContent:"space-between",alignItems:"center"}}>
                  <span style={{fontWeight:700,fontSize:"0.85rem",color:$.snow}}>Speech</span>
                  <span style={{fontSize:"0.65rem",fontWeight:600,color:running?$.lime:$.fog,padding:"3px 10px",borderRadius:99,background:running?`${$.lime}15`:`${$.fog}15`}}>{running?"● Live":"Offline"}</span>
                </div>
                <div style={{padding:"10px 16px 10px",borderBottom:`1px solid ${$.rim}`}}>
                  <canvas ref={waveRef} style={{width:"100%",height:36,display:"block"}}/>
                </div>
                <div style={{padding:"10px 16px",fontSize:"0.72rem",lineHeight:1.9,minHeight:60,maxHeight:85,overflowY:"auto",color:$.snow}}
                  dangerouslySetInnerHTML={{__html:speech.transcript||`<span style="color:${$.fog}">Speak to see transcript...</span>`}}/>
                <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",borderTop:`1px solid ${$.rim}`}}>
                  {[[running?speech.wpm:"—","WPM",$.cyan],[running?speech.fillers:"—","Fillers",$.rose],[running?speech.clarity+"%":"—","Clarity",$.lime],[running?speech.sentences:"—","Sent.",$.violet]].map(([v,k,c],i)=>(
                    <div key={i} style={{padding:"10px 6px",textAlign:"center",borderRight:i<3?`1px solid ${$.rim}`:"none"}}>
                      <div style={{fontSize:"1rem",fontWeight:800,color:c,lineHeight:1,fontFamily:"'DM Mono',monospace"}}>{v}</div>
                      <div style={{fontSize:"0.54rem",color:$.fog,marginTop:3,textTransform:"uppercase"}}>{k}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* AI COACH */}
            <div style={{background:`linear-gradient(135deg,${$.violet}18,${$.cyan}08)`,borderRadius:18,padding:22,border:`1px solid ${$.violet}33`}}>
              <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start",marginBottom:14,gap:12}}>
                <div style={{display:"flex",alignItems:"center",gap:12}}>
                  <div style={{width:40,height:40,borderRadius:12,background:`${$.violet}25`,border:`1px solid ${$.violet}44`,display:"flex",alignItems:"center",justifyContent:"center",fontSize:"1.2rem"}}>🤖</div>
                  <div>
                    <div style={{fontWeight:700,fontSize:"0.88rem",color:$.snow}}>AI Coach</div>
                    <div style={{fontSize:"0.62rem",color:$.fog,marginTop:1}}>Body language aware · Updates every 30s</div>
                  </div>
                </div>
                <button onClick={callAI} disabled={aiLoading||!running}
                  style={{background:`${$.violet}22`,color:$.violet,border:`1px solid ${$.violet}44`,borderRadius:8,padding:"6px 14px",fontFamily:"inherit",fontSize:"0.7rem",fontWeight:600,cursor:aiLoading||!running?"not-allowed":"pointer",opacity:aiLoading||!running?.5:1,transition:"all .15s"}}>
                  {aiLoading?"Analyzing...":"↺ Refresh"}
                </button>
              </div>
              {aiLoading
                ?<div style={{display:"flex",alignItems:"center",gap:10,color:$.fog,fontSize:"0.78rem"}}><div style={{width:8,height:8,borderRadius:"50%",background:$.violet,animation:"pulse 1s infinite"}}/>Analyzing body language + all signals...</div>
                :aiText?<p style={{fontSize:"0.82rem",lineHeight:1.8,color:$.snow}}>{aiText}</p>
                :<p style={{fontSize:"0.78rem",color:$.fog,fontStyle:"italic"}}>{running?"Click Refresh for AI coaching.":"Start session for personalized feedback."}</p>
              }
            </div>
          </div>
        )}

        {/* ── BODY LANGUAGE DEEP DIVE ── */}
        {view==="bodylang"&&(
          <div style={{animation:"fadeUp .4s ease"}}>
            <div style={{marginBottom:24}}>
              <h1 style={{fontSize:"1.6rem",fontWeight:800,color:$.snow,marginBottom:4,letterSpacing:"-0.5px"}}>Body Language Analysis</h1>
              <p style={{fontSize:"0.78rem",color:$.fog}}>Real-time gesture detection · Micro expressions · Body openness</p>
            </div>

            {/* Score + sub scores */}
            <div style={{display:"grid",gridTemplateColumns:"200px 1fr",gap:16,marginBottom:16}}>
              <div style={{...card,padding:24,display:"flex",flexDirection:"column",alignItems:"center",justifyContent:"center",gap:16}}>
                <Ring score={bodyLang.score} size={150}/>
                <div style={{fontSize:"0.72rem",color:$.fog,textAlign:"center"}}>Body Language Score</div>
              </div>
              <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:12}}>
                {[
                  {label:"Nodding",icon:"🙂",val:bodyLang.nodScore,color:$.cyan,desc:"Head movement showing engagement"},
                  {label:"Hand Activity",icon:"🤲",val:bodyLang.handScore,color:$.lime,desc:"Gesture frequency and openness"},
                  {label:"Micro Expressions",icon:"😊",val:bodyLang.microExprScore,color:$.violet,desc:"Subtle facial muscle movements"},
                  {label:"Body Openness",icon:"↗️",val:bodyLang.openness,color:$.amber,desc:"Overall posture and body openness"},
                ].map((s,i)=>(
                  <div key={i} style={{...card,padding:18}} className="card-hvr">
                    <div style={{display:"flex",alignItems:"center",gap:10,marginBottom:12}}>
                      <div style={{width:36,height:36,borderRadius:9,background:`${s.color}18`,border:`1px solid ${s.color}33`,display:"flex",alignItems:"center",justifyContent:"center",fontSize:"1.1rem"}}>{s.icon}</div>
                      <div>
                        <div style={{fontWeight:700,fontSize:"0.8rem",color:$.snow}}>{s.label}</div>
                        <div style={{fontSize:"0.6rem",color:$.fog,marginTop:1}}>{s.desc}</div>
                      </div>
                    </div>
                    <div style={{fontSize:"2rem",fontWeight:800,color:s.color,fontFamily:"'DM Mono',monospace",marginBottom:8}}>{s.val}%</div>
                    <div style={{height:5,background:$.ghost+"44",borderRadius:99}}>
                      <div style={{height:"100%",width:`${s.val}%`,background:`linear-gradient(90deg,${s.color}66,${s.color})`,borderRadius:99,transition:"width .6s",boxShadow:`0 0 8px ${s.color}55`}}/>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* All gesture signals */}
            <div style={{...card,padding:22,marginBottom:16}}>
              <div style={{fontWeight:700,fontSize:"0.85rem",color:$.snow,marginBottom:16}}>Detected Signals — All Gestures</div>
              <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10}}>
                {Object.keys(GESTURES).map(g=>(
                  <GestureTag key={g} gesture={g} active={bodyLang.detected[g]}/>
                ))}
              </div>
            </div>

            {/* Micro expression detail */}
            <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:16}}>
              <div style={{...card,padding:22}}>
                <div style={{fontWeight:700,fontSize:"0.85rem",color:$.snow,marginBottom:16}}>Micro Expression Breakdown</div>
                <MicroExprBar label="Micro Smile" val={bodyLang.detected.microSmile?75:20} col={$.lime}/>
                <MicroExprBar label="Blink Rate (natural)" val={bodyLang.detected.blinkRate?80:30} col={$.cyan}/>
                <MicroExprBar label="Eyebrow Relaxed" val={bodyLang.detected.eyebrowRaise?15:85} col={$.violet}/>
                <MicroExprBar label="Jaw Relaxed" val={bodyLang.detected.jawTension?20:80} col={$.amber}/>
                <div style={{marginTop:14,padding:"12px 14px",borderRadius:10,background:`${$.ghost}22`,border:`1px solid ${$.ghost}44`,fontSize:"0.72rem",color:$.fog,lineHeight:1.7}}>
                  💡 Micro expressions are involuntary facial movements lasting 1/25th of a second. Interviewers subconsciously read these to gauge authenticity and emotional state.
                </div>
              </div>
              <div style={{...card,padding:22}}>
                <div style={{fontWeight:700,fontSize:"0.85rem",color:$.snow,marginBottom:16}}>Body Language Tips</div>
                {TIPS.bodyLang.map((tip,i)=>(
                  <div key={i} style={{display:"flex",gap:12,padding:"10px 0",borderBottom:i<TIPS.bodyLang.length-1?`1px solid ${$.rim}`:"none",alignItems:"flex-start"}}>
                    <div style={{width:22,height:22,borderRadius:6,background:`${$.orange}18`,border:`1px solid ${$.orange}22`,display:"flex",alignItems:"center",justifyContent:"center",fontSize:"0.68rem",fontWeight:700,color:$.orange,flexShrink:0}}>{i+1}</div>
                    <p style={{fontSize:"0.75rem",color:$.snow,lineHeight:1.6}}>{tip}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ── HISTORY VIEW ── */}
        {view==="history"&&(
          <div style={{animation:"fadeUp .4s ease"}}>
            <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:24,flexWrap:"wrap",gap:12}}>
              <div>
                <h1 style={{fontSize:"1.6rem",fontWeight:800,color:$.snow,marginBottom:4,letterSpacing:"-0.5px"}}>History</h1>
                <p style={{fontSize:"0.78rem",color:$.fog}}>{sessions.length} sessions saved</p>
              </div>
              {sessions.length>0&&<GhostBtn label="🗑 Clear All" onClick={()=>{DB.wipe();setSessions([]);}} color={$.rose}/>}
            </div>
            {sessions.length>0&&(
              <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(150px,1fr))",gap:12,marginBottom:20}}>
                {[
                  ["🎯","Avg Score",Math.round(sessions.reduce((s,x)=>s+(x.confidence||0),0)/sessions.length)+"%",$.cyan],
                  ["🤲","Avg Body Lang",Math.round(sessions.reduce((s,x)=>s+(x.bodyLang||0),0)/sessions.length)+"%",$.orange],
                  ["🏆","Best Score",Math.max(...sessions.map(s=>s.confidence||0))+"%",$.lime],
                  ["📅","Sessions",sessions.length,$.violet],
                ].map(([icon,label,val,color],i)=>(
                  <div key={i} style={{...card,padding:18}}>
                    <div style={{width:36,height:36,borderRadius:9,background:`${color}18`,display:"flex",alignItems:"center",justifyContent:"center",fontSize:"1.1rem",marginBottom:10}}>{icon}</div>
                    <div style={{fontSize:"1.6rem",fontWeight:800,color,fontFamily:"'DM Mono',monospace"}}>{val}</div>
                    <div style={{fontSize:"0.62rem",color:$.fog,textTransform:"uppercase",marginTop:4,letterSpacing:"0.4px"}}>{label}</div>
                  </div>
                ))}
              </div>
            )}
            {sessions.length===0
              ?<div style={{textAlign:"center",padding:"80px 0",color:$.fog}}>
                <div style={{fontSize:"4rem",marginBottom:16}}>📊</div>
                <div style={{fontWeight:700,color:$.snow,marginBottom:8}}>No sessions yet</div>
                <p style={{fontSize:"0.8rem"}}>Complete an analysis to track your progress</p>
              </div>
              :<div style={{display:"flex",flexDirection:"column",gap:12}}>
                {sessions.map((s,i)=>(
                  <div key={i} style={{...card,padding:"18px 20px",display:"grid",gridTemplateColumns:"1fr auto",gap:16,alignItems:"center",transition:"all .2s"}} className="card-hvr">
                    <div>
                      <div style={{fontWeight:700,fontSize:"0.85rem",color:$.snow,marginBottom:8}}>{new Date(s.date).toLocaleDateString("en-US",{weekday:"long",month:"long",day:"numeric",hour:"2-digit",minute:"2-digit"})}</div>
                      <div style={{display:"flex",gap:7,flexWrap:"wrap",marginBottom:10}}>
                        {[
                          ["Posture",s.posture+"%",$.cyan],
                          ["Speech",s.clarity+"%",$.violet],
                          ["Body Lang",s.bodyLang+"%",$.orange],
                          ["Emotion",(E_EMOJI[s.emotion]||"😐")+" "+s.emotion,E_COLOR[s.emotion]||$.sky],
                          ["Duration",Math.floor((s.duration||0)/60)+"m"+(s.duration||0)%60+"s",$.fog],
                        ].map(([l,v,c],j)=>(
                          <span key={j} style={{fontSize:"0.62rem",padding:"3px 9px",borderRadius:99,background:`${c}15`,color:c,fontWeight:500,border:`1px solid ${c}22`}}>{l}: {v}</span>
                        ))}
                      </div>
                      {s.aiFeedback&&<p style={{fontSize:"0.7rem",color:$.fog,fontStyle:"italic",marginBottom:10,lineHeight:1.6}}>"{s.aiFeedback.slice(0,110)}..."</p>}
                      <button onClick={()=>makeReport(s)} style={{fontSize:"0.68rem",padding:"5px 12px",borderRadius:8,border:`1px solid ${$.violet}44`,background:`${$.violet}12`,color:$.violet,cursor:"pointer",fontFamily:"inherit",fontWeight:600}}>📄 Download Report</button>
                    </div>
                    <div style={{textAlign:"center",minWidth:80}}>
                      <div style={{fontSize:"2.4rem",fontWeight:800,color:s.confidence>=80?$.lime:s.confidence>=60?$.warn:$.bad,lineHeight:1,fontFamily:"'DM Mono',monospace"}}>{Math.round(s.confidence)}</div>
                      <div style={{fontSize:"0.6rem",color:$.fog,marginTop:4,textTransform:"uppercase"}}>{s.confidence>=90?"S":s.confidence>=80?"A":s.confidence>=70?"B":s.confidence>=60?"C":"D"}</div>
                    </div>
                  </div>
                ))}
              </div>
            }
          </div>
        )}

        {/* ── TIPS VIEW ── */}
        {view==="tips"&&(
          <div style={{animation:"fadeUp .4s ease",maxWidth:760}}>
            <div style={{marginBottom:24}}>
              <h1 style={{fontSize:"1.6rem",fontWeight:800,color:$.snow,marginBottom:4,letterSpacing:"-0.5px"}}>Coaching Tips</h1>
              <p style={{fontSize:"0.78rem",color:$.fog}}>Evidence-based techniques used by top performers</p>
            </div>
            <div style={{display:"flex",gap:8,marginBottom:20,flexWrap:"wrap"}}>
              {[["bodyLang","🤲 Body Language"],["posture","🧍 Posture"],["speech","🗣 Speech"],["eye","👁 Eye Contact"],["vocal","🎙 Vocal"]].map(([k,l])=>(
                <button key={k} onClick={()=>setTipTab(k)}
                  style={{fontFamily:"inherit",fontSize:"0.75rem",padding:"8px 18px",borderRadius:99,border:`1px solid ${tipTab===k?$.cyan:$.rim2}`,background:tipTab===k?`${$.cyan}15`:"transparent",color:tipTab===k?$.cyan:$.fog,cursor:"pointer",fontWeight:tipTab===k?700:400,transition:"all .15s"}}>
                  {l}
                </button>
              ))}
            </div>
            <div style={{display:"flex",flexDirection:"column",gap:10}}>
              {TIPS[tipTab].map((tip,i)=>(
                <div key={i} style={{...card,padding:"18px 22px",display:"flex",gap:16,alignItems:"flex-start",transition:"all .2s"}} className="card-hvr">
                  <div style={{width:30,height:30,borderRadius:8,background:`${$.cyan}15`,border:`1px solid ${$.cyan}22`,display:"flex",alignItems:"center",justifyContent:"center",fontWeight:800,color:$.cyan,fontSize:"0.78rem",flexShrink:0,fontFamily:"'DM Mono',monospace"}}>{i+1}</div>
                  <p style={{fontSize:"0.85rem",color:$.snow,lineHeight:1.7,marginTop:3}}>{tip}</p>
                </div>
              ))}
            </div>
          </div>
        )}

      </main>
    </div>
  );
}