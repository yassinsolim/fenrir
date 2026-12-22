#include "server/web_ui.hpp"

namespace fenrir::web {
namespace {

// Kept below 64 KiB: the longest string literal C++ compilers must accept.
constexpr std::string_view kChatPage = R"FENRIR_UI(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, interactive-widget=resizes-content">
<meta name="theme-color" content="#000000">
<meta name="color-scheme" content="dark">
<link rel="icon" href="data:,">
<title>Fenrir</title>
<style>
:root{--bg:#000;--panel:#0b0d10;--raise:#12151a;--line:#1f242c;--text:#e7eaee;--mute:#8a94a3;--acc:#7cc4ff;--acc2:#3d8bfd;--ok:#3ddc84;--warn:#ffb547;--bad:#ff6b6b;--r:14px;--tap:44px;
--mono:ui-monospace,SFMono-Regular,"Roboto Mono",Menlo,Consolas,monospace;--sans:system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans",sans-serif}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:16px/1.5 var(--sans);-webkit-text-size-adjust:100%;-webkit-tap-highlight-color:transparent}
button,input,textarea{font:inherit;color:inherit}
button{cursor:pointer;touch-action:manipulation}
.app{display:grid;grid-template-rows:auto 1fr auto;height:100vh;height:100dvh}
header{display:flex;align-items:center;gap:8px;padding:8px max(12px,env(safe-area-inset-right)) 8px max(12px,env(safe-area-inset-left));padding-top:max(8px,env(safe-area-inset-top));border-bottom:1px solid var(--line);background:rgba(0,0,0,.85);backdrop-filter:blur(10px);position:relative;z-index:2}
.brand{display:flex;align-items:center;gap:8px;font-weight:700;letter-spacing:.3px;margin-right:auto;min-width:0}
.brand svg{flex:none}
.pill{display:flex;align-items:center;gap:8px;min-width:0;max-width:52vw;height:36px;padding:0 12px;border-radius:999px;border:1px solid var(--line);background:var(--panel);font-size:13px;color:var(--mute)}
.pill b{color:var(--text);font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pill .be{white-space:nowrap}
.dot{width:9px;height:9px;border-radius:50%;background:var(--mute);flex:none}
.dot.loaded{background:var(--ok);box-shadow:0 0 8px var(--ok)}
.dot.loading{background:var(--warn);animation:pulse 1s infinite}
.dot.offline{background:var(--bad)}
@keyframes pulse{50%{opacity:.3}}
.icon-btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;min-width:var(--tap);height:var(--tap);padding:0 10px;border-radius:12px;border:1px solid var(--line);background:var(--panel);font-size:14px}
.icon-btn:hover{border-color:#2d3440}
.icon-btn:disabled{opacity:.45;cursor:default}
.icon-btn.on{color:var(--ok);border-color:#1d4a30}
.icon-btn svg{width:20px;height:20px}
main{overflow-y:auto;overscroll-behavior:contain;scroll-behavior:smooth}
.thread{max-width:860px;margin:0 auto;padding:16px max(12px,env(safe-area-inset-right)) 24px max(12px,env(safe-area-inset-left))}
.empty{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;min-height:50vh;color:var(--mute);gap:6px;padding:16px}
.empty h1{margin:8px 0 0;font-size:22px;color:var(--text)}
.empty p{margin:0;max-width:420px}
.msg{display:flex;flex-direction:column;margin:14px 0}
.msg.user{align-items:flex-end}
.msg.user .bubble{background:linear-gradient(180deg,#14324f,#0f2740);border:1px solid #1d4468;border-radius:var(--r) var(--r) 4px var(--r);padding:10px 14px;max-width:min(88%,640px);white-space:pre-wrap;overflow-wrap:anywhere}
.msg.assistant .bubble{padding:2px 2px;max-width:100%;overflow-wrap:anywhere}
.bubble>:first-child{margin-top:0}.bubble>:last-child{margin-bottom:0}
.bubble p{margin:.55em 0}
.bubble h3,.bubble h4,.bubble h5,.bubble h6{margin:1em 0 .4em;line-height:1.3}
.bubble h3{font-size:1.2em}.bubble h4{font-size:1.08em}.bubble h5,.bubble h6{font-size:1em}
.bubble ul,.bubble ol{margin:.5em 0;padding-left:1.4em}
.bubble li{margin:.2em 0}
.bubble a{color:var(--acc)}
.bubble blockquote{margin:.6em 0;padding:.2em .9em;border-left:3px solid var(--line);color:var(--mute)}
.bubble hr{border:0;border-top:1px solid var(--line);margin:1em 0}
.bubble code{font:.9em var(--mono);background:var(--raise);border:1px solid var(--line);border-radius:6px;padding:.08em .35em}
.bubble table{border-collapse:collapse;margin:.6em 0;display:block;overflow-x:auto;max-width:100%}
.bubble th,.bubble td{border:1px solid var(--line);padding:6px 10px;text-align:left}
.bubble th{background:var(--raise)}
.code{margin:.7em 0;border:1px solid var(--line);border-radius:12px;background:var(--panel);overflow:hidden}
.code-h{display:flex;align-items:center;justify-content:space-between;padding:2px 4px 2px 12px;background:var(--raise);border-bottom:1px solid var(--line);font:12px var(--mono);color:var(--mute)}
.code pre{margin:0;padding:12px;overflow-x:auto;font:13.5px/1.5 var(--mono)}
.code pre code{background:none;border:0;padding:0;font:inherit}
.copy{height:34px;min-width:64px;padding:0 10px;border-radius:8px;border:0;background:transparent;color:var(--mute);font-size:12px}
.copy:hover{color:var(--text);background:#1b2028}
.copy.done{color:var(--ok)}
.meta{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-top:8px;font-size:12px;color:var(--mute)}
.badge{display:inline-flex;align-items:center;gap:4px;height:24px;padding:0 8px;border-radius:999px;background:var(--panel);border:1px solid var(--line);font-family:var(--mono);white-space:nowrap}
.badge.fast{color:var(--acc);border-color:#1d3a55}
.badge.warn{color:var(--warn)}
.meta .copy{height:28px;min-width:0}
.err{margin-top:8px;padding:8px 12px;border-radius:10px;border:1px solid #5a2328;background:#1d0b0d;color:#ffb3b3;font-size:14px}
.dots{display:inline-flex;gap:5px;padding:10px 2px}
.dots i{width:7px;height:7px;border-radius:50%;background:var(--mute);animation:blink 1.2s infinite}
.dots i:nth-child(2){animation-delay:.2s}.dots i:nth-child(3){animation-delay:.4s}
@keyframes blink{0%,80%,100%{opacity:.2}40%{opacity:1}}
.caret::after{content:"";display:inline-block;width:.5em;height:1em;margin-left:2px;vertical-align:-.15em;background:var(--acc);animation:blink 1s infinite}
footer{border-top:1px solid var(--line);background:rgba(0,0,0,.9);padding:10px max(12px,env(safe-area-inset-right)) max(10px,env(safe-area-inset-bottom)) max(12px,env(safe-area-inset-left))}
.composer{max-width:860px;margin:0 auto;display:flex;align-items:flex-end;gap:8px}
.composer textarea{flex:1;min-height:var(--tap);max-height:40vh;resize:none;padding:10px 14px;border-radius:22px;border:1px solid var(--line);background:var(--panel);outline:none;line-height:1.4}
.composer textarea:focus{border-color:var(--acc2)}
.send{width:var(--tap);height:var(--tap);border-radius:50%;border:0;background:var(--acc2);color:#fff;display:inline-flex;align-items:center;justify-content:center;flex:none}
.send.stop{background:var(--bad)}
.send:disabled{opacity:.4}
.send svg{width:20px;height:20px}
.hint{max-width:860px;margin:6px auto 0;font-size:11.5px;color:var(--mute);text-align:center}
.scrim{position:fixed;inset:0;background:rgba(0,0,0,.6);opacity:0;pointer-events:none;transition:opacity .2s;z-index:5}
.scrim.open{opacity:1;pointer-events:auto}
.drawer{position:fixed;top:0;right:0;bottom:0;width:min(380px,92vw);background:var(--panel);border-left:1px solid var(--line);transform:translateX(105%);transition:transform .22s ease;z-index:6;display:flex;flex-direction:column;padding-top:env(safe-area-inset-top)}
.drawer.open{transform:none}
.drawer-h{display:flex;align-items:center;justify-content:space-between;padding:10px 12px 10px 16px;border-bottom:1px solid var(--line);font-weight:600}
.drawer-b{overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:18px;padding-bottom:max(16px,env(safe-area-inset-bottom))}
.field label{display:flex;justify-content:space-between;font-size:13px;color:var(--mute);margin-bottom:6px}
.field label output{font-family:var(--mono);color:var(--text)}
.field textarea,.field input[type=number]{width:100%;padding:10px 12px;border-radius:10px;border:1px solid var(--line);background:var(--bg);outline:none}
.field textarea{min-height:96px;resize:vertical}
.field textarea:focus,.field input:focus{border-color:var(--acc2)}
input[type=range]{width:100%;height:var(--tap);accent-color:var(--acc2);margin:0}
.danger{height:var(--tap);border-radius:12px;border:1px solid #5a2328;background:#1d0b0d;color:#ffb3b3}
.small{font-size:12px;color:var(--mute);margin:0}
.toast{position:fixed;left:50%;bottom:calc(90px + env(safe-area-inset-bottom));transform:translateX(-50%) translateY(20px);width:max-content;max-width:min(92vw,560px);text-align:center;background:var(--raise);border:1px solid var(--line);padding:8px 14px;border-radius:18px;font-size:13px;opacity:0;transition:all .2s;pointer-events:none;z-index:9}
.toast.show{opacity:1;transform:translateX(-50%)}
@media (max-width:560px){.brand span,.btn-label,.pill .be{display:none}.pill{max-width:46vw}}
@media (max-height:520px){header{padding-top:4px;padding-bottom:4px}.thread{padding-top:8px}.hint{display:none}footer{padding-top:6px;padding-bottom:max(6px,env(safe-area-inset-bottom))}.empty{min-height:30vh}.empty svg{display:none}}
@media (min-width:900px){.drawer{width:400px}}
</style>
</head>
<body>
<div class="app">
<header>
  <div class="brand">
    <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7cc4ff"/><stop offset="1" stop-color="#3d8bfd"/></linearGradient></defs><path fill="url(#g)" d="M4 4l7 6h10l7-6-2 12-10 12L6 16z"/><path fill="#000" d="M11 15l3 2-3 1zm10 0l-3 2 3 1z"/></svg>
    <span>Fenrir</span>
  </div>
  <button class="pill" id="pill" title="Refresh status"><i class="dot" id="dot"></i><b id="model">connecting</b><span class="be" id="backend"></span></button>
  <button class="icon-btn" id="power" title="Load the model now" disabled><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3v9"/><path d="M6.3 6.3a8 8 0 1 0 11.4 0"/></svg><span class="btn-label" id="power-label">Load</span></button>
  <button class="icon-btn" id="open-settings" title="Settings" aria-controls="drawer"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/></svg></button>
</header>
<main id="scroller"><div class="thread" id="thread"></div></main>
<footer>
  <form class="composer" id="composer">
    <textarea id="input" rows="1" placeholder="Message Fenrir" autocomplete="off" enterkeyhint="send"></textarea>
    <button class="send" id="send" type="submit" title="Send"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M3.4 20.4 21 12 3.4 3.6 3.4 10l12.6 2-12.6 2z"/></svg></button>
  </form>
  <div class="hint">Runs entirely on this device. Enter sends, Shift+Enter adds a line.</div>
</footer>
</div>
<div class="scrim" id="scrim"></div>
<aside class="drawer" id="drawer" aria-label="Settings">
  <div class="drawer-h">Settings<button class="icon-btn" id="close-settings" title="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6 6 18"/></svg></button></div>
  <div class="drawer-b">
    <div class="field"><label for="system">System prompt</label><textarea id="system" placeholder="You are a helpful assistant."></textarea></div>
    <div class="field"><label for="temperature">Temperature <output id="temperature-v"></output></label><input type="range" id="temperature" min="0" max="2" step="0.05"><p class="small">0 is greedy and deterministic.</p></div>
    <div class="field"><label for="top_p">Top-P <output id="top_p-v"></output></label><input type="range" id="top_p" min="0.05" max="1" step="0.01"></div>
    <div class="field"><label for="max_tokens">Max tokens</label><input type="number" id="max_tokens" min="1" step="1" inputmode="numeric" placeholder="until the context is full"></div>
    <button class="danger" id="clear">Clear chat</button>
    <p class="small" id="about"></p>
  </div>
</aside>
<div class="toast" id="toast"></div>
<script>
"use strict";
const $=id=>document.getElementById(id);
const DEFAULTS={system:"",temperature:0.7,top_p:0.95,max_tokens:""};
const load=(k,d)=>{try{const v=JSON.parse(localStorage.getItem(k));return v==null?d:v}catch(e){return d}};
const store=(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v))}catch(e){}};
const cfg=Object.assign({},DEFAULTS,load("fenrir.settings",{}));
const S={messages:load("fenrir.chat",[]).filter(m=>m&&m.role&&typeof m.content==="string"),ctrl:null,model:"",backend:"",ctx:0,loaded:false,loading:false,online:false};

function esc(s){return s.replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c])}
function inline(s){
  return esc(s).split(/(`[^`\n]+`)/g).map((p,i)=>i%2?"<code>"+p.slice(1,-1)+"</code>":p
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/\*\*([^*\n]+)\*\*/g,"<strong>$1</strong>").replace(/__([^_\n]+)__/g,"<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\s][^*\n]*)\*(?![*\w])/g,"$1<em>$2</em>")
    .replace(/~~([^~\n]+)~~/g,"<del>$1</del>")).join("");
}
function codeBlock(code,lang){
  return '<div class="code"><div class="code-h"><span>'+esc(lang||"text")+'</span><button class="copy" data-copy="code" type="button">Copy</button></div><pre><code>'+esc(code)+"</code></pre></div>";
}
const SEP=/^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
const cells=l=>l.trim().replace(/^\||\|$/g,"").split("|").map(c=>c.trim());
function md(src){
  const L=src.replace(/\r/g,"").split("\n"),out=[];let para=[],list=null,quote=[];
  const fp=()=>{if(para.length){out.push("<p>"+para.map(inline).join("<br>")+"</p>");para=[]}};
  const fl=()=>{if(list){out.push("<"+list.t+">"+list.items.map(x=>"<li>"+x.map(inline).join("<br>")+"</li>").join("")+"</"+list.t+">");list=null}};
  const fq=()=>{if(quote.length){out.push("<blockquote>"+md(quote.join("\n"))+"</blockquote>");quote=[]}};
  const flush=()=>{fp();fl();fq()};
  for(let i=0;i<L.length;i++){
    const l=L[i];let m;
    if((m=l.match(/^\s*(`{3,}|~{3,})\s*([\w+#.-]*)/))){
      flush();const code=[];i++;
      while(i<L.length&&!L[i].trim().startsWith(m[1]))code.push(L[i++]);
      out.push(codeBlock(code.join("\n"),m[2]));continue;
    }
    if(!l.trim()){flush();continue}
    if((m=l.match(/^\s*>\s?(.*)$/))){fp();fl();quote.push(m[1]);continue}
    fq();
    if((m=l.match(/^(#{1,6})\s+(.*?)\s*#*$/))){fp();fl();const n=Math.min(m[1].length+2,6);out.push("<h"+n+">"+inline(m[2])+"</h"+n+">");continue}
    if(/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)){fp();fl();out.push("<hr>");continue}
    if(l.includes("|")&&i+1<L.length&&SEP.test(L[i+1])){
      fp();fl();const head=cells(l);i++;const rows=[];
      while(i+1<L.length&&L[i+1].includes("|")&&L[i+1].trim())rows.push(cells(L[++i]));
      out.push("<table><thead><tr>"+head.map(c=>"<th>"+inline(c)+"</th>").join("")+"</tr></thead><tbody>"+rows.map(r=>"<tr>"+r.map(c=>"<td>"+inline(c)+"</td>").join("")+"</tr>").join("")+"</tbody></table>");continue;
    }
    if((m=l.match(/^\s*([-*+]|\d{1,9}[.)])\s+(.*)$/))){
      fp();const t=/\d/.test(m[1])?"ol":"ul";
      if(list&&list.t!==t)fl();
      if(!list)list={t,items:[]};
      list.items.push([m[2]]);continue;
    }
    if(list&&/^\s{2,}\S/.test(l)){list.items[list.items.length-1].push(l.trim());continue}
    fl();para.push(l);
  }
  flush();return out.join("");
}

const thread=$("thread"),scroller=$("scroller"),input=$("input"),sendBtn=$("send");
const SEND_ICON=sendBtn.innerHTML,STOP_ICON='<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';
function toast(t,ms){const e=$("toast");e.textContent=t;e.classList.add("show");clearTimeout(toast.t);toast.t=setTimeout(()=>e.classList.remove("show"),ms||1800)}
function nearBottom(){return scroller.scrollHeight-scroller.scrollTop-scroller.clientHeight<120}
function toBottom(force){if(force||nearBottom())scroller.scrollTop=scroller.scrollHeight}
function save(){store("fenrir.chat",S.messages.filter(m=>!m.pending).map(({role,content,meta,error,stopped,finish})=>({role,content,meta,error,stopped,finish})))}
const fmt=(v,d)=>v==null||!isFinite(v)?"-":v>=100?Math.round(v).toString():v.toFixed(d);

function metaHtml(m){
  if(m.pending||(!m.content&&!m.error&&!m.stopped))return "";
  const t=(m.meta&&m.meta.timings)||null,b=[];
  if(t){
    b.push('<span class="badge" title="prompt evaluation">prefill '+fmt(t.prompt_per_second,1)+" tok/s</span>");
    b.push('<span class="badge fast" title="generation">decode '+fmt(t.predicted_per_second,1)+" tok/s</span>");
    const n=m.meta.tokens!=null?m.meta.tokens:t.predicted_n;
    b.push('<span class="badge" title="generated tokens">'+n+" tok</span>");
    if(t.cache_n>0)b.push('<span class="badge" title="prompt tokens reused from the KV cache">'+t.cache_n+" cached</span>");
  }
  if(m.meta&&m.meta.elapsed)b.push('<span class="badge">'+m.meta.elapsed.toFixed(1)+" s</span>");
  if(m.stopped)b.push('<span class="badge warn">stopped</span>');
  if(m.finish==="length")b.push('<span class="badge warn" title="raise Max tokens or clear the chat">length limit</span>');
  if(m.content)b.push('<button class="copy" data-copy="reply" type="button">Copy</button>');
  return b.join("");
}
function paint(m){
  const bubble=m.el.firstChild;
  if(m.role==="user"){bubble.textContent=m.content;return}
  bubble.innerHTML=m.content?md(m.content):(m.pending?'<span class="dots"><i></i><i></i><i></i></span>':"");
  bubble.classList.toggle("caret",!!(m.pending&&m.content));
  if(m.error)bubble.insertAdjacentHTML("beforeend",'<div class="err">'+esc(m.error)+"</div>");
  m.el.lastChild.innerHTML=metaHtml(m);
}
function add(m){
  const w=document.createElement("div");w.className="msg "+m.role;
  const b=document.createElement("div");b.className="bubble";w.appendChild(b);
  if(m.role==="assistant"){const meta=document.createElement("div");meta.className="meta";w.appendChild(meta)}
  w._msg=m;m.el=w;paint(m);thread.appendChild(w);return m;
}
function renderAll(){
  thread.textContent="";
  if(!S.messages.length){
    thread.innerHTML='<div class="empty"><svg width="56" height="56" viewBox="0 0 32 32" aria-hidden="true"><path fill="#3d8bfd" d="M4 4l7 6h10l7-6-2 12-10 12L6 16z"/><path fill="#000" d="M11 15l3 2-3 1zm10 0l-3 2 3 1z"/></svg><h1>'+esc(S.model||"Fenrir")+"</h1><p>Private, offline chat running on this device"+(S.backend?" ("+esc(S.backend)+")":"")+". The model loads with your first message, or right away with the power button.</p></div>";
    return;
  }
  S.messages.forEach(add);toBottom(true);
}

let frame=0;
function schedule(m){if(!frame)frame=requestAnimationFrame(()=>{frame=0;const stick=nearBottom();paint(m);if(stick)toBottom(true)})}

async function copyText(t){
  try{await navigator.clipboard.writeText(t);return true}catch(e){
    const ta=document.createElement("textarea");ta.value=t;ta.setAttribute("readonly","");ta.style.cssText="position:fixed;top:0;left:0;opacity:0";
    document.body.appendChild(ta);ta.select();let ok=false;try{ok=document.execCommand("copy")}catch(_){}ta.remove();return ok;
  }
}
thread.addEventListener("click",async ev=>{
  const btn=ev.target.closest("[data-copy]");if(!btn)return;
  const text=btn.dataset.copy==="code"?btn.closest(".code").querySelector("code").textContent:btn.closest(".msg")._msg.content;
  const ok=await copyText(text);btn.textContent=ok?"Copied":"Copy failed";btn.classList.toggle("done",ok);
  setTimeout(()=>{btn.textContent="Copy";btn.classList.remove("done")},1500);
});

function setStatus(state){
  const dot=$("dot");dot.className="dot "+state;
  $("model").textContent=S.model||(state==="offline"?"offline":"connecting");
  $("backend").textContent=S.backend?S.backend+(S.ctx?" \u00b7 "+S.ctx+" ctx":"")+" \u00b7 "+(state==="loading"?"loading":state):"";
  $("pill").title=state==="offline"?"Server unreachable":"Model "+(S.loaded?"loaded":"unloaded")+" - tap to refresh";
  const p=$("power");p.classList.toggle("on",S.loaded);p.disabled=state==="offline"||state==="loading"||!!S.ctrl;
  $("power-label").textContent=state==="loading"?"Loading":S.loaded?"Unload":"Load";
  p.title=S.loaded?"Unload the model and free its memory":"Load the model now";
  $("about").textContent=S.model?"Model "+S.model+" on "+S.backend+(S.ctx?", "+S.ctx+"-token context":"")+". Settings are kept in this browser.":"";
}
async function refresh(){
  try{
    const h=await (await fetch("/health",{cache:"no-store"})).json();
    const fresh=!S.model;
    S.online=true;S.loaded=!!h.loaded;S.model=h.model||S.model;S.backend=h.backend||S.backend;
    if(!S.ctx){try{const mm=await (await fetch("/v1/models",{cache:"no-store"})).json();S.ctx=(mm.data&&mm.data[0]&&mm.data[0].context_length)||0}catch(e){}}
    if(fresh&&!S.messages.length)renderAll();
    setStatus(S.loaded?"loaded":S.ctrl||S.loading?"loading":"unloaded");
  }catch(e){S.online=false;S.loaded=false;setStatus("offline")}
}

function setBusy(busy){
  sendBtn.classList.toggle("stop",busy);sendBtn.innerHTML=busy?STOP_ICON:SEND_ICON;sendBtn.title=busy?"Stop":"Send";
  sendBtn.type=busy?"button":"submit";$("power").disabled=busy||S.loading||!S.online;$("clear").disabled=busy;
}

async function send(){
  const text=input.value.trim();if(!text||S.ctrl)return;
  if(!S.messages.length)thread.textContent="";
  input.value="";autosize();
  const history=S.messages.filter(m=>!m.error&&m.content).map(({role,content})=>({role,content}));
  add(S.messages[S.messages.push({role:"user",content:text})-1]);
  const a=add(S.messages[S.messages.push({role:"assistant",content:"",pending:true})-1]);
  toBottom(true);
  const body={stream:true,stream_options:{include_usage:true},messages:[],temperature:+cfg.temperature,top_p:+cfg.top_p};
  if(S.model)body.model=S.model;
  if(cfg.system.trim())body.messages.push({role:"system",content:cfg.system.trim()});
  body.messages.push(...history,{role:"user",content:text});
  const mt=parseInt(cfg.max_tokens,10);if(mt>0)body.max_tokens=mt;
  S.ctrl=new AbortController();setBusy(true);
  if(!S.loaded)setStatus("loading");
  const t0=performance.now();let timings=null,tokens=null;
  try{
    const r=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body),signal:S.ctrl.signal});
    if(!r.ok){let msg=r.status+" "+r.statusText;try{msg=(await r.json()).error.message||msg}catch(e){}throw new Error(msg)}
    if(!S.loaded){S.loaded=true;setStatus("loaded")}
    const reader=r.body.getReader(),dec=new TextDecoder();let buf="";
    for(;;){
      const {done,value}=await reader.read();if(done)break;
      buf+=dec.decode(value,{stream:true});let k;
      while((k=buf.indexOf("\n\n"))>=0){
        const ev=buf.slice(0,k);buf=buf.slice(k+2);
        for(const line of ev.split("\n")){
          if(!line.startsWith("data:"))continue;
          const d=line.slice(5).trim();if(!d||d==="[DONE]")continue;
          const j=JSON.parse(d);
          if(j.error)throw new Error(j.error.message||"server error");
          const c=j.choices&&j.choices[0];
          if(c&&c.delta&&c.delta.content){a.content+=c.delta.content;schedule(a)}
          if(c&&c.finish_reason)a.finish=c.finish_reason;
          if(j.timings)timings=j.timings;
          if(j.usage)tokens=j.usage.completion_tokens;
        }
      }
    }
  }catch(e){if(e.name==="AbortError")a.stopped=true;else a.error=e.message||String(e)}
  if(frame){cancelAnimationFrame(frame);frame=0}
  a.pending=false;a.meta={timings,tokens,elapsed:(performance.now()-t0)/1000};
  S.ctrl=null;setBusy(false);paint(a);toBottom(false);save();refresh();
}

function autosize(){input.style.height="auto";input.style.height=Math.min(input.scrollHeight,window.innerHeight*0.4)+"px"}
input.addEventListener("input",autosize);
input.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();send()}});
$("composer").addEventListener("submit",e=>{e.preventDefault();send()});
sendBtn.addEventListener("click",e=>{if(S.ctrl){e.preventDefault();S.ctrl.abort()}});
$("pill").addEventListener("click",refresh);
$("power").addEventListener("click",async()=>{
  if(S.ctrl||S.loading)return;
  if(S.loaded){
    $("power").disabled=true;
    try{const r=await fetch("/models/unload",{method:"POST"});toast(r.ok?"Model unloaded, memory freed":"Unload failed")}catch(e){toast("Server unreachable")}
  }else{
    S.loading=true;setStatus("loading");const t0=performance.now();
    try{
      const r=await fetch("/models/load",{method:"POST"});
      if(r.ok)toast("Model loaded in "+((performance.now()-t0)/1000).toFixed(1)+" s");
      else{let msg=r.status+" "+r.statusText;try{msg=(await r.json()).error.message||msg}catch(e){}toast("Load failed: "+msg,6000)}
    }catch(e){toast("Server unreachable")}
    S.loading=false;
  }
  refresh();
});

function openDrawer(open){$("drawer").classList.toggle("open",open);$("scrim").classList.toggle("open",open)}
$("open-settings").addEventListener("click",()=>openDrawer(true));
$("close-settings").addEventListener("click",()=>openDrawer(false));
$("scrim").addEventListener("click",()=>openDrawer(false));
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&$("drawer").classList.contains("open"))openDrawer(false)});
for(const k of ["system","temperature","top_p","max_tokens"]){
  const el=$(k),out=$(k+"-v");el.value=cfg[k];if(out)out.textContent=(+cfg[k]).toFixed(2);
  el.addEventListener("input",()=>{cfg[k]=el.value;if(out)out.textContent=(+el.value).toFixed(2);store("fenrir.settings",cfg)});
}
$("clear").addEventListener("click",()=>{S.messages=[];save();renderAll();openDrawer(false);toast("Chat cleared")});

renderAll();autosize();refresh();
setInterval(()=>{if(document.visibilityState==="visible")refresh()},5000);
document.addEventListener("visibilitychange",()=>{if(document.visibilityState==="visible")refresh()});
</script>
</body>
</html>
)FENRIR_UI";

}  // namespace

std::string_view chat_page() { return kChatPage; }

}  // namespace fenrir::web
