"use strict";
// ChatGPT-assisted UI wiring: browser requests actual Flask inference.
const $=id=>document.getElementById(id);
const examples=JSON.parse($("examples-data").textContent);
const features=JSON.parse($("features-data").textContent);
const form=$("single-form");
let batchResults=[];
const fmt=x=>Number(x).toFixed(6);
const pct=x=>(100*Number(x)).toFixed(2)+"%";
function showError(id,msg){$(id).textContent=msg;$(id).hidden=!msg;}
function resetResult(){ $("empty-result").hidden=false; $("result-data").hidden=true; showError("single-error",""); }
document.querySelectorAll(".nav").forEach(btn=>btn.addEventListener("click",()=>{
 document.querySelectorAll(".nav").forEach(b=>{b.classList.toggle("active",b===btn);b.setAttribute("aria-current",b===btn?"page":"false")});
 document.querySelectorAll(".tab").forEach(t=>t.hidden=t.id!==btn.dataset.tab);
 $("breadcrumb").textContent=btn.textContent.trim().replace(/^[⌕▤◈]\s*/,"");
}));
function loadExample(index){const ex=examples[index]; if(!ex)return; for(const key of features)form.elements[key].value=ex.transaction[key]; resetResult(); $("sample-source").textContent=ex.name+" loaded · synthetic input, no verified label.";}
$("load").addEventListener("click",()=>{if($("example").value===""){showError("single-error","Choose a sample first.");return;}loadExample(Number($("example").value));});
form.addEventListener("input",()=>{resetResult();$("sample-source").textContent="Manual or edited input · no verified label.";});
$("clear").addEventListener("click",()=>{form.reset();$("example").value="";$("sample-source").textContent="Examples are simulated and have no verified fraud label.";resetResult();});
async function send(url,options){const response=await fetch(url,options);let obj;try{obj=await response.json();}catch{throw Error("The server returned an unexpected response.");}if(!response.ok)throw Error(obj.error||"Unable to analyse the input.");return obj;}
form.addEventListener("submit",async e=>{
 e.preventDefault();resetResult();$("predict").disabled=true;
 const raw=Object.fromEntries(features.map(f=>[f,form.elements[f].value]));
 try{
 const r=await send("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(raw)});
 if(features.some(f=>form.elements[f].value!==raw[f]))return;
 const high=r.prediction===1;
 $("prediction-label").textContent=high?"Potential fraud · review flagged":"Legitimate · below threshold";
 $("risk-badge").classList.toggle("high",high);$("score-value").textContent=fmt(r.score);$("score-percent").textContent=pct(r.score);
 $("score-fill").style.width=(r.score*100)+"%";$("meter").classList.toggle("high",high);$("meter").setAttribute("aria-valuenow",r.score*100);
 $("class-value").textContent=r.prediction+" · "+r.label;$("confidence-value").textContent=pct(r.confidence);$("elapsed-value").textContent=r.elapsed_ms.toFixed(3)+" ms";
 $("recommendation").textContent=high?"Flag for human review in this demonstration. A model score alone cannot establish fraud.":"No model flag at the chosen threshold. Fraud remains possible; do not treat this as payment approval.";
 $("empty-result").hidden=true;$("result-data").hidden=false;
 }catch(err){showError("single-error",err.message);}finally{$("predict").disabled=false;}
});
$("batch-form").addEventListener("submit",async e=>{
 e.preventDefault();showError("batch-error","");$("batch-results").hidden=true;$("batch-submit").disabled=true;
 try{
 if(!$("csv-file").files.length)throw Error("Choose a CSV file to analyse.");
 const fd=new FormData();fd.append("file",$("csv-file").files[0]);
 const r=await send("/api/batch",{method:"POST",body:fd});batchResults=r.results;
 $("batch-count").textContent=r.total.toLocaleString();$("batch-flagged").textContent=r.flagged.toLocaleString();$("batch-legit").textContent=(r.total-r.flagged).toLocaleString();
 $("batch-time").textContent="CPU preprocessing + inference: "+r.elapsed_ms.toFixed(3)+" ms · "+r.total.toLocaleString()+" rows";
 const frag=document.createDocumentFragment();
 r.results.forEach((item,i)=>{const tr=document.createElement("tr");[i+1,fmt(item.score),item.label,pct(item.confidence)].forEach((v,j)=>{const td=document.createElement("td");if(j===2){const span=document.createElement("span");span.className="table-badge"+(item.prediction?" high":"");span.textContent=v;td.append(span);}else td.textContent=v;tr.append(td);});frag.append(tr);});
 $("batch-body").replaceChildren(frag);$("batch-results").hidden=false;
 }catch(err){showError("batch-error",err.message);}finally{$("batch-submit").disabled=false;}
});
$("csv-file").addEventListener("change",()=>{$("batch-results").hidden=true;showError("batch-error","");batchResults=[];});
$("download-results").addEventListener("click",()=>{
 if(!batchResults.length)return;
 const csv=["row,fraud_score,prediction,label,class_confidence,threshold",...batchResults.map((r,i)=>[i+1,r.score,r.prediction,r.label,r.confidence,r.threshold].join(","))].join("\n");
 const url=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));const a=document.createElement("a");a.href=url;a.download="fraudlens_results.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
