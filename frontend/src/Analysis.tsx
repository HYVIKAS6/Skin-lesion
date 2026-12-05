import { useEffect, useRef, useState } from "react";
import { classes, percent, request, message, type Prediction, type Demos } from "./data";

export function Safety() { return <aside className="notice"><strong>Academic research only.</strong> This prototype cannot diagnose a lesion or guide treatment.</aside>; }

function Results({ data, original }: {data: Prediction; original: string}) {
  const [opacity, setOpacity] = useState(60);
  const heat = "data:image/png;base64," + data.heatmap_png;
  return <section aria-label="Analysis result" className="panel">
    <p className="overline">AI model prediction</p><h2>{classes[data.class_code]} <small>{data.class_code}</small></h2>
    <p>Model {data.model_version} · {data.inference_ms.toFixed(1)} ms inference time</p>
    <div className="stats"><article>Raw confidence<b>{percent(data.confidence_raw)}</b></article><article>Calibrated confidence<b>{percent(data.confidence_calibrated)}</b></article></div>
    <p>Calibration adjusts model scores against observed correctness on held-out data. Confidence does not establish an individual medical probability.</p>
    <h3>Calibrated class probabilities</h3>
    {Object.entries(data.probabilities).sort((a,b)=>b[1]-a[1]).map(([code,value])=><div className="prob" key={code}><span>{classes[code]}</span><span>{percent(value)}</span><progress aria-label={classes[code]} max={1} value={value}/></div>)}
    <h3>Grad-CAM explanation</h3><p>Highlighted regions indicate areas that influenced the model’s prediction. They do not confirm disease boundaries.</p>
    {!data.grad_cam_has_positive_signal && <p className="notice">No positive activation was detected for this prediction.</p>}
    <div className="figures">{["Original","Heatmap","Overlay"].map((title,i)=><figure key={title}><div className="layer"><img src={i===1?heat:original} alt={title+" of the selected dermoscopic image"}/>{i===2&&<img src={heat} alt="" style={{opacity:opacity/100}}/>}</div><figcaption>{title}</figcaption></figure>)}</div>
    <label>Overlay opacity · {opacity}% <input type="range" min="0" max="100" value={opacity} onChange={e=>setOpacity(Number(e.target.value))}/></label>
    <p className="muted">Relative activation increases from dark violet to light orange.</p><Safety/>
  </section>;
}

export default function Analysis({demos}: {demos: Demos}) {
  const [file,setFile]=useState<File>(), [preview,setPreview]=useState(""), [result,setResult]=useState<Prediction>();
  const [status,setStatus]=useState(""), [busy,setBusy]=useState(false), [sample,setSample]=useState("");
  const picker=useRef<HTMLInputElement>(null);
  useEffect(()=>{ if (!file) {setPreview(""); return;} const url=URL.createObjectURL(file);setPreview(url);return()=>URL.revokeObjectURL(url); },[file]);
  function select(value?:File) {
    setResult(undefined);setStatus("");setFile(undefined);
    if (!value) return;
    if (!["image/jpeg","image/png"].includes(value.type) || !value.size || value.size>8*1024*1024) {setStatus("Choose a nonempty JPEG or PNG file up to 8 MiB.");return;}
    setFile(value);
  }
  async function loadDemo() {
    const name=sample || demos.samples[0]; if (!name || busy) return;
    setBusy(true);setStatus("Loading example…");
    try {const response=await fetch("/api/demo/"+encodeURIComponent(name)); if(!response.ok) throw new Error("The example could not be loaded."); select(new File([await response.blob()],name,{type:"image/jpeg"}));}
    catch(error){setStatus(message(error));} finally {setBusy(false);}
  }
  async function analyze() {
    if(!file || busy) return;
    setBusy(true);setResult(undefined);setStatus("The server is processing the image…");
    try {setResult(await request<Prediction>("/api/analyze",{method:"POST",headers:{"Content-Type":file.type},body:file}));setStatus("Analysis complete.");}
    catch(error){setStatus(message(error));} finally{setBusy(false);}
  }
  return <><p className="overline">Research workspace</p><h1>Analyze an image</h1><p className="lead">Upload a dermoscopic image or select a licensed example for academic evaluation.</p><Safety/>
    <section className="panel"><div className="uploadgrid"><div>
    <div className="drop" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();if(!busy) select(e.dataTransfer.files[0]);}}>
    <span className="upload-mark" aria-hidden="true">↑</span><h3>{file?"Replace the selected image":"Drop a dermoscopic image here"}</h3><p>JPEG or PNG · up to 8 MiB</p>
    <button type="button" disabled={busy} onClick={()=>picker.current?.click()}>{file?"Replace image":"Browse files"}</button>
    <input ref={picker} type="file" aria-label="Choose a dermoscopic image" accept="image/jpeg,image/png" hidden onChange={e=>{select(e.target.files?.[0]);e.target.value="";}}/></div>
    {demos.samples.length>0&&<div className="demo"><label htmlFor="demo">Academic demonstration images</label><div className="actions"><select id="demo" disabled={busy} value={sample||demos.samples[0]} onChange={e=>setSample(e.target.value)}>{demos.samples.map(n=><option key={n}>{n}</option>)}</select><button disabled={busy} onClick={loadDemo}>Load example</button></div><details><summary>Image attribution</summary><p>{demos.attribution} {demos.selected_from}</p></details></div>}</div>
    <div className="preview">{file&&preview?<figure><img src={preview} alt="Preview of selected dermoscopic image"/><figcaption>{file.name} · {Math.ceil(file.size/1024)} KiB</figcaption></figure>:<p>Your image preview appears here.</p>}</div></div>
    <p className="muted">Use an image acquired with a dermatoscope. Uploaded images are processed in memory.</p><div className="actions"><button className="primary" disabled={!file||busy} onClick={analyze}>Run AI analysis</button>{file&&<button disabled={busy} onClick={()=>select()}>Remove image</button>}</div><p aria-live="polite" role="status">{status}</p></section>
    {result&&<Results data={result} original={preview}/>}</>;
}
