

/* ==========================================================
   BORSAIQ PREMIUM TERMINAL 9.1
   ========================================================== */

(function(){

"use strict";

if(window.__BIQ_PREMIUM_91__) return;

const requiredFunctions = [

    typeof render==="function",
    typeof renderNav==="function",
    typeof renderTicker==="function",
    typeof bindAssetButtons==="function",
    typeof renderWatchlist==="function",
    typeof technicalPanel==="function",
    typeof performancePanel==="function",
    typeof icon==="function",
    typeof esc==="function",
    typeof ASSETS!=="undefined",
    typeof DATA!=="undefined",
    typeof state!=="undefined"

];

if(!requiredFunctions.every(Boolean)){

    console.error(
        "BorsaIQ 9.1: Mevcut arayüz fonksiyonları uyumlu değil."
    );

    return;
}

window.__BIQ_PREMIUM_91__=true;


const Q = {

    gold:"#d8b66a",
    green:"#20d6a0",
    red:"#f26479",
    blue:"#6da9ff",
    purple:"#ac91fa",
    orange:"#eb9d62",
    muted:"#8493aa",
    text:"#e5ebf5",
    grid:"#1e2b3d",

    palette:[
        "#d8b66a",
        "#6da9ff",
        "#20d6a0",
        "#ac91fa",
        "#f26479",
        "#eb9d62",
        "#57c6dc",
        "#d888bd"
    ]
};


const premium=DATA.premium91 || {};

const reports=premium.reports || {};

const oldRender=render;

const byId=id=>document.getElementById(id);

const valid=v=>
    typeof v==="number" && Number.isFinite(v);


function num(v){

    if(v===null ||
       v===undefined ||
       typeof v==="boolean")return null;

    if(typeof v==="string" && !v.trim())return null;

    const x=Number(v);

    return Number.isFinite(x)?x:null;
}


function fmt(v,d=2){

    const x=num(v);

    if(x===null)return "—";

    return x.toLocaleString("tr-TR",{
        minimumFractionDigits:d,
        maximumFractionDigits:d
    });
}


function percent(v,d=2){

    const x=num(v);

    if(x===null)return "—";

    return fmt(100*x,d)+"%";
}


function signed(v){

    const x=num(v);

    if(x===null)return "—";

    return (x>0?"+":"")+percent(x);
}


function cls(v){

    const x=num(v);

    return x===null || x===0
        ?"muted"
        :x>0?"up":"down";
}


function unique(items){

    return [...new Set(
        items.filter(v=>
            v!==null &&
            v!==undefined &&
            String(v).trim()!==""
        ).map(String)
    )];
}


function avg(values){

    const a=values.filter(valid);

    return a.length
        ?a.reduce((s,x)=>s+x,0)/a.length
        :null;
}


function stdev(values){

    const a=values.filter(valid);

    if(a.length<2)return null;

    const m=avg(a);

    return Math.sqrt(
        a.reduce(
            (s,x)=>s+(x-m)**2,0
        )/(a.length-1)
    );
}


function assetName(key){

    return ASSETS[key]?.short || String(key ?? "—");
}


function report(name){

    const t=reports[name];

    if(!t ||
       !Array.isArray(t.columns) ||
       !Array.isArray(t.rows))return [];

    return t.rows.map(r=>{

        if(!Array.isArray(r))return r;

        return Object.fromEntries(
            t.columns.map((c,i)=>[c,r[i]])
        );
    }).filter(r=>r && typeof r==="object");
}


function empty(title,description=""){

    return `
        <div class="q-empty">

            ${icon("database")}

            <b>${esc(title)}</b>

            <span>${esc(description)}</span>

        </div>
    `;
}


function note(text,type=""){

    return `
        <div class="q-note ${type}">
            ${esc(text)}
        </div>
    `;
}


function tag(text,type=""){

    return `
        <span class="q-tag ${type}">
            ${esc(text)}
        </span>
    `;
}


function box(title,body,iconName="chart",extra=""){

    return `
        <section class="panel">

            <div class="panel-head">

                <div class="panel-title">
                    ${icon(iconName)}
                    ${esc(title)}
                </div>

                <div class="panel-sub">
                    ${esc(extra)}
                </div>

            </div>

            <div class="q-panelbody">
                ${body}
            </div>

        </section>
    `;
}


function card(label,value,sub="",color=""){

    return `
        <div class="q-card">

            <div class="q-label">
                ${esc(label)}
            </div>

            <div class="q-value ${color}">
                ${esc(value)}
            </div>

            ${
                sub
                ?`<div class="q-small">${esc(sub)}</div>`
                :""
            }

        </div>
    `;
}


function heading(title,description,category){

    return `
        <div class="q-pagehead">

            <div>

                <div class="q-eyebrow">
                    BORSAIQ · ${esc(category)}
                </div>

                <h2>${esc(title)}</h2>

                <p>${esc(description)}</p>

            </div>

            ${tag("Tarihsel veri","gold")}

        </div>
    `;
}


function sectionTitle(title,ic="chart"){

    return `
        <div class="q-section-label">
            ${icon(ic)}
            ${esc(title)}
        </div>
    `;
}


function requiredReport(name,columns){

    const t=reports[name];

    if(!t)return {
        rows:[],
        message:`${name}.csv bağlantısı bekleniyor.`
    };

    const missing=columns.filter(
        c=>!t.columns.includes(c)
    );

    if(missing.length)return {
        rows:[],
        message:"Eksik sütunlar: "+missing.join(", ")
    };

    return {
        rows:report(name),
        message:""
    };
}


/* ==========================================================
   FİLTRELER
   ========================================================== */

const filters={};


function getFilter(id,defaultValue="*"){

    return filters[id] ?? defaultValue;
}


function selectField(
    id,
    title,
    options,
    includeAll=true,
    defaultValue="*"
){

    const normalized=options.map(v=>
        Array.isArray(v)
            ?[String(v[0]),String(v[1])]
            :[String(v),String(v)]
    );

    if(includeAll){
        normalized.unshift(["*","Tümü"]);
    }

    let current=getFilter(id,defaultValue);

    if(!normalized.some(o=>o[0]===current)){

        current=normalized[0]?.[0] ?? "*";
    }

    filters[id]=current;

    return `
        <div class="q-field">

            <label for="q-${esc(id)}">
                ${esc(title)}
            </label>

            <select
                class="q-select"
                id="q-${esc(id)}"
                data-q-filter="${esc(id)}">

                ${normalized.map(([key,label])=>`

                    <option value="${esc(key)}"
                        ${key===current?"selected":""}>

                        ${esc(label)}

                    </option>

                `).join("")}

            </select>

        </div>
    `;
}


function filterBar(fields,count=null){

    return `
        <div class="q-filters">

            ${fields.join("")}

            ${
                count===null
                ?""
                :`<div class="q-filterresult">
                    ${fmt(count,0)} kayıt
                </div>`
            }

        </div>
    `;
}


function match(value,selected){

    return selected==="*" ||
        String(value)===String(selected);
}


/* ==========================================================
   TABLOLAR — SIRALAMA VE SAYFALAMA
   ========================================================== */

let tableRegistry=[];


function detailTable(title,rows,columns=null){

    if(!Array.isArray(rows) || rows.length===0){

        return "";
    }

    const cols=columns || unique(
        rows.flatMap(r=>Object.keys(r))
    );

    const id=tableRegistry.length;

    tableRegistry.push({
        id,
        rows,
        columns:cols,
        page:0,
        pageSize:12,
        sort:null,
        ascending:true
    });

    return `
        <details class="q-details">

            <summary>
                ${esc(title)}
                · ${fmt(rows.length,0)} kayıt
            </summary>

            <div id="q-table-${id}"></div>

        </details>
    `;
}


function valueText(value){

    if(value===null || value===undefined)return "—";

    if(typeof value==="number"){
        return Number.isInteger(value)
            ?fmt(value,0)
            :fmt(value,5);
    }

    if(typeof value==="object"){
        return JSON.stringify(value);
    }

    return String(value);
}


function drawTable(t){

    const host=byId("q-table-"+t.id);

    if(!host)return;

    const rows=[...t.rows];

    if(t.sort!==null){

        rows.sort((a,b)=>{

            const x=a[t.sort];
            const y=b[t.sort];

            const nx=num(x);
            const ny=num(y);

            let result;

            if(nx!==null && ny!==null){

                result=nx-ny;

            }else{

                result=String(x??"").localeCompare(
                    String(y??""),
                    "tr",
                    {numeric:true}
                );
            }

            return t.ascending?result:-result;
        });
    }

    const pages=Math.max(
        1,
        Math.ceil(rows.length/t.pageSize)
    );

    t.page=Math.min(t.page,pages-1);

    const first=t.page*t.pageSize;

    const visible=rows.slice(
        first,
        first+t.pageSize
    );

    host.innerHTML=`

        <div class="q-table-scroll">

            <table>

                <thead>

                    <tr>

                        ${t.columns.map((c,i)=>`

                            <th>

                                <button data-q-sort="${i}">

                                    ${esc(c)}

                                    ${
                                        t.sort===c
                                        ?t.ascending?" ↑":" ↓"
                                        :" ↕"
                                    }

                                </button>

                            </th>

                        `).join("")}

                    </tr>

                </thead>

                <tbody>

                    ${visible.map(r=>`

                        <tr>

                            ${t.columns.map(c=>`

                                <td>
                                    ${esc(valueText(r[c]))}
                                </td>

                            `).join("")}

                        </tr>

                    `).join("")}

                </tbody>

            </table>

        </div>

        <div class="q-pagination">

            <span>
                ${first+1}–${first+visible.length}
                / ${fmt(rows.length,0)}
            </span>

            <div class="row">

                <button class="q-button"
                    data-q-prev
                    ${t.page===0?"disabled":""}>
                    Önceki
                </button>

                <span>${t.page+1} / ${pages}</span>

                <button class="q-button"
                    data-q-next
                    ${t.page>=pages-1?"disabled":""}>
                    Sonraki
                </button>

            </div>

        </div>
    `;

    host.querySelectorAll("[data-q-sort]").forEach(b=>{

        b.onclick=()=>{

            const c=t.columns[Number(b.dataset.qSort)];

            if(t.sort===c){
                t.ascending=!t.ascending;
            }else{
                t.sort=c;
                t.ascending=true;
            }

            t.page=0;

            drawTable(t);
        };
    });

    host.querySelector("[data-q-prev]").onclick=()=>{

        t.page=Math.max(0,t.page-1);

        drawTable(t);
    };

    host.querySelector("[data-q-next]").onclick=()=>{

        t.page=Math.min(pages-1,t.page+1);

        drawTable(t);
    };
}


/* ==========================================================
   ORTAK GRAFİK BİLEŞENLERİ
   ========================================================== */

function svgWrap(inner,w=720,h=300){

    return `
        <div class="q-chart">

            <svg class="q-svg"
                viewBox="0 0 ${w} ${h}"
                preserveAspectRatio="xMidYMid meet"
                xmlns="http://www.w3.org/2000/svg">

                ${inner}

            </svg>

        </div>
    `;
}


function svgText(x,y,text,color=Q.muted,size=11,anchor="start"){

    return `
        <text
            x="${x}"
            y="${y}"
            fill="${color}"
            font-size="${size}"
            text-anchor="${anchor}">

            ${esc(text)}

        </text>
    `;
}


function legend(items){

    return `
        <div class="q-legend">

            ${items.map((item,i)=>`

                <span>

                    <i style="background:${
                        item.color || Q.palette[i%Q.palette.length]
                    }"></i>

                    ${esc(item.name)}

                </span>

            `).join("")}

        </div>
    `;
}


function bars(items,formatter=v=>fmt(v,3),options={}){

    const data=items.filter(i=>valid(i.value));

    if(!data.length){

        return empty(
            "Grafik için veri bulunamadı",
            "Uygun sayısal değerler gerekli."
        );
    }

    const values=data.map(i=>i.value);

    const minimum=options.min ?? Math.min(0,...values);

    let maximum=options.max ?? Math.max(0,...values);

    if(maximum===minimum){
        maximum=minimum+1;
    }

    const scale=maximum-minimum;

    const position=v=>Math.max(
        0,
        Math.min(100,(v-minimum)/scale*100)
    );

    const zero=position(0);

    return `
        <div class="q-bars">

            ${data.map((item,i)=>{

                const end=position(item.value);

                const left=Math.min(zero,end);

                const width=Math.abs(end-zero);

                const color=item.color ||
                    (item.value<0?Q.red:Q.gold);

                return `

                    <div class="q-bar-row">

                        <div class="q-bar-label"
                            title="${esc(item.label)}">
                            ${esc(item.label)}
                        </div>

                        <div class="q-track">

                            <div class="q-zero"
                                style="left:${zero}%">
                            </div>

                            <div class="q-fill"
                                style="
                                    left:${left}%;
                                    width:${width}%;
                                    background:${color};
                                ">
                            </div>

                        </div>

                        <div class="q-bar-value">
                            ${esc(formatter(item.value))}
                        </div>

                    </div>
                `;

            }).join("")}

        </div>
    `;
}


function heatmap(rows,columns,getValue,mode="correlation"){

    if(!rows.length || !columns.length){

        return empty(
            "Isı haritası oluşturulamadı",
            "Eşleşen kayıt bulunmuyor."
        );
    }

    const numberColumns=columns.length;

    const minWidth=Math.max(
        285,
        105+numberColumns*65
    );

    let cells='<div></div>';

    for(const column of columns){

        cells+=`
            <div class="q-heat-label">
                ${esc(column.label ?? column)}
            </div>
        `;
    }

    for(const row of rows){

        cells+=`
            <div class="q-heat-label left">
                ${esc(row.label ?? row)}
            </div>
        `;

        for(const column of columns){

            const value=getValue(row,column);

            let background="#141e2c";

            let text="—";

            if(valid(value)){

                if(mode==="correlation" &&
                    value>=-1 && value<=1){

                    const alpha=.10+Math.abs(value)*.65;

                    background=value>=0
                        ?`rgba(32,214,160,${alpha})`
                        :`rgba(242,100,121,${alpha})`;

                    text=fmt(value,3);

                }else if(mode==="score" &&
                    value>=0 && value<=1){

                    background=
                        `rgba(32,214,160,${.07+value*.63})`;

                    text=percent(value,1);
                }
            }

            cells+=`
                <div class="q-heat-cell"
                    title="${esc(
                        (row.label??row)+" · "+
                        (column.label??column)+" · "+text
                    )}"
                    style="background:${background}">

                    ${esc(text)}

                </div>
            `;
        }
    }

    return `

        <div class="q-heatwrap">

            <div class="q-heat"
                style="
                    grid-template-columns:
                    minmax(95px,1.25fr)
                    repeat(${numberColumns},minmax(55px,1fr));
                    min-width:${minWidth}px;
                ">

                ${cells}

            </div>

        </div>

        ${
            mode==="correlation"
            ?`
                <div class="q-heat-legend">

                    <span>−1</span>

                    <div class="q-gradient"></div>

                    <span>+1</span>

                </div>
            `
            :""
        }
    `;
}


function lineGraph(series,formatter=v=>fmt(v),options={}){

    const data=series.filter(s=>
        Array.isArray(s.points) &&
        s.points.some(p=>valid(p.y)&&valid(p.x))
    );

    if(!data.length){

        return empty(
            "Grafik oluşturulamadı",
            "Yeterli gerçek gözlem bulunmuyor."
        );
    }

    const W=760;
    const H=305;

    const left=78;
    const right=20;
    const top=20;
    const bottom=42;

    const plotW=W-left-right;
    const plotH=H-top-bottom;

    let xMin=Infinity;
    let xMax=-Infinity;

    let yMin=Infinity;
    let yMax=-Infinity;

    for(const s of data){

        for(const p of s.points){

            if(!valid(p.x)||!valid(p.y))continue;

            xMin=Math.min(xMin,p.x);
            xMax=Math.max(xMax,p.x);

            yMin=Math.min(yMin,p.y);
            yMax=Math.max(yMax,p.y);
        }
    }

    if(options.includeZero){

        yMin=Math.min(0,yMin);
        yMax=Math.max(0,yMax);
    }

    if(xMax===xMin)xMax=xMin+1;

    if(yMax===yMin){

        const delta=Math.abs(yMax)*.02 || 1;

        yMin-=delta;
        yMax+=delta;
    }

    const pad=(yMax-yMin)*.07;

    yMin-=pad;
    yMax+=pad;

    const X=x=>left+
        (x-xMin)/(xMax-xMin)*plotW;

    const Y=y=>top+
        (yMax-y)/(yMax-yMin)*plotH;

    let out="";

    for(let i=0;i<=5;i++){

        const value=yMax-(yMax-yMin)*i/5;

        const y=Y(value);

        out+=`
            <line x1="${left}" y1="${y}"
                x2="${W-right}" y2="${y}"
                stroke="${Q.grid}"/>
        `;

        out+=svgText(
            left-10,y+4,
            formatter(value),
            Q.muted,11,"end"
        );
    }

    const xTicks=options.xTicks ||
        Array.from({length:5},(_,i)=>
            xMin+(xMax-xMin)*i/4
        );

    for(const value of xTicks){

        const x=X(value);

        const label=options.xFormatter
            ?options.xFormatter(value)
            :new Date(value).toLocaleDateString(
                "tr-TR",
                {month:"short",year:"2-digit"}
            );

        out+=`
            <line x1="${x}" y1="${top}"
                x2="${x}" y2="${H-bottom}"
                stroke="${Q.grid}"/>
        `;

        out+=svgText(
            x,H-15,label,Q.muted,11,"middle"
        );
    }

    if(yMin<=0 && yMax>=0){

        out+=`
            <line x1="${left}" y1="${Y(0)}"
                x2="${W-right}" y2="${Y(0)}"
                stroke="#46546a"
                stroke-dasharray="4 4"/>
        `;
    }

    data.forEach((s,i)=>{

        const color=s.color ||
            Q.palette[i%Q.palette.length];

        let path="";
        let active=false;

        const validPoints=[];

        for(const p of s.points){

            if(!valid(p.x)||!valid(p.y)){

                active=false;
                continue;
            }

            path+=(active?"L":"M")+
                X(p.x).toFixed(2)+" "+
                Y(p.y).toFixed(2)+" ";

            validPoints.push(p);

            active=true;
        }

        out+=`
            <path d="${path}"
                fill="none"
                stroke="${color}"
                stroke-width="2"
                stroke-linejoin="round"
                stroke-linecap="round"/>
        `;

        if(validPoints.length<=45){

            validPoints.forEach(p=>{

                out+=`
                    <circle
                        cx="${X(p.x)}"
                        cy="${Y(p.y)}"
                        r="3.7"
                        fill="${color}">

                        <title>
                            ${esc(s.name)} ·
                            ${esc(p.label ?? p.x)} ·
                            ${esc(formatter(p.y))}
                        </title>

                    </circle>
                `;
            });
        }
    });

    return svgWrap(out,W,H)+legend(data);
}


function histogram(values){

    const data=values.filter(valid);

    if(data.length<2){

        return empty(
            "Dağılım oluşturulamadı",
            "En az iki geçerli getiri gerekli."
        );
    }

    const min=Math.min(...data);
    const max=Math.max(...data);

    if(min===max){

        return note(
            "Bütün geçerli getiriler aynı değere sahip."
        );
    }

    const count=Math.min(
        32,
        Math.max(8,Math.ceil(Math.sqrt(data.length)))
    );

    const width=(max-min)/count;

    const bins=Array(count).fill(0);

    for(const v of data){

        const idx=Math.min(
            count-1,
            Math.floor((v-min)/width)
        );

        bins[idx]++;
    }

    const maximum=Math.max(...bins);

    let out="";

    for(let i=0;i<=4;i++){

        const y=235-i*50;

        out+=`
            <line x1="48" y1="${y}"
                x2="690" y2="${y}"
                stroke="${Q.grid}"/>
        `;

        out+=svgText(
            40,y+4,
            fmt(maximum*i/4,0),
            Q.muted,11,"end"
        );
    }

    bins.forEach((value,i)=>{

        const x=50+i*640/count;

        const h=value/maximum*200;

        const start=min+i*width;
        const end=start+width;

        const color=(start+end)/2>=0
            ?Q.green
            :Q.red;

        out+=`
            <rect
                x="${x}"
                y="${235-h}"
                width="${Math.max(1,640/count-2)}"
                height="${h}"
                rx="2"
                fill="${color}"
                opacity=".8">

                <title>
                    ${esc(percent(start))} –
                    ${esc(percent(end))}
                    · ${value} gözlem
                </title>

            </rect>
        `;
    });

    for(let i=0;i<=4;i++){

        out+=svgText(
            50+640*i/4,
            260,
            percent(min+(max-min)*i/4,1),
            Q.muted,
            11,
            "middle"
        );
    }

    return svgWrap(out,740,280);
}


/* ==========================================================
   VARLIK ANALİZİ — GERÇEK FİYAT HESAPLAMALARI
   ========================================================== */

const priceCache=new Map();


function priceSeries(key){

    if(priceCache.has(key)){
        return priceCache.get(key);
    }

    const rows=ASSETS[key]?.rows || [];

    const byDate=new Map();

    for(const r of rows){

        if(typeof r.date!=="string")continue;

        const date=r.date.slice(0,10);

        if(!/^\d{4}-\d{2}-\d{2}$/.test(date))continue;

        const time=Date.parse(date+"T00:00:00Z");

        if(!valid(time))continue;

        if(new Date(time).toISOString().slice(0,10)!==date){
            continue;
        }

        const close=num(r.close);

        if(byDate.has(date)){

            byDate.set(date,{
                date,time,close:null
            });

        }else{

            byDate.set(date,{
                date,
                time,
                close:close!==null&&close>0?close:null
            });
        }
    }

    const result=[...byDate.values()]
        .sort((a,b)=>a.time-b.time);

    priceCache.set(key,result);

    return result;
}


function returnSeries(key){

    const rows=priceSeries(key);

    const result=[];

    for(let i=1;i<rows.length;i++){

        const current=rows[i];
        const previous=rows[i-1];

        if(!valid(current.close)||
           !valid(previous.close)||
           previous.close<=0)continue;

        const value=current.close/previous.close-1;

        if(!valid(value))continue;

        result.push({

            date:current.date,
            start:previous.date,
            time:current.time,
            value,
            key:previous.date+"|"+current.date

        });
    }

    return result;
}


function periodReturn(rows,days){

    const end=rows[rows.length-1];

    if(!end || !valid(end.close))return null;

    const target=end.time-days*86400000;

    for(let i=rows.length-2;i>=0;i--){

        if(rows[i].time<=target){

            if(!valid(rows[i].close)||
               rows[i].close<=0)return null;

            if(target-rows[i].time>7*86400000){
                return null;
            }

            return end.close/rows[i].close-1;
        }
    }

    return null;
}


function pearson(a,b){

    if(a.length!==b.length || a.length<3){
        return null;
    }

    const ma=avg(a);
    const mb=avg(b);

    let numerator=0;
    let da=0;
    let db=0;

    for(let i=0;i<a.length;i++){

        const x=a[i]-ma;
        const y=b[i]-mb;

        numerator+=x*y;
        da+=x*x;
        db+=y*y;
    }

    if(da<=0||db<=0)return null;

    return Math.max(
        -1,
        Math.min(1,numerator/Math.sqrt(da*db))
    );
}


function returnCorrelation(){

    const keys=Object.keys(ASSETS);

    const maps={};

    for(const k of keys){

        maps[k]=new Map(
            returnSeries(k).map(r=>[r.key,r.value])
        );
    }

    const result={};

    for(const a of keys){

        result[a]={};

        for(const b of keys){

            const x=[];
            const y=[];

            for(const [date,value] of maps[a]){

                if(maps[b].has(date)){

                    x.push(value);
                    y.push(maps[b].get(date));
                }
            }

            result[a][b]={
                value:pearson(x,y),
                count:x.length
            };
        }
    }

    return result;
}


function normalizedSeries(){

    const keys=Object.keys(ASSETS).filter(
        k=>priceSeries(k).some(r=>valid(r.close))
    );

    if(keys.length<2)return [];

    const maps={};

    for(const key of keys){

        maps[key]=new Map(
            priceSeries(key)
                .filter(r=>valid(r.close))
                .map(r=>[r.date,r])
        );
    }

    const common=[...maps[keys[0]].keys()].filter(
        d=>keys.every(k=>maps[k].has(d))
    ).sort();

    if(common.length<2)return [];

    const first=common[0];

    return keys.map((key,i)=>{

        const base=maps[key].get(first).close;

        return {

            name:assetName(key),

            color:Q.palette[i%Q.palette.length],

            points:common.map(date=>({

                x:maps[key].get(date).time,

                y:maps[key].get(date).close/base*100,

                label:date
            }))
        };
    });
}


function assetPage(){

    const key=state.asset;

    const a=ASSETS[key];

    const rows=priceSeries(key);

    const validRows=rows.filter(r=>valid(r.close));

    const returns=returnSeries(key);

    const values=returns.map(r=>r.value);

    const prices=validRows.map(r=>r.close);

    const volatility=stdev(values);

    let peak=null;

    const drawdown=rows.map(r=>{

        if(!valid(r.close)){

            return {
                x:r.time,
                y:null,
                label:r.date
            };
        }

        peak=peak===null
            ?r.close
            :Math.max(peak,r.close);

        return {

            x:r.time,
            y:r.close/peak-1,
            label:r.date
        };
    });

    const ddValues=drawdown
        .map(r=>r.y)
        .filter(valid);

    const maxDD=ddValues.length
        ?Math.min(...ddValues)
        :null;

    const periods=[
        ["1 Hafta",7],
        ["1 Ay",30],
        ["3 Ay",90],
        ["6 Ay",180],
        ["1 Yıl",365],
        ["5 Yıl",1825]
    ];

    const corr=returnCorrelation();

    const assets=Object.keys(ASSETS).map(k=>({
        key:k,
        label:assetName(k)
    }));

    const corrRows=[];

    for(let i=0;i<assets.length;i++){

        for(let j=i+1;j<assets.length;j++){

            const left=assets[i];
            const right=assets[j];

            const value=corr[left.key][right.key];

            corrRows.push({

                "Varlık 1":left.label,
                "Varlık 2":right.label,
                "Pearson":value.value,
                "Ortak dönem":value.count
            });
        }
    }

    return `

        <div class="q-page">

            ${heading(
                a.name+" · Varlık Analizi",
                "Getiri, risk, fiyat davranışı ve varlıklar arası ilişkiler.",
                "PERFORMANS & RİSK"
            )}

            <div class="q-grid4">

                ${card(
                    "Tarihsel volatilite",
                    volatility===null
                        ?"—"
                        :percent(volatility*Math.sqrt(252)),
                    "Yıllıklandırılmış · √252"
                )}

                ${card(
                    "En yüksek kapanış",
                    prices.length
                        ?fmt(Math.max(...prices),a.precision)
                        :"—",
                    a.currency,
                    "up"
                )}

                ${card(
                    "En düşük kapanış",
                    prices.length
                        ?fmt(Math.min(...prices),a.precision)
                        :"—",
                    a.currency,
                    "down"
                )}

                ${card(
                    "Maksimum düşüş",
                    percent(maxDD),
                    "Tarihsel zirveden düşüş",
                    "down"
                )}

            </div>

            ${sectionTitle("Dönemsel Getiriler","calendar")}

            <div class="q-grid6">

                ${periods.map(([label,days])=>{

                    const value=periodReturn(rows,days);

                    return card(
                        label,
                        signed(value),
                        "",
                        cls(value)
                    );

                }).join("")}

            </div>

            ${box(
                "Normalize Edilmiş Performans",
                lineGraph(
                    normalizedSeries(),
                    v=>fmt(v,1)
                )+
                note(
                    "Birlikte gözlenen tarihler kullanılır. "
                    +"İlk ortak kapanış her varlık için 100 kabul edilir."
                ),
                "chart",
                "BAŞLANGIÇ = 100"
            )}

            ${box(
                "Tarihsel Düşüş · Drawdown",
                lineGraph(
                    [{
                        name:a.short,
                        color:Q.red,
                        points:drawdown
                    }],
                    v=>percent(v,1),
                    {includeZero:true}
                ),
                "activity"
            )}

            ${box(
                "Ardışık Gözlem Getirilerinin Dağılımı",
                histogram(values),
                "chart",
                fmt(values.length,0)+" GETİRİ"
            )}

            ${box(
                "Varlıklar Arası Getiri Korelasyonu",
                heatmap(
                    assets,
                    assets,
                    (r,c)=>corr[r.key][c.key].value
                )+
                note(
                    "Pearson korelasyonu yalnızca başlangıç ve "
                    +"bitiş tarihleri eşleşen getirilerle hesaplanır."
                ),
                "network"
            )}

            ${detailTable(
                "Korelasyon ve ortak gözlem sayıları",
                corrRows
            )}

            ${note(
                "Sıfır, negatif, geçersiz veya çelişkili fiyatlar "
                +"oran tabanlı hesaplamalara alınmaz. "
                +"Volatilite ardışık geçerli gözlem getirilerinden "
                +"örnek standart sapmayla hesaplanır. "
                +"252 işlem günü varsayımı yaklaşık yıllıklandırmadır. "
                +"Geçersiz fiyat sayısı: "
                +(rows.length-validRows.length)+"."
            )}

        </div>
    `;
}


/* ==========================================================
   EKONOMİK VE JEOPOLİTİK ANALİZ
   ========================================================== */

function correlationPanel(rows,metric){

    const assets=unique(rows.map(r=>r["Varlık"]));

    const indicators=unique(rows.map(r=>r["Gösterge"]));

    const lookup=new Map();

    for(const r of rows){

        const k=JSON.stringify([
            String(r["Varlık"]),
            String(r["Gösterge"])
        ]);

        if(lookup.has(k)){

            lookup.set(k,null);

        }else{

            const v=num(r[metric]);

            lookup.set(
                k,
                v!==null&&v>=-1&&v<=1?v:null
            );
        }
    }

    return box(

        metric+" Korelasyonu",

        heatmap(
            assets,
            indicators,
            (a,b)=>lookup.get(
                JSON.stringify([a,b])
            )
        ),

        "network",

        "−1 / +1"
    );
}


function regimeCharts(rows,groupColumn,title){

    if(!rows.length){

        return empty(
            "Karşılaştırma verisi bekleniyor",
            title+" rapor bağlantısı gerekli."
        );
    }

    const metrics=[

        [
            "mean_return",
            "Ortalama Getiri",
            v=>signed(v)
        ],

        [
            "volatility",
            "Volatilite",
            v=>percent(v)
        ],

        [
            "up_rate",
            "Yükseliş Oranı",
            v=>percent(v)
        ]
    ];

    return `

        <div class="q-grid3">

            ${metrics.map(([key,label,formatter])=>{

                const items=rows.map((r,i)=>{

                    let value=num(r[key]);

                    if(key==="up_rate" &&
                       (value===null||value<0||value>1)){
                        value=null;
                    }

                    if(key==="volatility" &&
                       value!==null&&value<0){
                        value=null;
                    }

                    return {

                        label:assetName(r.asset)
                            +" · "+String(r[groupColumn]??"—")
                            +(r.indicator
                                ?" · "+String(r.indicator)
                                :""),

                        value,

                        color:key==="mean_return"
                            ?value<0?Q.red:Q.green
                            :Q.palette[i%Q.palette.length]
                    };
                });

                return box(
                    label,
                    bars(
                        items,
                        formatter,
                        key==="up_rate"
                            ?{min:0,max:1}
                            :{}
                    ),
                    "chart"
                );

            }).join("")}

        </div>
    `;
}


function economicPage(){

    const c=requiredReport(

        "economic_correlation",

        [
            "Varlık",
            "Gösterge",
            "Pearson",
            "Spearman",
            "Kayıt Sayısı"
        ]
    );

    const f=requiredReport(

        "fed_regime_analysis",

        [
            "asset",
            "regime",
            "mean_return",
            "volatility",
            "up_rate"
        ]
    );

    const corrAssets=unique(
        c.rows.map(r=>r["Varlık"])
    );

    const fedAssets=unique(
        f.rows.map(r=>r.asset)
    );

    const indicators=unique(
        c.rows.map(r=>r["Gösterge"])
    );

    const fields=[

        selectField(
            "econAsset",
            "Korelasyon varlığı",
            corrAssets
        ),

        selectField(
            "econIndicator",
            "Ekonomik gösterge",
            indicators
        ),

        selectField(
            "fedAsset",
            "FED karşılaştırma varlığı",
            fedAssets
        )
    ];

    const corr=c.rows.filter(r=>

        match(r["Varlık"],getFilter("econAsset")) &&

        match(r["Gösterge"],getFilter("econIndicator"))
    );

    const fed=f.rows.filter(r=>
        match(r.asset,getFilter("fedAsset"))
    );

    return `

        <div class="q-page">

            ${heading(
                "Ekonomik Analiz",
                "Makroekonomik göstergeler ve varlık getirileri arasındaki ilişkiler.",
                "MAKROEKONOMİ"
            )}

            ${filterBar(fields,corr.length)}

            ${c.message?note(c.message,"warning"):""}

            <div class="q-grid2">

                ${correlationPanel(corr,"Pearson")}

                ${correlationPanel(corr,"Spearman")}

            </div>

            ${note(
                "Pearson doğrusal ilişkiyi, Spearman sıralamaya "
                +"dayalı monoton ilişkiyi ölçer. "
                +"Korelasyon nedensellik göstermez. "
                +"Gözlem sayıları ve incelenen dönemler birlikte değerlendirilmelidir."
            )}

            ${sectionTitle(
                "FED Faiz Rejimleri",
                "economy"
            )}

            ${
                f.message
                ?note(f.message,"warning")
                :regimeCharts(
                    fed,
                    "regime",
                    "FED faiz rejimi"
                )
            }

            ${detailTable(
                "Ekonomik korelasyon detayları",
                corr
            )}

            ${detailTable(
                "FED faiz rejimi detayları",
                fed
            )}

        </div>
    `;
}


function gprPage(){

    const frequencyField=selectField(

        "gprFrequency",

        "Risk göstergesi frekansı",

        [
            ["daily","Günlük"],
            ["monthly","Aylık"]
        ],

        false,

        "daily"
    );

    const freq=getFilter("gprFrequency","daily");

    const corrName="gpr_correlation_"+freq;

    const riskName="gpr_risk_"+freq;

    let corr=report(corrName);

    let risk=report(riskName);

    if(!reports[corrName]){

        corr=report("gpr_correlation")
            .filter(r=>r.frequency===freq);
    }

    if(!reports[riskName]){

        risk=report("gpr_risk_analysis")
            .filter(r=>r.frequency===freq);
    }

    const validCorr=corr.filter(r=>

        ["Varlık","Gösterge","Pearson","Spearman","Kayıt Sayısı"]
            .every(k=>Object.hasOwn(r,k))
    );

    const validRisk=risk.filter(r=>

        ["asset","risk_level","mean_return","volatility","up_rate"]
            .every(k=>Object.hasOwn(r,k))
    );

    const fields=[

        frequencyField,

        selectField(
            "gprCorrAsset",
            "Korelasyon varlığı",
            unique(validCorr.map(r=>r["Varlık"]))
        ),

        selectField(
            "gprIndicator",
            "GPR göstergesi",
            unique(validCorr.map(r=>r["Gösterge"]))
        ),

        selectField(
            "gprRiskAsset",
            "Risk karşılaştırma varlığı",
            unique(validRisk.map(r=>r.asset))
        )
    ];

    const filteredCorr=validCorr.filter(r=>

        match(r["Varlık"],getFilter("gprCorrAsset")) &&

        match(r["Gösterge"],getFilter("gprIndicator"))
    );

    const filteredRisk=validRisk.filter(r=>

        match(r.asset,getFilter("gprRiskAsset"))
    );

    const unknownFrequency=

        report("gpr_correlation").some(
            r=>!["daily","monthly"].includes(r.frequency)
        ) ||

        report("gpr_risk_analysis").some(
            r=>!["daily","monthly"].includes(r.frequency)
        );

    return `

        <div class="q-page">

            ${heading(
                "Jeopolitik Risk",
                "Risk seviyeleri, piyasa getirileri ve volatilite ilişkileri.",
                "GPR ARAŞTIRMASI"
            )}

            ${filterBar(fields,filteredCorr.length)}

            ${
                unknownFrequency
                ?note(
                    "Frekansı doğrulanmamış GPR kayıtları "
                    +"grafiklerden çıkarıldı.",
                    "warning"
                )
                :""
            }

            ${
                !filteredCorr.length
                ?note(
                    "Seçilen frekansa ait doğrulanmış GPR "
                    +"korelasyon raporu bekleniyor.",
                    "warning"
                )
                :""
            }

            <div class="q-grid2">

                ${correlationPanel(
                    filteredCorr,"Pearson"
                )}

                ${correlationPanel(
                    filteredCorr,"Spearman"
                )}

            </div>

            ${sectionTitle(
                freq==="daily"
                    ?"Günlük Risk Seviyeleri"
                    :"Aylık Risk Seviyeleri",
                "globe"
            )}

            ${regimeCharts(
                filteredRisk,
                "risk_level",
                "GPR risk seviyesi"
            )}

            ${note(
                "Risk grupları arasındaki getiri farkları "
                +"gözlemsel sonuçlardır. "
                +"Jeopolitik riskin tek başına fiyat değişimine "
                +"neden olduğunu kanıtlamaz. "
                +"Günlük ve aylık seriler ayrı değerlendirilir."
            )}

            ${detailTable(
                "GPR korelasyon detayları",
                filteredCorr
            )}

            ${detailTable(
                "Risk seviyesi detayları",
                filteredRisk
            )}

        </div>
    `;
}


/* ==========================================================
   APRIORI ANALİZİ
   ========================================================== */

function canonicalItem(value){

    if(Array.isArray(value)){

        return JSON.stringify(
            value.map(v=>String(v).trim()).sort()
        );
    }

    return String(value??"").trim();
}


function ruleKey(r){

    return JSON.stringify([

        String(r.dataset??""),
        String(r.asset??""),
        canonicalItem(r.antecedent),
        canonicalItem(r.consequent)

    ]);
}


function ruleRows(name){

    const needed=[

        "dataset",
        "asset",
        "antecedent",
        "consequent",
        "support",
        "confidence",
        "lift"
    ];

    const map=new Map();

    for(const r of report(name)){

        if(!needed.every(k=>Object.hasOwn(r,k))){
            continue;
        }

        if(!canonicalItem(r.antecedent) ||
           !canonicalItem(r.consequent)){
            continue;
        }

        const support=num(r.support);
        const confidence=num(r.confidence);
        const lift=num(r.lift);

        if(support===null ||
           confidence===null ||
           lift===null ||
           support<0 || support>1 ||
           confidence<0 || confidence>1 ||
           lift<0)continue;

        const key=ruleKey(r);

        if(!map.has(key)){
            map.set(key,{
                ...r,
                support,
                confidence,
                lift
            });
        }
    }

    return [...map.values()];
}


function ruleNetwork(rows){

    if(!rows.length){

        return empty(
            "Birliktelik ağı bekleniyor",
            "Geçerli öncül ve sonuç kayıtları gerekli."
        );
    }

    const selected=[...rows]
        .sort((a,b)=>b.lift-a.lift)
        .slice(0,12);

    const left=unique(
        selected.map(r=>canonicalItem(r.antecedent))
    );

    const right=unique(
        selected.map(r=>canonicalItem(r.consequent))
    );

    const H=Math.max(
        300,
        Math.max(left.length,right.length)*37+42
    );

    const W=800;

    const Y=(i,n)=>30+
        (i+.5)*(H-60)/Math.max(n,1);

    const shorten=s=>s.length>33
        ?s.slice(0,30)+"…"
        :s;

    let out=`

        <defs>

            <marker id="q91-arrow"
                markerWidth="7"
                markerHeight="7"
                refX="6"
                refY="3"
                orient="auto">

                <path d="M0 0 L6 3 L0 6 Z"
                    fill="#657da5"/>

            </marker>

        </defs>
    `;

    for(const r of selected){

        const a=canonicalItem(r.antecedent);
        const b=canonicalItem(r.consequent);

        const y1=Y(left.indexOf(a),left.length);
        const y2=Y(right.indexOf(b),right.length);

        const thickness=1+Math.min(4,r.confidence*4);

        out+=`

            <path
                d="M270 ${y1}
                   C365 ${y1} 435 ${y2} 530 ${y2}"
                stroke="${r.lift>1?Q.green:Q.blue}"
                stroke-width="${thickness}"
                stroke-opacity=".44"
                fill="none"
                marker-end="url(#q91-arrow)">

                <title>
                    ${esc(a)} → ${esc(b)}
                    | Lift ${fmt(r.lift,3)}
                    | Güven ${percent(r.confidence)}
                </title>

            </path>
        `;
    }

    left.forEach((label,i)=>{

        const y=Y(i,left.length);

        out+=`
            <circle cx="260" cy="${y}" r="5"
                fill="${Q.gold}">

                <title>${esc(label)}</title>

            </circle>
        `;

        out+=svgText(
            247,y+4,
            shorten(label),
            Q.text,11,"end"
        );
    });

    right.forEach((label,i)=>{

        const y=Y(i,right.length);

        out+=`
            <circle cx="540" cy="${y}" r="5"
                fill="${Q.green}">

                <title>${esc(label)}</title>

            </circle>
        `;

        out+=svgText(
            553,y+4,
            shorten(label),
            Q.text,11
        );
    });

    out+=svgText(260,15,"ÖNCÜL",Q.gold,11,"end");
    out+=svgText(540,15,"SONUÇ",Q.green,11);

    return svgWrap(out,W,H)+`

        <div class="q-small">

            Lift değerine göre ilk ${selected.length} kural.
            Bağlantı kalınlığı güven değerini temsil eder.

        </div>
    `;
}


function ruleScatter(rows){

    if(!rows.length){

        return empty(
            "Dağılım için kural bulunamadı"
        );
    }

    const W=650;
    const H=310;

    let out="";

    for(let i=0;i<=5;i++){

        const x=60+i*110;
        const y=255-i*44;

        out+=`
            <line x1="${x}" y1="35"
                x2="${x}" y2="255"
                stroke="${Q.grid}"/>

            <line x1="60" y1="${y}"
                x2="610" y2="${y}"
                stroke="${Q.grid}"/>
        `;

        out+=svgText(
            x,275,
            percent(i/5,0),
            Q.muted,10,"middle"
        );

        out+=svgText(
            50,y+4,
            percent(i/5,0),
            Q.muted,10,"end"
        );
    }

    for(const r of rows){

        const x=60+r.support*550;
        const y=255-r.confidence*220;

        const radius=2+Math.min(
            5,Math.sqrt(r.lift)
        );

        out+=`
            <circle
                cx="${x}"
                cy="${y}"
                r="${radius}"
                fill="${r.lift>1?Q.green:Q.gold}"
                opacity=".54">

                <title>
                    ${esc(canonicalItem(r.antecedent))}
                    → ${esc(canonicalItem(r.consequent))}
                    | Destek ${percent(r.support)}
                    | Güven ${percent(r.confidence)}
                    | Lift ${fmt(r.lift,3)}
                </title>

            </circle>
        `;
    }

    out+=svgText(
        335,302,
        "Destek (Support)",
        Q.text,12,"middle"
    );

    out+=svgText(
        60,18,
        "Güven (Confidence)",
        Q.text,12
    );

    return svgWrap(out,W,H);
}


function ruleCards(rows){

    if(!rows.length){

        return empty(
            "Bu grupta bağlı kural bulunmuyor"
        );
    }

    return [...rows]
        .sort((a,b)=>b.lift-a.lift)
        .slice(0,4)
        .map(r=>`

            <div class="q-rule">

                <div class="q-label">

                    ${esc(assetName(r.asset))}
                    · ${esc(r.dataset)}

                </div>

                <div class="q-rule-main">

                    ${esc(canonicalItem(r.antecedent))}

                    <span class="q-rule-arrow">→</span>

                    ${esc(canonicalItem(r.consequent))}

                </div>

                <div class="q-rule-values">

                    <span>
                        Destek
                        <b>${percent(r.support)}</b>
                    </span>

                    <span>
                        Güven
                        <b>${percent(r.confidence)}</b>
                    </span>

                    <span>
                        Lift
                        <b>${fmt(r.lift,3)}</b>
                    </span>

                </div>

                <div class="q-small">

                    Öncülün gözlendiği işlemlerin
                    ${percent(r.confidence)} oranında
                    sonuç da gözlenmiştir.

                </div>

            </div>

        `).join("");
}


function aprioriPage(){

    const all=ruleRows("all_rules");

    const strong=ruleRows("strong_rules");

    const validated=ruleRows("validated_rules");

    const distinct=new Map();

    for(const r of [...all,...strong,...validated]){

        const key=ruleKey(r);

        if(!distinct.has(key)){
            distinct.set(key,r);
        }
    }

    const universe=[...distinct.values()];

    const fields=[

        selectField(
            "ruleAsset",
            "Varlık",
            unique(universe.map(r=>r.asset))
        ),

        selectField(
            "ruleDataset",
            "Veri seti",
            unique(universe.map(r=>r.dataset))
        ),

        selectField(
            "ruleResult",
            "Kural sonucu",
            unique(
                universe.map(r=>canonicalItem(r.consequent))
            )
        ),

        selectField(
            "ruleGroup",
            "Kural grubu",
            [
                ["all","Tüm benzersiz kurallar"],
                ["strong","Güçlü kurallar"],
                ["validated","Doğrulanmış kurallar"]
            ],
            false,
            "all"
        )
    ];

    const predicate=r=>

        match(r.asset,getFilter("ruleAsset")) &&

        match(r.dataset,getFilter("ruleDataset")) &&

        match(
            canonicalItem(r.consequent),
            getFilter("ruleResult")
        );

    const filteredAll=universe.filter(predicate);

    const filteredStrong=strong.filter(predicate);

    const filteredValidated=validated.filter(predicate);

    const selected=getFilter("ruleGroup","all");

    const rows=selected==="strong"
        ?filteredStrong
        :selected==="validated"
            ?filteredValidated
            :filteredAll;

    const best=[...rows]
        .sort((a,b)=>b.lift-a.lift)
        .slice(0,10);

    const additional=[

        ["apriori_summary","Apriori özet raporu"],

        ["best_asset_rules","Varlık bazında öne çıkan kurallar"],

        ["category_thresholds","Kategori eşikleri"],

        ["frequent_itemsets","Sık öğe kümeleri"],

        ["rule_validation","Kural doğrulama sonuçları"]
    ];

    return `

        <div class="q-page">

            ${heading(
                "Apriori Analizi",
                "Birliktelik kuralları, koşullar ve birlikte gözlenen sonuçlar.",
                "BİRLİKTELİK KURALLARI"
            )}

            ${filterBar(fields,rows.length)}

            <div class="q-grid4">

                ${card(
                    "Benzersiz kural",
                    universe.length
                        ?fmt(filteredAll.length,0)
                        :"—"
                )}

                ${card(
                    "Güçlü kurallar",
                    reports.strong_rules
                        ?fmt(filteredStrong.length,0)
                        :"—"
                )}

                ${card(
                    "Doğrulanmış kurallar",
                    reports.validated_rules
                        ?fmt(filteredValidated.length,0)
                        :"—",
                    "",
                    "up"
                )}

                ${card(
                    "Ortalama lift",
                    fmt(avg(rows.map(r=>r.lift)),3)
                )}

            </div>

            ${box(
                "Birliktelik Kuralları Ağı",
                ruleNetwork(rows),
                "network"
            )}

            <div class="q-grid2">

                ${box(
                    "Destek ve Güven Dağılımı",
                    ruleScatter(rows),
                    "cluster"
                )}

                ${box(
                    "Lift Karşılaştırması",
                    bars(
                        best.map((r,i)=>({

                            label:"Kural "+(i+1)
                                +" · "+assetName(r.asset),

                            value:r.lift,

                            color:r.lift>1?Q.green:Q.gold
                        })),
                        v=>fmt(v,3)
                    ),
                    "chart",
                    "İLK 10"
                )}

            </div>

            <div class="q-grid2">

                ${box(
                    "Güçlü Kurallar",
                    ruleCards(filteredStrong),
                    "activity"
                )}

                ${box(
                    "Doğrulanmış Kurallar",
                    ruleCards(filteredValidated),
                    "network"
                )}

            </div>

            ${note(
                "Destek birlikte gözlenme oranını, güven koşullu "
                +"gözlenme oranını gösterir. Lift 1'in üzerinde "
                +"olduğunda sonuç, öncül bulunduğunda genel sıklığından "
                +"daha sık gözlenmiştir. Birliktelik nedensellik "
                +"veya gelecekteki başarı garantisi değildir."
            )}

            ${detailTable(
                "Filtrelenmiş benzersiz kurallar",
                rows
            )}

            ${detailTable(
                "Güçlü kuralların tamamı",
                filteredStrong
            )}

            ${detailTable(
                "Doğrulanmış kuralların tamamı",
                filteredValidated
            )}

            ${additional.map(([name,label])=>

                detailTable(label,report(name))

            ).join("")}

        </div>
    `;
}


/* ==========================================================
   KÜMELEME ANALİZİ
   ========================================================== */

function clusteringPage(){

    const source=requiredReport(

        "algorithm_comparison",

        [
            "asset",
            "algorithm",
            "k",
            "silhouette",
            "min_cluster",
            "max_cluster",
            "min_cluster_pct",
            "max_cluster_pct",
            "singleton_clusters"
        ]
    );

    const assets=unique(source.rows.map(r=>r.asset));

    const assetField=selectField(

        "clusterAsset",

        "Varlık",

        assets.map(k=>[k,assetName(k)]),

        false,

        assets[0] ?? "*"
    );

    const selectedAsset=getFilter("clusterAsset");

    const rows=source.rows.filter(r=>
        match(r.asset,selectedAsset)
    );

    const algorithms=unique(
        rows.map(r=>r.algorithm)
    );

    const algorithmField=selectField(

        "clusterAlgorithm",

        "Algoritma",

        algorithms
    );

    const algorithm=getFilter("clusterAlgorithm");

    const selected=rows.filter(r=>
        match(r.algorithm,algorithm)
    );

    const kValues=unique(
        selected.map(r=>r.k)
    ).sort((a,b)=>Number(a)-Number(b));

    const kField=selectField(
        "clusterK",
        "Küme sayısı",
        kValues
    );

    const kFilter=getFilter("clusterK");

    const subset=selected.filter(r=>
        match(r.k,kFilter)
    );

    const acceptedScores=selected.filter(r=>{

        const score=num(r.silhouette);
        const k=num(r.k);

        return score!==null &&
            score>=-1 &&
            score<=1 &&
            k!==null &&
            Number.isInteger(k) &&
            k>=2;
    });

    const series=algorithms
        .filter(a=>match(a,algorithm))
        .map((name,i)=>({

            name,

            color:Q.palette[i%Q.palette.length],

            points:acceptedScores
                .filter(r=>r.algorithm===name)
                .sort((a,b)=>num(a.k)-num(b.k))
                .map(r=>({

                    x:num(r.k),
                    y:num(r.silhouette),
                    label:"K="+r.k
                }))
        }));

    const sizes=report("cluster_sizes")
        .filter(r=>

            match(r.asset,selectedAsset) &&
            match(r.algorithm,algorithm) &&
            match(r.k,kFilter)
        );

    const profiles=report("cluster_profiles")
        .filter(r=>

            match(r.asset,selectedAsset) &&
            match(r.algorithm,algorithm) &&
            match(r.k,kFilter)
        );

    const centers=report("cluster_centers")
        .filter(r=>

            match(r.asset,selectedAsset) &&
            match(r.algorithm,algorithm) &&
            match(r.k,kFilter)
        );

    const warnings=[];

    for(const r of subset){

        const singles=num(r.singleton_clusters);

        if(singles!==null && singles>0){

            warnings.push(

                r.algorithm+" · K="+r.k+
                " sonucunda "+singles+
                " tek elemanlı küme bulunmaktadır."
            );
        }

        const maxPct=num(r.max_cluster_pct);

        if(maxPct!==null &&
           maxPct>=95 &&
           maxPct<=100){

            warnings.push(

                r.algorithm+" · K="+r.k+
                " sonucunda en büyük küme kayıtların %"+
                fmt(maxPct,2)+
                " kadarını içeriyor. Yüksek Silhouette skoru "
                +"dengeli ve anlamlı bir küme yapısını tek başına "
                +"kanıtlamaz."
            );
        }
    }

    const profileValues=[...profiles,...centers];

    const features=unique(
        profileValues.map(r=>r.feature)
    );

    const featureField=selectField(

        "clusterFeature",

        "Profil özelliği",

        features,

        false,

        features[0] ?? "*"
    );

    const selectedFeature=getFilter("clusterFeature");

    const sizeItems=sizes.map(r=>({

        label:String(r.algorithm)
            +" · K="+r.k
            +" · Küme "+r.cluster,

        value:num(r.count),

        color:Q.blue
    })).filter(r=>valid(r.value)&&r.value>=0);

    const profileItems=profiles.filter(r=>

        match(r.feature,selectedFeature)

    ).map((r,i)=>({

        label:r.algorithm+
            " · K="+r.k+
            " · Küme "+r.cluster,

        value:num(r.value),

        color:Q.palette[i%Q.palette.length]
    }));

    const centerItems=centers.filter(r=>

        match(r.feature,selectedFeature)

    ).map((r,i)=>({

        label:r.algorithm+
            " · K="+r.k+
            " · Küme "+r.cluster,

        value:num(r.value),

        color:Q.palette[i%Q.palette.length]
    }));

    const fallbackSizes=subset.flatMap(r=>[

        {
            label:r.algorithm+
                " K="+r.k+" · En küçük",

            value:num(r.min_cluster),

            color:Q.gold
        },

        {
            label:r.algorithm+
                " K="+r.k+" · En büyük",

            value:num(r.max_cluster),

            color:Q.blue
        }
    ]);

    return `

        <div class="q-page">

            ${heading(
                "Kümeleme Analizi",
                "K-Means ve Single Linkage sonuçlarının karşılaştırılması.",
                "DENETİMSİZ ÖĞRENME"
            )}

            ${filterBar(
                [
                    assetField,
                    algorithmField,
                    kField,
                    featureField
                ],
                subset.length
            )}

            ${source.message
                ?note(source.message,"warning")
                :""
            }

            ${warnings.map(w=>note(w,"warning")).join("")}

            ${note("Algoritma karşılaştırması: Altın, gümüş, Brent ve WTI için seçilen K=2, iki kur için K=3. K-Means merkezleri ve profilleri: ayrı deneyde tüm varlıklarda sabit K=3. Single Linkage profilleri: seçilen K. Getiri, SMA uzaklığı ve volatilite yüzde, RSI 0–100 puan, Bollinger konumu birimsiz orandır.")}

            <div class="q-grid2">

                ${box(
                    "Silhouette · Seçilen K deneyi",
                    bars(
                        subset.map((r,i)=>{

                            const score=num(r.silhouette);

                            return {

                                label:r.algorithm+" · K="+r.k,

                                value:score!==null&&
                                    score>=-1&&score<=1
                                    ?score:null,

                                color:Q.palette[i%Q.palette.length]
                            };

                        }),
                        v=>fmt(v,4),
                        {min:-1,max:1}
                    ),
                    "chart"
                )}

                ${box(
                    "K Değerine Göre Silhouette",
                    lineGraph(
                        series,
                        v=>fmt(v,3),
                        {
                            xTicks:unique(
                                acceptedScores.map(r=>r.k)
                            ).map(Number).sort((a,b)=>a-b),

                            xFormatter:v=>"K="+v
                        }
                    ),
                    "activity"
                )}

            </div>

            ${box(

                sizeItems.length
                    ?"Küme Büyüklüğü Dağılımları"
                    :"En Küçük ve En Büyük Kümeler",

                bars(
                    sizeItems.length
                        ?sizeItems
                        :fallbackSizes,
                    v=>fmt(v,0)
                )+
                (
                    sizeItems.length
                    ?""
                    :note(
                        "Tam küme büyüklükleri bağlı olmadığı "
                        +"için yalnızca rapordaki minimum ve "
                        +"maksimum büyüklükler gösteriliyor."
                    )
                ),

                "cluster"
            )}

            <div class="q-grid2">

                ${box(
                    "K-Means Küme Merkezleri · Sabit K=3",
                    centerItems.length
                        ?bars(centerItems)
                        :empty(
                            "Küme merkezleri bekleniyor",
                            "cluster_centers raporu gerekli."
                        ),
                    "cluster"
                )}

                ${box(
                    "Küme Profilleri · K değerleri etikette",
                    profileItems.length
                        ?bars(profileItems)
                        :empty(
                            "Küme profilleri bekleniyor",
                            "cluster_profiles raporu gerekli."
                        ),
                    "activity"
                )}

            </div>

            ${note(
                "K seçimi Silhouette, küme büyüklükleri, tek "
                +"elemanlı kümeler ve profil yorumlarıyla birlikte "
                +"değerlendirilmelidir. Eğri yalnızca mevcut "
                +"deneylerde ölçülen K değerlerini gösterir."
            )}

            ${detailTable(
                "Algoritma karşılaştırma detayları",
                subset
            )}

            ${detailTable(
                "Küme büyüklükleri",
                sizes
            )}

            ${detailTable(
                "Küme merkezleri",
                centers
            )}

            ${detailTable(
                "Küme profilleri",
                profiles
            )}

        </div>
    `;
}


/* ==========================================================
   MODEL LABORATUVARI
   ========================================================== */

const METRICS={

    accuracy:"Doğruluk",

    balanced_accuracy:"Dengeli doğruluk",

    macro_f1:"Makro F1"
};


function metricValue(row,key){

    const value=num(row?.[key]);

    return value!==null && value>=0 && value<=1
        ?value
        :null;
}


function finalModel(key){

    const a=ASSETS[key];

    const finalRows=report("model_final_test")
        .filter(r=>String(r.asset)===String(key));

    if(finalRows.length===1){

        return finalRows[0];
    }

    if(finalRows.length>1){

        return {
            model_name:a.model?.model_name,
            ambiguous:true
        };
    }

    const m=a.model || {};

    if(
        m.split==="test" ||
        m.split==="final_test" ||
        premium.final_metrics_confirmed===true
    ){

        return m;
    }

    return {

        model_name:m.model_name,

        accuracy:m.test_accuracy,

        balanced_accuracy:m.test_balanced_accuracy,

        macro_f1:m.test_macro_f1,

        test_size:m.test_size,

        evaluated_at:m.evaluated_at
    };
}


function finalModelCard(key){

    const a=ASSETS[key];

    const m=finalModel(key);

    const metrics=[
        ["accuracy","Doğruluk"],
        ["balanced_accuracy","Dengeli doğruluk"],
        ["macro_f1","Makro F1"]
    ];

    const hasMetric=metrics.some(
        ([k])=>metricValue(m,k)!==null
    );

    return `

        <div class="q-card q-card-accent">

            <div class="row"
                style="justify-content:space-between">

                <div class="row">

                    <div class="asset-icon">
                        ${esc(a.icon)}
                    </div>

                    <div>

                        <div class="q-modelname">
                            ${esc(a.short)}
                        </div>

                        <div class="q-small">
                            ${esc(
                                m.model_name ||
                                m.algorithm ||
                                "Model adı bekleniyor"
                            )}
                        </div>

                    </div>

                </div>

                ${tag("Nihai test","gold")}

            </div>

            <div class="q-model-score">

                ${metrics.map(([k,label])=>`

                    <div>

                        <b>
                            ${
                                k==="macro_f1"
                                ?fmt(metricValue(m,k),3)
                                :percent(metricValue(m,k),1)
                            }
                        </b>

                        <small>${label}</small>

                    </div>

                `).join("")}

            </div>

            ${
                !hasMetric
                ?`
                    <div class="q-small">
                        ${
                            m.ambiguous
                            ?"Birden fazla nihai model kaydı bulundu."
                            :"Nihai test ayrımı doğrulanmayı bekliyor."
                        }
                    </div>
                `
                :""
            }

        </div>
    `;
}


function laboratoryPage(){

    const source=requiredReport(

        "model_validation",

        [
            "asset",
            "algorithm",
            "accuracy",
            "balanced_accuracy",
            "macro_f1"
        ]
    );

    const rows=source.rows.filter(r=>

        !Object.hasOwn(r,"split") ||
        r.split==="validation" ||
        r.split==="cross_validation"
    );

    const metricField=selectField(

        "modelMetric",

        "Performans metriği",

        Object.entries(METRICS),

        false,

        "balanced_accuracy"
    );

    const assetField=selectField(

        "modelAsset",

        "Varlık",

        unique(rows.map(r=>r.asset))
            .map(k=>[k,assetName(k)])
    );

    const metric=getFilter(
        "modelMetric",
        "balanced_accuracy"
    );

    const selectedAsset=getFilter("modelAsset");

    const filtered=rows.filter(r=>
        match(r.asset,selectedAsset)
    );

    const algorithms=unique(
        filtered.map(r=>r.algorithm)
    );

    const assets=unique(
        filtered.map(r=>r.asset)
    );

    const averages=algorithms.map((name,i)=>{

        const scores=filtered.filter(
            r=>r.algorithm===name
        ).map(r=>metricValue(r,metric))
        .filter(valid);

        return {

            label:name+" · n="+scores.length,

            value:avg(scores),

            color:Q.palette[i%Q.palette.length]
        };
    });

    const baseline=report("model_baseline")
        .filter(r=>

            match(r.asset,selectedAsset) &&

            (
                r.split==="validation" ||
                r.split==="cross_validation"
            )
        );

    const baselineItems=[];

    for(const r of baseline){

        baselineItems.push({

            label:assetName(r.asset)
                +" · "+String(r.algorithm??"Baseline"),

            value:metricValue(r,metric),

            color:Q.gold
        });

        const comparison=filtered.filter(item=>

            item.asset===r.asset &&

            item.split===r.split &&

            item.evaluation_id!==undefined &&

            r.evaluation_id!==undefined &&

            item.evaluation_id===r.evaluation_id
        );

        for(const item of comparison){

            baselineItems.push({

                label:assetName(item.asset)
                    +" · "+item.algorithm,

                value:metricValue(item,metric),

                color:Q.blue
            });
        }
    }

    const heatRows=algorithms.map(a=>({
        key:a,label:a
    }));

    const heatColumns=assets.map(a=>({
        key:a,label:assetName(a)
    }));

    const finalRows=Object.keys(ASSETS)
        .map(key=>({

            asset:key,

            ...finalModel(key)
        }));

    return `

        <div class="q-page">

            ${heading(
                "Model Laboratuvarı",
                "Algoritma performansı, doğrulama sonuçları ve bağımsız test değerlendirmeleri.",
                "MAKİNE ÖĞRENMESİ"
            )}

            <div class="q-grid4">

                ${card(
                    "Sınıflandırma algoritması",
                    fmt(DATA.summary?.algorithm_count,0)
                )}

                ${card(
                    "Karşılaştırılan model",
                    fmt(DATA.summary?.evaluated_models,0)
                )}

                ${card(
                    "Nihai model",
                    fmt(DATA.summary?.final_models,0),
                    "",
                    "gold"
                )}

                ${card(
                    "Bağlı doğrulama kaydı",
                    fmt(rows.length,0)
                )}

            </div>

            ${sectionTitle(
                "Doğrulama Sonuçları",
                "lab"
            )}

            ${filterBar(
                [metricField,assetField],
                filtered.length
            )}

            ${
                source.message
                ?note(source.message,"warning")
                :""
            }

            <div class="q-grid2">

                ${box(

                    METRICS[metric]+" Karşılaştırması",

                    bars(
                        averages,
                        v=>percent(v,2),
                        {min:0,max:1}
                    ),

                    "chart",

                    "DOĞRULAMA"
                )}

                ${box(

                    "Algoritma Performans Haritası",

                    heatmap(

                        heatRows,

                        heatColumns,

                        (r,c)=>{

                            const scores=filtered
                                .filter(item=>

                                    item.algorithm===r.key &&

                                    item.asset===c.key

                                ).map(item=>

                                    metricValue(item,metric)

                                ).filter(valid);

                            return avg(scores);
                        },

                        "score"
                    ),

                    "cluster",

                    METRICS[metric]
                )}

            </div>

            ${note(
                "Grafiklerde aynı algoritmaya ait geçerli "
                +"doğrulama skorlarının aritmetik ortalaması "
                +"gösterilir. n kullanılan skor sayısıdır. "
                +"Sınıf dağılımı dengesiz olduğunda yüksek "
                +"doğruluk yanıltıcı olabilir. Dengeli doğruluk "
                +"ve Makro F1 birlikte incelenmelidir."
            )}

            ${box(

                "Baseline Karşılaştırması",

                baselineItems.length

                    ?bars(
                        baselineItems,
                        v=>percent(v,2),
                        {min:0,max:1}
                    )+note(
                        "Model ve baseline eşleştirmesinde "
                        +"aynı değerlendirme kimliği ve veri "
                        +"bölümü şartı aranır."
                    )

                    :empty(
                        "Baseline sonuçları bekleniyor",
                        "Eşleşen doğrulama raporu gerekli."
                    ),

                "activity"
            )}

            ${sectionTitle(
                "Nihai Modeller · Bağımsız Test",
                "ai"
            )}

            <div class="q-grid3">

                ${Object.keys(ASSETS)
                    .map(finalModelCard)
                    .join("")}

            </div>

            ${note(
                "Nihai test sonuçları model seçiminde kullanılan "
                +"doğrulama skorlarından ayrı tutulur. "
                +"Test performansı gelecekteki başarının garantisi değildir."
            )}

            ${detailTable(
                "Doğrulama deneyleri",
                filtered
            )}

            ${detailTable(
                "Nihai test sonuçları",
                finalRows
            )}

            ${detailTable(
                "Baseline sonuçları",
                baseline
            )}

        </div>
    `;
}


/* ==========================================================
   YAPAY ZEKÂ TAHMİN KARTLARI
   ========================================================== */

function directionInfo(label){

    const value=String(label??"").trim();

    const normalized=value.toLocaleLowerCase("tr-TR");

    if([
        "yükseliş",
        "yukselis",
        "up",
        "artış"
    ].includes(normalized)){

        return {
            label:"Yükseliş",
            color:"up",
            arrow:"↗"
        };
    }

    if([
        "düşüş",
        "dusus",
        "down",
        "azalış"
    ].includes(normalized)){

        return {
            label:"Düşüş",
            color:"down",
            arrow:"↘"
        };
    }

    if([
        "sabit",
        "flat",
        "yatay"
    ].includes(normalized)){

        return {
            label:"Sabit",
            color:"gold",
            arrow:"→"
        };
    }

    return {
        label:value || "Tahmin bekleniyor",
        color:"muted",
        arrow:""
    };
}


function predictionCard(key,side=false){

    const a=ASSETS[key];

    const p=a.prediction || {};

    const m=finalModel(key);

    const modelName=String(

        p.model_name ||

        m.model_name ||

        m.algorithm ||

        a.model?.model_name ||

        "Model bağlantısı bekleniyor"
    );

    const direction=directionInfo(p.label);

    const noProbabilityModel=
        /(^|[^a-z0-9])(gini|id3)([^a-z0-9]|$)/i
            .test(modelName);

    const up=num(p.probability_up);

    const flat=num(p.probability_flat);

    const down=num(p.probability_down);

    const values=[up,flat,down];

    const validProbabilities=

        !noProbabilityModel &&

        p.probability_available===true &&

        values.every(v=>
            v!==null && v>=0 && v<=1
        ) &&

        Math.abs(up+flat+down-1)<=0.001;

    const probs=[

        ["Yükseliş",up,Q.green],

        ["Sabit",flat,Q.gold],

        ["Düşüş",down,Q.red]
    ];

    const metrics=[

        ["accuracy","Test doğruluğu"],

        ["balanced_accuracy","Dengeli doğruluk"],

        ["macro_f1","Makro F1"]
    ];

    return `

        <section class="q-pred-card
            ${side?"q-side-ai":""}">

            <div class="q-pred-head">

                <div class="row">

                    <div class="asset-icon">
                        ${esc(a.icon)}
                    </div>

                    <div>

                        <div class="q-pred-asset">
                            ${esc(a.short)}
                        </div>

                        <div class="q-pred-symbol">
                            ${esc(a.symbol)}
                        </div>

                    </div>

                </div>

                ${tag("AI","gold")}

            </div>

            <div class="q-pred-body">

                <div class="q-label">Seçilen model</div>

                <div class="q-modelname"
                    style="margin-top:5px">

                    ${esc(modelName)}

                </div>

                <div style="margin-top:15px">

                    <div class="q-label">
                        Model tahmini
                    </div>

                    <div class="q-direction ${direction.color}">

                        ${esc(direction.arrow)}

                        ${esc(direction.label)}

                    </div>

                </div>

                <div class="q-small">

                    Veri tarihi ·
                    ${esc(p.as_of ?? "—")}

                    <br>

                    Tahmin ufku ·
                    ${esc(p.horizon ?? "—")}

                </div>

                ${
                    validProbabilities

                    ?`

                        <div style="margin-top:17px">

                            <div class="q-label">
                                Sınıf olasılıkları
                            </div>

                            ${probs.map(([label,value,color])=>`

                                <div class="q-prob-row">

                                    <span>${label}</span>

                                    <div class="q-track">

                                        <div class="q-fill"
                                            style="
                                                width:${value*100}%;
                                                left:0;
                                                background:${color};
                                            ">
                                        </div>

                                    </div>

                                    <strong style="color:${color}">
                                        ${percent(value,1)}
                                    </strong>

                                </div>

                            `).join("")}

                        </div>

                        <div class="q-small"
                            style="margin-top:12px">

                            Model olasılıklarıdır.
                            Kalibrasyon varsayılmamıştır.

                        </div>

                    `

                    :`

                        <div class="q-note"
                            style="margin-top:16px">

                            ${
                                noProbabilityModel ||
                                p.probability_available===false

                                ?"Bu model için sınıf olasılığı sunulmuyor."

                                :"Doğrulanmış üç sınıf olasılığı bulunmuyor."
                            }

                        </div>

                    `
                }

            </div>

            <div class="q-pred-metrics">

                ${metrics.map(([key,label])=>`

                    <div class="q-pred-metric">

                        <b>
                            ${
                                key==="macro_f1"
                                ?fmt(metricValue(m,key),3)
                                :percent(metricValue(m,key),1)
                            }
                        </b>

                        <span>${label}</span>

                    </div>

                `).join("")}

            </div>

        </section>
    `;
}


function predictionPage(){

    const keys=Object.keys(ASSETS);

    const count=keys.filter(k=>

        ASSETS[k].prediction?.label!==undefined &&

        ASSETS[k].prediction?.label!==null

    ).length;

    return `

        <div class="q-page">

            ${heading(
                "Yapay Zekâ Tahminleri",
                "Altı finansal varlık için kaydedilmiş model çıktıları.",
                "BORSAIQ INTELLIGENCE"
            )}

            <div class="row" style="flex-wrap:wrap">

                ${tag(
                    count+" / "+keys.length+" bağlı tahmin",
                    "green"
                )}

                ${tag("Tarihsel gözlemler")}

                ${tag("Nihai test metrikleri")}

            </div>

            <div class="q-pred-grid">

                ${keys.map(k=>

                    predictionCard(k)

                ).join("")}

            </div>

            ${note(
                "Sınıf olasılıkları modelin çıktılarıdır. "
                +"Kalibre edilmiş güven düzeyi veya başarı "
                +"garantisi olarak yorumlanmamalıdır. "
                +"Tahminler akademik araştırma amaçlıdır "
                +"ve yatırım tavsiyesi değildir.",
                "warning"
            )}

        </div>
    `;
}


/* ==========================================================
   ESKİ ANALİZ TABLOLARINI KORUMA
   ========================================================== */

function legacyAnalysis(page){

    const source=DATA.analysis?.[page];

    if(!source ||
       !Array.isArray(source.columns) ||
       !Array.isArray(source.rows) ||
       !source.rows.length)return "";

    const rows=source.rows.map(r=>{

        if(!Array.isArray(r))return r;

        return Object.fromEntries(
            source.columns.map((c,i)=>[c,r[i]])
        );
    });

    return detailTable(
        "Mevcut bağlı analiz raporu",
        rows,
        source.columns
    );
}


/* ==========================================================
   SAYFA YÖNETİMİ
   ========================================================== */

function bindPremiumEvents(){

    document.querySelectorAll(
        "[data-q-filter]"
    ).forEach(el=>{

        el.onchange=()=>{

            filters[el.dataset.qFilter]=el.value;

            render();
        };
    });

    tableRegistry.forEach(drawTable);
}


function updateStatus(){

    const count=Object.values(ASSETS)
        .reduce((s,a)=>s+(a.rows?.length||0),0);

    const status=byId("dataStatus");

    if(status){

        status.textContent=count
            ?"Tarihsel veri"
            :"Veri bekleniyor";
    }

    const footer=byId("bottomStatus");

    if(footer){

        footer.textContent=

            "Tarihsel veri · "+

            count.toLocaleString("tr-TR")+

            " fiyat kaydı";
    }

    const clock=byId("clock");

    if(clock){

        clock.title="Yerel saat · Canlı piyasa bağlantısı değildir";
    }

    const dot=document.querySelector(".status .dot");

    if(dot){

        dot.style.background=Q.gold;
    }
}


function sidePanels(){

    const right=byId("rightbar");

    if(!right)return;

    const a=ASSETS[state.asset];

    right.innerHTML=

        renderWatchlist()+

        predictionCard(state.asset,true)+

        technicalPanel(a)+

        performancePanel(a);
}


function renderPremium(){

    const app=byId("app");

    if(!app)return;

    tableRegistry=[];

    const isOverview=state.page==="overview";

    const isAsset=state.page==="asset";

    app.classList.toggle(
        "q-wide",
        !isOverview&&!isAsset
    );

    if(isOverview){

        oldRender();

        sidePanels();

        bindAssetButtons();

        updateStatus();

        return;
    }

    if(typeof chart!=="undefined" && chart){

        chart.destroy();

        chart=null;
    }

    app.classList.remove("focus");

    renderNav();

    renderTicker();

    const focusButton=byId("focusButton");

    if(focusButton)focusButton.disabled=true;

    const pages={

        asset:assetPage,

        economy:economicPage,

        geopolitics:gprPage,

        apriori:aprioriPage,

        clustering:clusteringPage,

        laboratory:laboratoryPage,

        prediction:predictionPage
    };

    const pageFunction=pages[state.page];

    if(!pageFunction){

        oldRender();

        return;
    }

    const content=byId("content");

    const right=byId("rightbar");

    try{

        content.innerHTML=pageFunction();

        if(
            ["economy","geopolitics","apriori",
             "clustering","laboratory"].includes(state.page)
        ){

            content.insertAdjacentHTML(
                "beforeend",
                legacyAnalysis(state.page)
            );
        }

        if(isAsset){

            sidePanels();

        }else if(right){

            right.innerHTML="";
        }

        if(premium.warnings?.length){

            content.insertAdjacentHTML(

                "beforeend",

                note(
                    premium.warnings.join(" | "),
                    "warning"
                )
            );
        }

        bindAssetButtons();

        bindPremiumEvents();

        updateStatus();

    }catch(error){

        console.error("BorsaIQ 9.1:",error);

        content.innerHTML=

            note(
                "Bu sayfadaki rapor yapısı işlenemedi. "
                +String(error.message),
                "warning"
            );

        bindAssetButtons();
    }
}


render=renderPremium;

render();

})();

