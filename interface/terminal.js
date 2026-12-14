

const DATA = __BIQ_DATA__;

const $ = id => document.getElementById(id);

const C = {
    grid:"#182230",
    border:"#1c2636",
    muted:"#8491a7",
    text:"#dce5f2",
    gold:"#d8b66a",
    green:"#20d6a0",
    red:"#f26479",
    blue:"#60a5fa",
    purple:"#ad91ff",
    orange:"#ee985c"
};


const ICONS = {

    menu:
        '<path d="M4 6H20M4 12H20M4 18H20"/>',

    dashboard:
        '<rect x="3" y="3" width="7" height="7" rx="1"/>'+
        '<rect x="14" y="3" width="7" height="7" rx="1"/>'+
        '<rect x="3" y="14" width="7" height="7" rx="1"/>'+
        '<rect x="14" y="14" width="7" height="7" rx="1"/>',

    chart:
        '<path d="M3 3V21H21"/>'+
        '<path d="M6 16L11 10L15 13L21 5"/>',

    candle:
        '<path d="M6 3V8M6 16V21M17 2V5M17 13V20"/>'+
        '<rect x="3" y="8" width="6" height="8" rx="1"/>'+
        '<rect x="14" y="5" width="6" height="8" rx="1"/>',

    economy:
        '<path d="M3 9L12 3L21 9ZM3 21H21M5 18H19"/>'+
        '<path d="M7 11V16M12 11V16M17 11V16"/>',

    globe:
        '<circle cx="12" cy="12" r="9"/>'+
        '<ellipse cx="12" cy="12" rx="4" ry="9"/>'+
        '<path d="M3 12H21M5 7H19M5 17H19"/>',

    network:
        '<circle cx="5" cy="6" r="3"/>'+
        '<circle cx="19" cy="6" r="3"/>'+
        '<circle cx="12" cy="18" r="3"/>'+
        '<path d="M8 6H16M6 9L10 15M18 9L14 15"/>',

    cluster:
        '<circle cx="7" cy="7" r="4"/>'+
        '<circle cx="17" cy="7" r="4"/>'+
        '<circle cx="12" cy="17" r="4"/>',

    lab:
        '<path d="M9 3H15M10 3V10L4 19Q3 21 6 21H18Q21 21 20 19L14 10V3"/>'+
        '<path d="M7 15H17"/>',

    ai:
        '<rect x="5" y="5" width="14" height="14" rx="3"/>'+
        '<rect x="9" y="9" width="6" height="6" rx="1"/>'+
        '<path d="M9 2V5M15 2V5M9 19V22M15 19V22M2 9H5M2 15H5M19 9H22M19 15H22"/>',

    watch:
        '<path d="M12 3L15 9L22 10L17 15L18 22L12 19L6 22L7 15L2 10L9 9Z"/>',

    expand:
        '<path d="M8 3H3V8M16 3H21V8M3 16V21H8M21 16V21H16"/>',

    reset:
        '<path d="M3 12A9 9 0 1 1 6 19M3 5V12H10"/>',

    plus:
        '<path d="M5 12H19M12 5V19"/>',

    minus:
        '<path d="M5 12H19"/>',

    cross:
        '<circle cx="12" cy="12" r="7"/>'+
        '<path d="M12 2V7M12 17V22M2 12H7M17 12H22"/>',

    trend:
        '<path d="M4 19L20 5"/>'+
        '<circle cx="4" cy="19" r="2"/>'+
        '<circle cx="20" cy="5" r="2"/>',

    trash:
        '<path d="M4 6H20M9 6V3H15V6M6 6L8 21H16L18 6"/>',

    database:
        '<ellipse cx="12" cy="5" rx="8" ry="3"/>'+
        '<path d="M4 5V19C4 23 20 23 20 19V5M4 12C4 16 20 16 20 12"/>',

    activity:
        '<path d="M2 12H7L10 4L14 20L17 12H22"/>',

    calendar:
        '<rect x="3" y="5" width="18" height="16" rx="2"/>'+
        '<path d="M7 3V7M17 3V7M3 11H21"/>'
};


function icon(name){
    return `<svg viewBox="0 0 24 24"
        aria-hidden="true">${ICONS[name] || ""}</svg>`;
}


function esc(value){

    return String(value ?? "")
        .replaceAll("&","&amp;")
        .replaceAll("<","&lt;")
        .replaceAll(">","&gt;")
        .replaceAll('"',"&quot;")
        .replaceAll("'","&#39;");
}


const NAV = [
    ["overview","Genel Bakış","dashboard"],
    ["asset","Varlık Analizi","candle"],
    ["economy","Ekonomik Analiz","economy"],
    ["geopolitics","Jeopolitik Risk","globe"],
    ["apriori","Apriori Analizi","network"],
    ["clustering","Kümeleme Analizi","cluster"],
    ["laboratory","Model Laboratuvarı","lab"],
    ["prediction","Yapay Zekâ Tahmini","ai"]
];


const ASSETS = DATA.assets;

for(const a of Object.values(ASSETS)){

    a.rows = a.records.map(row =>
        Object.fromEntries(
            a.columns.map((key,i)=>[key,row[i]])
        )
    );

    delete a.records;
}


const state = {

    asset:"gold",
    page:"overview",
    range:"6A",
    mode:"candle",
    crosshair:true,
    drawing:false,

    indicators:{
        sma20:true,
        sma50:true,
        sma200:true,
        bb:true
    }

};


const finite = value =>
    typeof value === "number" && Number.isFinite(value);


function format(value,precision=2){

    if(!finite(value)) return "—";

    return value.toLocaleString("tr-TR",{
        minimumFractionDigits:precision,
        maximumFractionDigits:precision
    });
}


function pct(value){

    if(!finite(value))return "—";

    return (value>0?"+":"")+format(value,2)+"%";
}


function colorClass(value){

    if(!finite(value) || value===0)return "muted";

    return value>0?"up":"down";
}


function probability(value){

    if(!finite(value) || value<0 || value>1){
        return "—";
    }

    return format(value*100,2)+"%";
}


function lastOf(a){
    return a.rows[a.rows.length-1];
}


function changeOf(a){

    const rows=a.rows;

    if(rows.length<2)return null;

    const prev=rows[rows.length-2].close;
    const current=lastOf(a).close;

    if(!finite(prev) || prev<=0)return null;

    return (current/prev-1)*100;
}


function dateText(value){

    if(!value)return "—";

    const parts=value.slice(0,10).split("-");

    return parts.reverse().join(".");
}


function emptyState(title,description){

    return `
        <div class="empty">
            ${icon("database")}
            <strong>${esc(title)}</strong>
            <span>${esc(description)}</span>
        </div>
    `;
}


function panel(title,iconName,body,extra=""){

    return `
        <section class="panel">
            <div class="panel-head">
                <div class="panel-title">
                    ${icon(iconName)}
                    ${esc(title)}
                </div>
                <span class="panel-sub">${esc(extra)}</span>
            </div>
            ${body}
        </section>
    `;
}


function renderNav(){

    $("navigation").innerHTML=NAV.map(([id,name,ic])=>`

        <button
            class="nav-btn ${state.page===id?"active":""}"
            data-page="${id}"
            title="${name}"
            aria-label="${name}"
        >
            ${icon(ic)}
            <span class="nav-label">${name}</span>
        </button>

    `).join("");

    $("navigation").querySelectorAll("button").forEach(btn=>{

        btn.onclick=()=>{

            state.page=btn.dataset.page;

            if(window.innerWidth<940){
                $("app").classList.remove("expanded");
            }

            $("app").classList.remove("focus");

            render();
        };
    });

    $("breadcrumb").textContent=
        NAV.find(n=>n[0]===state.page)[1];
}


function renderTicker(){

    $("ticker").innerHTML=Object.entries(ASSETS)
        .map(([key,a])=>{

            const last=lastOf(a);
            const change=changeOf(a);

            return `
                <button class="ticker-item
                    ${key===state.asset?"selected":""}"
                    data-asset="${key}">

                    <span class="ticker-name">
                        ${esc(a.short)}
                    </span>

                    <span class="ticker-unit">
                        ${esc(a.currency)}
                    </span>

                    <span class="ticker-price mono">
                        ${format(last?.close,a.precision)}
                    </span>

                    <span class="ticker-change
                        ${colorClass(change)}">

                        ${pct(change)}

                    </span>

                </button>
            `;
        }).join("");
}


function renderWatchlist(){

    let body=`
        <div class="watch-head">
            <span>VARLIK</span>
            <span>SON FİYAT</span>
            <span>DEĞİŞİM</span>
        </div>
    `;

    body+=Object.entries(ASSETS).map(([key,a])=>{

        const change=changeOf(a);

        return `
            <button class="watch-item
                ${key===state.asset?"selected":""}"
                data-asset="${key}">

                <span>
                    <span class="watch-symbol">
                        ${esc(a.short)}
                    </span>
                    <span class="watch-code">
                        ${esc(a.symbol)}
                    </span>
                </span>

                <span class="watch-price">
                    ${format(lastOf(a)?.close,a.precision)}
                </span>

                <span class="watch-change
                    ${colorClass(change)}">

                    ${pct(change)}

                </span>

            </button>
        `;
    }).join("");

    return panel("Takip Listesi","watch",body,"6 VARLIK");
}


function detailRow(label,value,cls=""){

    return `
        <div class="detail-row">
            <span>${esc(label)}</span>
            <strong class="${cls}">${esc(value)}</strong>
        </div>
    `;
}


function technicalPanel(a){

    const r=lastOf(a);

    let body='<div class="details">';

    body+=detailRow(
        "RSI · 14",
        format(r?.rsi)
    );

    body+=detailRow(
        "MACD",
        format(r?.macd,4),
        colorClass(r?.macd)
    );

    body+=detailRow(
        "SMA · 20",
        format(r?.sma20,a.precision)
    );

    body+=detailRow(
        "SMA · 50",
        format(r?.sma50,a.precision)
    );

    body+=detailRow(
        "SMA · 200",
        format(r?.sma200,a.precision)
    );

    body+=detailRow(
        "Bollinger üst",
        format(r?.bb_upper,a.precision)
    );

    body+=detailRow(
        "Bollinger alt",
        format(r?.bb_lower,a.precision)
    );

    body+="</div>";

    return panel(
        "Teknik Göstergeler",
        "activity",
        body,
        "GÜNLÜK"
    );
}


function historicalChange(a,days){

    const rows=a.rows;

    if(rows.length<2)return null;

    const end=lastOf(a);

    const target=new Date(end.date+"T00:00:00Z");

    target.setUTCDate(target.getUTCDate()-days);

    const targetDate=target.toISOString().slice(0,10);

    let base=null;

    for(let i=rows.length-2;i>=0;i--){

        if(rows[i].date<=targetDate){
            base=rows[i];
            break;
        }
    }

    if(!base || base.close<=0)return null;

    return (end.close/base.close-1)*100;
}


function performancePanel(a){

    const periods=[
        ["1 Hafta",7],
        ["1 Ay",30],
        ["3 Ay",90],
        ["6 Ay",180],
        ["1 Yıl",365],
        ["5 Yıl",1825]
    ];

    const body=`
        <div class="performance">

            ${periods.map(([name,days])=>{

                const value=historicalChange(a,days);

                return `
                    <div class="perf">
                        <small>${name}</small>
                        <b class="${colorClass(value)}">
                            ${pct(value)}
                        </b>
                    </div>
                `;

            }).join("")}

        </div>
    `;

    return panel(
        "Tarihsel Performans",
        "calendar",
        body
    );
}


function aiPanel(a){

    const m=a.model;
    const p=a.prediction;

    const validProbabilities=
        finite(p?.probability_up)
        && finite(p?.probability_down)
        && p.probability_up>=0
        && p.probability_up<=1
        && p.probability_down>=0
        && p.probability_down<=1
        && Math.abs(
            p.probability_up+p.probability_down-1
        )<0.001;

    let body=`
        <section class="panel ai-panel">

        <div class="panel-head">

            <div class="panel-title">
                ${icon("ai")}
                BorsaIQ Intelligence
            </div>

            <span class="panel-sub gold">AI</span>

        </div>

        <div class="ai-body">

            <div class="ai-model">
                ${esc(m?.model_name || "Model bağlantısı bekleniyor")}
            </div>

            <div class="ai-caption">
                ${esc(a.name)} ·
                ${esc(p?.horizon || "Tahmin ufku belirtilmedi")}
            </div>
    `;

    if(validProbabilities){

        body+=`
            <div class="prediction">
                <span>Tahmin</span>
                <strong>${esc(p.label || "—")}</strong>
            </div>

            <div class="probability-bar">
                <div class="prob-up"
                    style="width:${p.probability_up*100}%">
                </div>

                <div class="prob-down"
                    style="width:${p.probability_down*100}%">
                </div>
            </div>

            <div class="row"
                style="justify-content:space-between;font-size:11px">

                <span class="up">
                    Yükseliş ${probability(p.probability_up)}
                </span>

                <span class="down">
                    Düşüş ${probability(p.probability_down)}
                </span>

            </div>

            <div class="ai-caption" style="margin-top:10px">
                Gözlem tarihi · ${esc(p.as_of || "—")}
            </div>
        `;

    }else{

        body+=`
            <div class="ai-caption" style="margin-top:14px">
                Doğrulanmış tahmin sonucu bulunmuyor.
            </div>
        `;
    }

    body+=`
        </div>

        <div class="metrics">

            <div class="metric">
                <div class="metric-value">
                    ${probability(m?.accuracy)}
                </div>
                <div class="metric-label">Accuracy</div>
            </div>

            <div class="metric">
                <div class="metric-value">
                    ${probability(m?.balanced_accuracy)}
                </div>
                <div class="metric-label">Balanced Acc.</div>
            </div>

            <div class="metric">
                <div class="metric-value">
                    ${format(m?.macro_f1,3)}
                </div>
                <div class="metric-label">Macro F1</div>
            </div>

        </div>

        </section>
    `;

    return body;
}


function projectSummary(){

    const s=DATA.summary;

    const cards=[
        ["Tarihsel fiyat kaydı",s.record_count],
        ["Algoritma",s.algorithm_count],
        ["Değerlendirilen model",s.evaluated_models],
        ["Nihai model",s.final_models]
    ];

    return `
        <div class="summary-grid">

        ${cards.map(([name,value])=>`

            <div class="summary-card">

                <small>${name}</small>

                <b>${Number(value).toLocaleString("tr-TR")}</b>

            </div>

        `).join("")}

        </div>
    `;
}


function dataTable(columns,rows){

    if(!Array.isArray(columns) ||
       !Array.isArray(rows) ||
       rows.length===0){

        return emptyState(
            "Analiz verisi bekleniyor",
            "Sonuç tablosu bağlandığında burada görüntülenecek."
        );
    }

    return `
        <div class="table-wrap">

            <table>

                <thead>
                    <tr>
                        ${columns.map(c=>`
                            <th>${esc(c)}</th>
                        `).join("")}
                    </tr>
                </thead>

                <tbody>

                ${rows.map(row=>`

                    <tr>
                        ${columns.map((c,i)=>{

                            const value=Array.isArray(row)
                                ?row[i]
                                :row[c];

                            return `<td>${esc(value ?? "—")}</td>`;

                        }).join("")}
                    </tr>

                `).join("")}

                </tbody>

            </table>

        </div>
    `;
}


function modelTable(){

    const rows=Object.values(ASSETS).map(a=>[

        a.short,
        a.model?.model_name ?? "—",
        probability(a.model?.accuracy),
        probability(a.model?.balanced_accuracy),
        format(a.model?.macro_f1,4),
        a.model?.test_size ?? "—",
        a.model?.evaluated_at ?? "—"

    ]);

    return panel(
        "Nihai Model Karşılaştırması",
        "lab",
        dataTable(
            [
                "Varlık",
                "Model",
                "Accuracy",
                "Balanced Accuracy",
                "Macro F1",
                "Test sayısı",
                "Değerlendirme"
            ],
            rows
        )
    );
}


function bindAssetButtons(){

    document.querySelectorAll("[data-asset]").forEach(btn=>{

        btn.onclick=()=>{

            state.asset=btn.dataset.asset;

            if(!["overview","asset","prediction"].includes(state.page)){
                state.page="asset";
            }

            render();
        };
    });
}


/* ==========================================================
   FINANCIAL CHART ENGINE
   ========================================================== */

let chart=null;


class FinancialChart{

    constructor(canvas,asset){

        this.canvas=canvas;
        this.ctx=canvas.getContext("2d");
        this.asset=asset;
        this.rows=asset.rows;

        this.start=0;
        this.end=this.rows.length;

        this.pointer=null;
        this.drag=null;
        this.lines=[];
        this.pendingLine=null;

        this.frame=null;

        this.resizeObserver=new ResizeObserver(
            ()=>this.resize()
        );

        this.resizeObserver.observe(canvas.parentElement);

        this.bind();
        this.setRange(state.range);
        this.resize();
    }


    destroy(){

        this.resizeObserver.disconnect();

        if(this.frame){
            cancelAnimationFrame(this.frame);
        }
    }


    resize(){

        const rect=this.canvas.getBoundingClientRect();

        this.w=Math.max(100,rect.width);
        this.h=Math.max(100,rect.height);

        const ratio=Math.min(
            window.devicePixelRatio || 1,2
        );

        this.canvas.width=Math.round(this.w*ratio);
        this.canvas.height=Math.round(this.h*ratio);

        this.ctx.setTransform(ratio,0,0,ratio,0,0);

        this.draw();
    }


    requestDraw(){

        if(this.frame)return;

        this.frame=requestAnimationFrame(()=>{

            this.frame=null;
            this.draw();

        });
    }


    setRange(range){

        state.range=range;

        const n=this.rows.length;

        this.end=n;

        if(!n){
            this.start=0;
            return;
        }

        const days={
            "1A":30,
            "3A":90,
            "6A":180,
            "1Y":365,
            "5Y":1825
        };

        if(range==="Tümü"){

            this.start=0;

        }else{

            const d=new Date(
                this.rows[n-1].date+"T00:00:00Z"
            );

            d.setUTCDate(d.getUTCDate()-days[range]);

            const target=d.toISOString().slice(0,10);

            this.start=this.rows.findIndex(
                r=>r.date>=target
            );

            if(this.start<0)this.start=0;
        }

        this.pointer=null;

        this.requestDraw();
        this.updateButtons();
    }


    updateButtons(){

        document.querySelectorAll("[data-range]").forEach(b=>{

            b.classList.toggle(
                "active",
                b.dataset.range===state.range
            );
        });
    }


    zoom(factor,anchor=.5){

        const n=this.rows.length;

        if(!n)return;

        const old=this.end-this.start;

        const count=Math.min(
            n,
            Math.max(
                Math.min(12,n),
                Math.round(old*factor)
            )
        );

        const center=this.start+old*anchor;

        this.start=Math.max(
            0,
            Math.min(
                n-count,
                Math.round(center-count*anchor)
            )
        );

        this.end=this.start+count;

        state.range="";

        this.updateButtons();
        this.requestDraw();
    }


    bind(){

        const canvas=this.canvas;

        const point=e=>{

            const r=canvas.getBoundingClientRect();

            return {
                x:e.clientX-r.left,
                y:e.clientY-r.top
            };
        };


        canvas.addEventListener("wheel",e=>{

            if(!this.rows.length)return;

            e.preventDefault();

            const p=point(e);

            const anchor=Math.max(
                0,
                Math.min(1,p.x/Math.max(1,this.w-78))
            );

            this.zoom(e.deltaY>0?1.2:.83,anchor);

        },{passive:false});


        canvas.addEventListener("pointerdown",e=>{

            if(!this.rows.length)return;

            const p=point(e);

            canvas.setPointerCapture(e.pointerId);

            if(state.drawing && this.priceScale){

                const scale=this.priceScale;

                if(p.y<scale.top || p.y>scale.bottom)return;

                const index=Math.max(
                    this.start,
                    Math.min(
                        this.end-1,
                        this.start+Math.floor(
                            p.x/this.plotWidth*
                            (this.end-this.start)
                        )
                    )
                );

                const value=scale.max-
                    (p.y-scale.top)/
                    (scale.bottom-scale.top)*
                    (scale.max-scale.min);

                const entry={index,value};

                if(!this.pendingLine){

                    this.pendingLine=entry;

                }else{

                    this.lines.push([
                        this.pendingLine,
                        entry
                    ]);

                    this.pendingLine=null;
                }

                this.requestDraw();

                return;
            }

            this.drag={
                x:p.x,
                start:this.start,
                count:this.end-this.start
            };
        });


        canvas.addEventListener("pointermove",e=>{

            const p=point(e);

            this.pointer=p;

            if(this.drag){

                const shift=Math.round(
                    (this.drag.x-p.x)/
                    Math.max(1,this.plotWidth)*
                    this.drag.count
                );

                this.start=Math.max(
                    0,
                    Math.min(
                        this.rows.length-this.drag.count,
                        this.drag.start+shift
                    )
                );

                this.end=this.start+this.drag.count;

                state.range="";
                this.updateButtons();
            }

            this.requestDraw();
        });


        const release=()=>{

            this.drag=null;

        };

        canvas.addEventListener("pointerup",release);
        canvas.addEventListener("pointercancel",release);

        canvas.addEventListener("pointerleave",()=>{

            if(!this.drag){
                this.pointer=null;
                this.requestDraw();
            }
        });

        canvas.addEventListener("dblclick",()=>{

            this.setRange("6A");
        });
    }


    text(text,x,y,color=C.muted,size=10,align="left"){

        const g=this.ctx;

        g.fillStyle=color;
        g.font=`${size}px "Segoe UI",Arial,sans-serif`;
        g.textAlign=align;
        g.textBaseline="middle";

        g.fillText(String(text),x,y);
    }


    line(x1,y1,x2,y2,color,width=1,dash=[]){

        const g=this.ctx;

        g.beginPath();
        g.setLineDash(dash);
        g.strokeStyle=color;
        g.lineWidth=width;

        g.moveTo(x1,y1);
        g.lineTo(x2,y2);
        g.stroke();

        g.setLineDash([]);
    }


    makeScale(values,top,bottom,padding=.08){

        const available=values.filter(finite);

        let min=0;
        let max=1;

        if(available.length){

            min=Infinity;
            max=-Infinity;

            for(const v of available){
                if(v<min)min=v;
                if(v>max)max=v;
            }

            let spread=max-min;

            if(spread===0){

                spread=Math.abs(max)*.02 || 1;

                min-=spread;
                max+=spread;

            }else{

                min-=spread*padding;
                max+=spread*padding;
            }
        }

        return {
            min,max,top,bottom,
            y:v=>bottom-(v-min)/(max-min)*(bottom-top)
        };
    }


    series(rows,key,scale,color,width=1.3){

        const g=this.ctx;

        g.beginPath();

        let started=false;

        rows.forEach((r,i)=>{

            const value=r[key];

            if(!finite(value)){

                started=false;
                return;
            }

            const x=this.x(i);
            const y=scale.y(value);

            if(!started){

                g.moveTo(x,y);
                started=true;

            }else{

                g.lineTo(x,y);
            }
        });

        g.strokeStyle=color;
        g.lineWidth=width;
        g.stroke();
    }


    draw(){

        if(!this.w || !this.h)return;

        const g=this.ctx;

        g.clearRect(0,0,this.w,this.h);

        const rows=this.rows.slice(
            this.start,
            this.end
        );

        const n=rows.length;

        const W=Math.max(50,this.w-78);
        const H=this.h-25;

        this.plotWidth=W;

        const priceTop=20;
        const priceBottom=H*.55;

        const volTop=H*.55+22;
        const volBottom=H*.67;

        const macdTop=H*.67+23;
        const macdBottom=H*.83;

        const rsiTop=H*.83+22;
        const rsiBottom=H;

        this.x=i=>(i+.5)*W/Math.max(1,n);

        // Kılavuz çizgileri

        for(let i=0;i<=6;i++){

            const x=W*i/6;

            this.line(x,0,x,H,C.grid);
        }

        for(let i=0;i<=5;i++){

            const y=priceTop+
                (priceBottom-priceTop)*i/5;

            this.line(0,y,W,y,C.grid);
        }

        for(const y of [
            priceBottom,
            volBottom,
            macdBottom,
            rsiBottom
        ]){
            this.line(0,y,this.w,y,C.border);
        }

        this.line(W,0,W,H,C.border);

        this.text("HACİM",10,priceBottom+12,C.muted,10);
        this.text("MACD  12 · 26 · 9",10,volBottom+12,C.muted,10);
        this.text("RSI  14",10,macdBottom+12,C.muted,10);

        if(!n){

            this.text(
                "BorsaIQ",
                W/2,
                priceBottom*.43,
                "#283548",
                Math.min(44,W/6),
                "center"
            );

            this.text(
                "Fiyat verisi bekleniyor",
                W/2,
                priceBottom*.61,
                C.muted,
                13,
                "center"
            );

            this.text(
                "Hacim verisi yok",
                W/2,
                (volTop+volBottom)/2,
                C.muted,11,"center"
            );

            this.text(
                "MACD hesaplanamadı",
                W/2,
                (macdTop+macdBottom)/2,
                C.muted,11,"center"
            );

            this.text(
                "RSI hesaplanamadı",
                W/2,
                (rsiTop+rsiBottom)/2,
                C.muted,11,"center"
            );

            return;
        }


        const hasOHLC=rows.some(r=>
            finite(r.open) &&
            finite(r.high) &&
            finite(r.low)
        );

        const candleMode=
            state.mode==="candle" && hasOHLC;

        let values=[];

        for(const r of rows){

            values.push(r.close);

            if(candleMode){

                values.push(r.high,r.low);
            }

            if(state.indicators.sma20)values.push(r.sma20);
            if(state.indicators.sma50)values.push(r.sma50);
            if(state.indicators.sma200)values.push(r.sma200);

            if(state.indicators.bb){

                values.push(r.bb_upper,r.bb_lower);
            }
        }

        const price=this.makeScale(
            values,priceTop,priceBottom
        );

        this.priceScale=price;


        // Fiyat ekseni

        for(let i=0;i<=5;i++){

            const value=price.max-
                (price.max-price.min)*i/5;

            this.text(
                format(value,this.asset.precision),
                W+7,
                price.y(value),
                C.muted,
                10
            );
        }

        const step=W/n;
        const barWidth=Math.max(.7,Math.min(12,step*.68));

        g.save();

        g.beginPath();

        g.rect(0,priceTop,W,priceBottom-priceTop);
        g.clip();


        // Bollinger alanı

        if(state.indicators.bb){

            let segment=[];

            const fillBand=()=>{

                if(segment.length<2){
                    segment=[];
                    return;
                }

                g.beginPath();

                segment.forEach(([i,r],j)=>{

                    const x=this.x(i);
                    const y=price.y(r.bb_upper);

                    if(j===0)g.moveTo(x,y);
                    else g.lineTo(x,y);
                });

                [...segment].reverse().forEach(([i,r])=>{

                    g.lineTo(
                        this.x(i),
                        price.y(r.bb_lower)
                    );
                });

                g.closePath();
                g.fillStyle="rgba(96,165,250,.045)";
                g.fill();

                segment=[];
            };

            rows.forEach((r,i)=>{

                if(finite(r.bb_upper)&&finite(r.bb_lower)){

                    segment.push([i,r]);

                }else{

                    fillBand();
                }
            });

            fillBand();

            this.series(
                rows,"bb_upper",price,
                "rgba(96,165,250,.55)",1
            );

            this.series(
                rows,"bb_lower",price,
                "rgba(96,165,250,.55)",1
            );
        }


        // Gerçek OHLC mumları

        if(candleMode){

            rows.forEach((r,i)=>{

                const x=this.x(i);

                if(!finite(r.open) ||
                   !finite(r.low) ||
                   !finite(r.high)){

                    // OHLC olmayan günlerde yalnızca gerçek kapanış noktası

                    g.fillStyle=C.gold;

                    g.fillRect(
                        x-1,
                        price.y(r.close)-1,
                        2,2
                    );

                    return;
                }

                const color=
                    r.close>=r.open?C.green:C.red;

                this.line(
                    x,price.y(r.high),
                    x,price.y(r.low),
                    color,
                    1
                );

                const top=Math.min(
                    price.y(r.open),
                    price.y(r.close)
                );

                const height=Math.max(
                    1,
                    Math.abs(
                        price.y(r.open)-price.y(r.close)
                    )
                );

                g.fillStyle=color;

                g.fillRect(
                    x-barWidth/2,
                    top,
                    barWidth,
                    height
                );
            });

        }else{

            // Yalnızca kapanış verisi varsa çizgi grafiği

            const gradient=g.createLinearGradient(
                0,priceTop,0,priceBottom
            );

            gradient.addColorStop(0,"rgba(216,182,106,.20)");
            gradient.addColorStop(1,"rgba(216,182,106,.005)");

            g.beginPath();

            rows.forEach((r,i)=>{

                if(i===0){

                    g.moveTo(this.x(i),price.y(r.close));

                }else{

                    g.lineTo(this.x(i),price.y(r.close));
                }
            });

            g.lineTo(this.x(n-1),priceBottom);
            g.lineTo(this.x(0),priceBottom);
            g.closePath();

            g.fillStyle=gradient;
            g.fill();

            this.series(rows,"close",price,C.gold,1.8);

            if(n===1){

                g.fillStyle=C.gold;
                g.fillRect(this.x(0)-2,price.y(rows[0].close)-2,4,4);
            }
        }


        if(state.indicators.sma20){
            this.series(rows,"sma20",price,C.gold,1.4);
        }

        if(state.indicators.sma50){
            this.series(rows,"sma50",price,C.blue,1.4);
        }

        if(state.indicators.sma200){
            this.series(rows,"sma200",price,C.purple,1.4);
        }


        // Kullanıcının çizdiği trend çizgileri

        for(const [a,b] of this.lines){

            this.line(
                this.x(a.index-this.start),
                price.y(a.value),
                this.x(b.index-this.start),
                price.y(b.value),
                C.gold,
                1.5
            );
        }

        if(this.pendingLine && this.pointer){

            this.line(
                this.x(this.pendingLine.index-this.start),
                price.y(this.pendingLine.value),
                this.pointer.x,
                this.pointer.y,
                C.gold,
                1,
                [5,4]
            );
        }

        g.restore();


        // Son görünür fiyat etiketi

        const last=rows[n-1];

        const lastY=price.y(last.close);

        const lastColor=n>1
            ?(last.close>=rows[n-2].close?C.green:C.red)
            :C.gold;

        this.line(
            0,lastY,W,lastY,
            lastColor+"77",
            1,
            [4,4]
        );

        g.fillStyle=lastColor;
        g.fillRect(W,lastY-10,78,20);

        this.text(
            format(last.close,this.asset.precision),
            W+39,lastY,
            "#07120f",10,"center"
        );


        // Hacim

        const volumes=rows.map(r=>r.volume).filter(finite);

        if(volumes.length){

            const maxVolume=Math.max(...volumes,1);

            rows.forEach((r,i)=>{

                if(!finite(r.volume))return;

                const height=r.volume/maxVolume*
                    (volBottom-volTop);

                const compare=finite(r.open)
                    ?r.open
                    :rows[i-1]?.close;

                g.fillStyle=!finite(compare)
                    ?"#8491a766"
                    :r.close>=compare
                        ?"#20d6a077"
                        :"#f2647977";

                g.fillRect(
                    this.x(i)-barWidth/2,
                    volBottom-height,
                    barWidth,
                    height
                );
            });

            this.text(
                Intl.NumberFormat("tr-TR",{
                    notation:"compact"
                }).format(maxVolume),
                W+7,
                volTop+5
            );

        }else{

            this.text(
                "Hacim verisi bulunmuyor",
                W/2,
                (volTop+volBottom)/2,
                C.muted,11,"center"
            );
        }


        // MACD

        const macdValues=rows.flatMap(
            r=>[r.macd,r.signal,r.histogram]
        ).filter(finite);

        if(macdValues.length){

            const ms=this.makeScale(
                [0,...macdValues],
                macdTop,
                macdBottom
            );

            const zero=ms.y(0);

            this.line(0,zero,W,zero,"#324058");

            rows.forEach((r,i)=>{

                if(!finite(r.histogram))return;

                const y=ms.y(r.histogram);

                g.fillStyle=r.histogram>=0
                    ?"#20d6a099"
                    :"#f2647999";

                g.fillRect(
                    this.x(i)-barWidth/2,
                    Math.min(zero,y),
                    barWidth,
                    Math.max(1,Math.abs(zero-y))
                );
            });

            this.series(rows,"macd",ms,C.blue,1.3);
            this.series(rows,"signal",ms,C.orange,1.3);

            this.text("0",W+7,zero);

        }else{

            this.text(
                "MACD için yeterli geçmiş yok",
                W/2,
                (macdTop+macdBottom)/2,
                C.muted,11,"center"
            );
        }


        // RSI

        const rs={
            y:v=>rsiBottom-v/100*(rsiBottom-rsiTop)
        };

        g.fillStyle="rgba(173,145,255,.045)";

        g.fillRect(
            0,
            rs.y(70),
            W,
            rs.y(30)-rs.y(70)
        );

        for(const level of [30,50,70]){

            this.line(
                0,rs.y(level),
                W,rs.y(level),
                "#38425c",1,[4,4]
            );

            this.text(level,W+7,rs.y(level));
        }

        if(rows.some(r=>finite(r.rsi))){

            this.series(rows,"rsi",rs,C.purple,1.5);

        }else{

            this.text(
                "RSI için yeterli geçmiş yok",
                W/2,
                (rsiTop+rsiBottom)/2,
                C.muted,11,"center"
            );
        }


        // Ortak tarih ekseni

        const ticks=Math.max(
            2,
            Math.min(7,Math.floor(W/110))
        );

        for(let i=0;i<ticks;i++){

            const idx=Math.round(
                (n-1)*i/(ticks-1)
            );

            const px=Math.max(
                32,
                Math.min(W-32,this.x(idx))
            );

            this.text(
                dateText(rows[idx].date),
                px,
                H+13,
                C.muted,
                10,
                "center"
            );
        }


        // Dört panelde ortak imleç

        let selected=last;

        if(this.pointer && state.crosshair){

            const p=this.pointer;

            if(p.x>=0 && p.x<W && p.y>=0 && p.y<H){

                const i=Math.max(
                    0,
                    Math.min(n-1,Math.floor(p.x/W*n))
                );

                selected=rows[i];

                const x=this.x(i);

                this.line(
                    x,0,x,H,
                    "#8d9db6",1,[4,4]
                );

                this.line(
                    0,p.y,W,p.y,
                    "#718099",1,[4,4]
                );

                const labelX=Math.max(
                    4,
                    Math.min(W-86,x-41)
                );

                g.fillStyle="#2b384d";
                g.fillRect(labelX,H+1,83,22);

                this.text(
                    dateText(selected.date),
                    labelX+41,
                    H+12,
                    "#e5edf9",
                    10,
                    "center"
                );

                if(p.y>=priceTop && p.y<=priceBottom){

                    const v=price.max-
                        (p.y-priceTop)/
                        (priceBottom-priceTop)*
                        (price.max-price.min);

                    g.fillStyle="#2b384d";
                    g.fillRect(W,p.y-10,78,20);

                    this.text(
                        format(v,this.asset.precision),
                        W+39,
                        p.y,
                        C.text,
                        10,
                        "center"
                    );
                }
            }
        }


        if($("ohlc")){

            $("ohlc").innerHTML=`

                <span>${dateText(selected.date)}</span>

                <span>A
                    <b>${format(selected.open,this.asset.precision)}</b>
                </span>

                <span>Y
                    <b>${format(selected.high,this.asset.precision)}</b>
                </span>

                <span>D
                    <b>${format(selected.low,this.asset.precision)}</b>
                </span>

                <span>K
                    <b>${format(selected.close,this.asset.precision)}</b>
                </span>

                <span>Hacim
                    <b>${format(selected.volume,0)}</b>
                </span>
            `;
        }

        this.text(
            format(selected.volume,0),
            67,
            priceBottom+12,
            C.text
        );

        this.text(
            format(selected.macd,4),
            121,
            volBottom+12,
            C.blue
        );

        this.text(
            format(selected.signal,4),
            193,
            volBottom+12,
            C.orange
        );

        this.text(
            format(selected.rsi,2),
            68,
            macdBottom+12,
            C.purple
        );
    }
}


/* ==========================================================
   TERMINAL VIEW
   ========================================================== */


function chartPanel(a){

    const last=lastOf(a);
    const change=changeOf(a);

    const hasOHLC=a.rows.some(r=>
        finite(r.open)&&finite(r.high)&&finite(r.low)
    );

    const ranges=["1A","3A","6A","1Y","5Y","Tümü"];

    return `

        <section class="panel reveal" id="chartPanel">

            <div class="asset-header">

                <div class="asset-info">

                    <div class="asset-icon">
                        ${esc(a.icon)}
                    </div>

                    <div>

                        <div class="asset-name">
                            ${esc(a.name)}
                            <span class="muted"
                                style="font-size:12px;font-weight:500">
                                / ${esc(a.currency)}
                            </span>
                        </div>

                        <div class="asset-meta">
                            ${esc(a.symbol)}
                            · ${esc(a.category)}
                            · 1G
                        </div>

                    </div>

                </div>

                <div style="text-align:right">

                    <div class="main-price mono">
                        ${format(last?.close,a.precision)}
                    </div>

                    <div class="change-main ${colorClass(change)}">
                        ${pct(change)}
                        <span class="muted"
                            style="font-size:10px;font-weight:400">
                            SON İKİ GÖZLEM
                        </span>
                    </div>

                </div>

            </div>

            <div class="ohlc mono" id="ohlc">
                <span>A <b>—</b></span>
                <span>Y <b>—</b></span>
                <span>D <b>—</b></span>
                <span>K <b>—</b></span>
                <span>Hacim <b>—</b></span>
            </div>

            <div class="toolbar">

                <div class="tools">

                    ${ranges.map(r=>`

                        <button class="tool
                            ${r===state.range?"active":""}"
                            data-range="${r}">${r}</button>

                    `).join("")}

                </div>

                <div class="tools">

                    <button class="tool
                        ${state.mode==="candle"&&hasOHLC?"active":""}"
                        id="candleMode"
                        title="Mum grafiği"
                        ${!hasOHLC?"disabled":""}>
                        ${icon("candle")}
                    </button>

                    <button class="tool
                        ${state.mode==="line"||!hasOHLC?"active":""}"
                        id="lineMode"
                        title="Çizgi grafiği">
                        ${icon("chart")}
                    </button>

                    <div class="divider"></div>

                    <button class="tool
                        ${state.crosshair?"active":""}"
                        id="crosshairMode"
                        title="İmleç">
                        ${icon("cross")}
                    </button>

                    <button class="tool
                        ${state.drawing?"active":""}"
                        id="drawingMode"
                        title="İki noktayla trend çiz">
                        ${icon("trend")}
                    </button>

                    <button class="tool" id="clearLines"
                        title="Çizimleri temizle">
                        ${icon("trash")}
                    </button>

                    <div class="divider"></div>

                    <button class="tool" id="zoomIn"
                        title="Yakınlaştır">
                        ${icon("plus")}
                    </button>

                    <button class="tool" id="zoomOut"
                        title="Uzaklaştır">
                        ${icon("minus")}
                    </button>

                    <button class="tool" id="resetView"
                        title="Görünümü sıfırla">
                        ${icon("reset")}
                    </button>

                </div>

            </div>

            <div class="indicators">

                ${[
                    ["sma20","SMA 20",C.gold],
                    ["sma50","SMA 50",C.blue],
                    ["sma200","SMA 200",C.purple],
                    ["bb","BB 20, 2","#6b9cd6"]
                ].map(([key,label,color])=>`

                    <button
                        class="indicator
                            ${state.indicators[key]?"":"off"}"
                        data-indicator="${key}"
                        style="color:${color}">

                        <i></i>${label}

                    </button>

                `).join("")}

            </div>

            <div class="chart-zone">

                <canvas id="financialChart"
                    aria-label="${esc(a.name)} finansal grafiği">
                </canvas>

            </div>

            <div class="chart-footer">

                <span>
                    ${a.rows.length.toLocaleString("tr-TR")}
                    gözlem
                    ·
                    ${hasOHLC?"OHLC mevcut":"Kapanış serisi"}
                </span>

                <span>
                    Son kayıt · ${dateText(last?.date)}
                </span>

                <span>
                    Tekerlekle yakınlaştır · Sürükleyerek kaydır
                </span>

            </div>

        </section>

    `;
}


function bindChart(){

    const a=ASSETS[state.asset];

    chart=new FinancialChart(
        $("financialChart"),
        a
    );

    document.querySelectorAll("[data-range]").forEach(b=>{

        b.onclick=()=>chart.setRange(b.dataset.range);
    });

    document.querySelectorAll("[data-indicator]").forEach(b=>{

        b.onclick=()=>{

            const key=b.dataset.indicator;

            state.indicators[key]=!state.indicators[key];

            b.classList.toggle(
                "off",
                !state.indicators[key]
            );

            chart.requestDraw();
        };
    });

    $("zoomIn").onclick=()=>chart.zoom(.75);
    $("zoomOut").onclick=()=>chart.zoom(1.3);

    $("resetView").onclick=()=>chart.setRange("6A");

    $("crosshairMode").onclick=()=>{

        state.crosshair=!state.crosshair;

        $("crosshairMode").classList.toggle(
            "active",
            state.crosshair
        );

        chart.requestDraw();
    };

    $("drawingMode").onclick=()=>{

        state.drawing=!state.drawing;

        chart.pendingLine=null;

        $("drawingMode").classList.toggle(
            "active",
            state.drawing
        );

        chart.requestDraw();
    };

    $("clearLines").onclick=()=>{

        chart.lines=[];
        chart.pendingLine=null;
        chart.requestDraw();
    };

    $("candleMode").onclick=()=>{

        state.mode="candle";

        $("candleMode").classList.add("active");
        $("lineMode").classList.remove("active");

        chart.requestDraw();
    };

    $("lineMode").onclick=()=>{

        state.mode="line";

        $("lineMode").classList.add("active");
        $("candleMode").classList.remove("active");

        chart.requestDraw();
    };
}


function renderAnalysisPage(){

    const current=NAV.find(n=>n[0]===state.page);

    const result=DATA.analysis[state.page];

    const descriptions={

        economy:
            "Enflasyon, faiz oranları ve dolar endeksi.",

        geopolitics:
            "Günlük ve aylık jeopolitik risk göstergeleri.",

        apriori:
            "Birliktelik kuralları, destek, güven ve lift değerleri.",

        clustering:
            "Piyasa davranışları ve kümeleme sonuçları.",

        laboratory:
            "Sınıflandırma algoritmaları ve model değerlendirmeleri.",

        prediction:
            "Kaydedilmiş modellerin varlık bazlı tahmin sonuçları."
    };

    let body=`

        <div class="reveal">

            <div class="page-title">
                ${esc(current[1])}
            </div>

            <div class="page-description">
                ${esc(descriptions[state.page])}
            </div>

        </div>
    `;

    if(state.page==="prediction"){

        body+=Object.values(ASSETS).map(a=>`

            <div>

                <div class="panel-head">
                    <div class="panel-title">${esc(a.short)}</div>
                    <span class="panel-sub">${esc(a.symbol)}</span>
                </div>

                ${aiPanel(a)}

            </div>

        `).join("");

        return body;
    }

    if(state.page==="laboratory"){

        body+=projectSummary();
        body+=modelTable();
    }

    body+=panel(
        state.page==="laboratory"
            ?"Tüm Deney Sonuçları"
            :current[1],
        current[2],
        result
            ?dataTable(result.columns,result.rows)
            :emptyState(
                "Sonuçlar henüz bağlanmadı",
                "Mevcut analiz çıktıları bağlantı katmanından alınacak."
            )
    );

    return body;
}


function render(){

    if(chart){

        chart.destroy();
        chart=null;
    }

    const a=ASSETS[state.asset];

    if(!state.range){
        state.range="6A";
    }

    renderNav();
    renderTicker();

    const hasData=Object.values(ASSETS)
        .some(a=>a.rows.length>0);

    $("dataStatus").textContent=hasData
        ?"Tarihsel veri"
        :"Veri bekleniyor";

    $("bottomStatus").textContent=hasData
        ?"Bağlı tarihsel fiyat kayıtları · "+
            Object.values(ASSETS)
            .reduce((total,a)=>total+a.rows.length,0)
            .toLocaleString("tr-TR")
        :"Veri kaynağı henüz bağlanmadı";

    if(["overview","asset"].includes(state.page)){

        $("content").innerHTML=

            chartPanel(a)

            +`<div id="belowChart">
                ${
                    state.page==="overview"
                    ?projectSummary()
                    :modelTable()
                }
            </div>`;

        $("focusButton").disabled=false;

        bindChart();

    }else{

        $("content").innerHTML=renderAnalysisPage();

        $("focusButton").disabled=true;
    }

    $("rightbar").innerHTML=
        renderWatchlist()
        +aiPanel(a)
        +technicalPanel(a)
        +performancePanel(a);

    bindAssetButtons();
}


$("menuButton").innerHTML=icon("menu");
$("collapseIcon").innerHTML=icon("menu");
$("focusButton").innerHTML=icon("expand");


function toggleMenu(){

    $("app").classList.toggle("expanded");
}

$("menuButton").onclick=toggleMenu;
$("collapseNav").onclick=toggleMenu;


$("focusButton").onclick=()=>{

    $("app").classList.toggle("focus");
};


document.addEventListener("keydown",e=>{

    if(e.key==="Escape"){

        $("app").classList.remove("focus");
        $("app").classList.remove("expanded");

        if(chart){

            state.drawing=false;
            chart.pendingLine=null;

            $("drawingMode")?.classList.remove("active");

            chart.requestDraw();
        }
    }
});


function updateClock(){

    $("clock").textContent=

        new Date().toLocaleTimeString("tr-TR",{

            timeZone:"Europe/Istanbul",
            hour:"2-digit",
            minute:"2-digit",
            second:"2-digit"

        })+" TRT";
}


updateClock();

setInterval(updateClock,1000);

render();

