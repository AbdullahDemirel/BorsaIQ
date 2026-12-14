
function aiPanel(a){

    const m = a.model;
    const p = a.prediction;

    const validPrediction = Boolean(
        p && ["Yükseliş","Sabit","Düşüş"].includes(p.label)
    );

    const values = [
        p?.probability_up,
        p?.probability_flat,
        p?.probability_down
    ];

    const validProbabilities =
        validPrediction &&
        p.probability_available === true &&
        values.every(v =>
            typeof v === "number" &&
            Number.isFinite(v) &&
            v >= 0 && v <= 1
        ) &&
        Math.abs(
            values.reduce((s,v)=>s+v,0)-1
        ) < 0.001;

    const directionClass =
        p?.label === "Yükseliş" ? "up" :
        p?.label === "Düşüş" ? "down" : "gold";

    const directionIcon =
        p?.label === "Yükseliş" ? "↑" :
        p?.label === "Düşüş" ? "↓" : "→";

    let body = `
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
                ${esc(m?.model_name ||
                    "Model bağlantısı bekleniyor")}
            </div>

            <div class="ai-caption">
                ${esc(a.name)} ·
                ${esc(p?.horizon || "Tahmin ufku belirtilmedi")}
            </div>
    `;

    if(validPrediction){

        body += `
            <div class="biq-direction ${directionClass}">
                <small>MODEL YÖN TAHMİNİ</small>
                <strong>
                    ${directionIcon} ${esc(p.label)}
                </strong>
            </div>
        `;

        if(validProbabilities){

            const items = [
                ["Yükseliş", values[0], "up"],
                ["Sabit", values[1], "flat"],
                ["Düşüş", values[2], "down"]
            ];

            body += `
                <div class="biq-probabilities">

                ${items.map(([label,value,cls])=>`
                    <div class="biq-prob-item">

                        <div class="biq-prob-label">
                            <span>${label}</span>
                            <strong>
                                ${probability(value)}
                            </strong>
                        </div>

                        <div class="biq-prob-track">
                            <div
                                class="biq-prob-fill ${cls}"
                                style="width:${value*100}%">
                            </div>
                        </div>

                    </div>
                `).join("")}

                </div>

                <div class="ai-caption">
                    Kalibre edilmemiş model olasılıkları
                </div>
            `;

        }else{

            body += `
                <div class="biq-no-probability">
                    Bu model yalnızca yön tahmini üretir.
                    Olasılık desteği bulunmuyor.
                </div>
            `;
        }

        body += `
            <div class="ai-caption"
                 style="margin-top:12px">
                Veri tarihi · ${esc(p.as_of || "—")}
            </div>
        `;

    }else{

        body += `
            <div class="ai-caption"
                 style="margin-top:14px">
                Doğrulanmış tahmin sonucu bulunmuyor.
            </div>
        `;
    }

    body += `
        <div class="biq-ai-disclaimer">
            Akademik model çıktısıdır.
            Yatırım tavsiyesi değildir.
        </div>

        </div>

        <div class="metrics">

            <div class="metric">
                <div class="metric-value">
                    ${probability(m?.accuracy)}
                </div>
                <div class="metric-label">
                    Test Accuracy
                </div>
            </div>

            <div class="metric">
                <div class="metric-value">
                    ${probability(m?.balanced_accuracy)}
                </div>
                <div class="metric-label">
                    Balanced Acc.
                </div>
            </div>

            <div class="metric">
                <div class="metric-value">
                    ${format(m?.macro_f1,3)}
                </div>
                <div class="metric-label">
                    Macro F1
                </div>
            </div>

        </div>

        </section>
    `;

    return body;
}
