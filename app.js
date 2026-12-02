// Trained Logistic Regression model weights exported directly from Scikit-Learn Pipeline
const MODEL = {
  intercept: 0.447673514498718,
  numMeans: [5331.226923, 1374.019231, 159.819231, 333.923077, 0.848077, 6705.246154, 1.997197, 523.041934, 8.695841, 4.935979],
  numScales: [3156.523264, 1410.503625, 94.775007, 72.142979, 0.358946, 3444.676962, 0.576548, 407.062704, 0.483485, 0.536121],
  catCategories: [
    ["Female", "Male"],
    ["No", "Yes"],
    ["0", "1", "2", "3+"],
    ["Graduate", "Not Graduate"],
    ["No", "Yes"],
    ["Rural", "Semiurban", "Urban"]
  ],
  coefs: [
    0.266686, 0.11777, -0.330346, -0.217117, 1.476628,
    0.292601, 0.142392, -0.141077, 0.384766, -0.512348,
    0.231626, -0.229495, -0.327189, 0.32932, -0.375441,
    -0.212812, 0.404961, 0.185423, 0.480039, -0.477909,
    0.251554, -0.249423, -0.140842, 0.315418, -0.172445
  ]
};

const TOP_WEIGHTS = [
  { feature: "Credit_History", coef: 1.4766 },
  { feature: "LogLoanAmount", coef: -0.5123 },
  { feature: "Education_Graduate", coef: 0.4800 },
  { feature: "Education_Not Graduate", coef: -0.4779 },
  { feature: "Dependents_2", coef: 0.4050 },
  { feature: "LogTotalIncome", coef: 0.3848 },
  { feature: "Dependents_0", coef: -0.3754 },
  { feature: "LoanAmount", coef: -0.3303 },
  { feature: "Married_Yes", coef: 0.3293 },
  { feature: "Married_No", coef: -0.3272 }
];

const STORAGE_KEY = "creditpulse_history_v1";
const SEED_HISTORY = [
  { id: 1, name: "Arjun Mehta", area: "Semiurban", income: 6800, loan: 140, credit: 1, emi: 388.89, prob: 86.4, approved: true, label: "Approved (Y)", ts: "2026-11-28 10:15" },
  { id: 2, name: "Priya Nair", area: "Urban", income: 5400, loan: 115, credit: 1, emi: 319.44, prob: 81.2, approved: true, label: "Approved (Y)", ts: "2026-11-29 14:40" },
  { id: 3, name: "Karthik Verma", area: "Rural", income: 2400, loan: 260, credit: 0, emi: 722.22, prob: 14.8, approved: false, label: "Rejected (N)", ts: "2026-11-30 09:20" },
  { id: 4, name: "Sneha Kulkarni", area: "Semiurban", income: 4900, loan: 125, credit: 1, emi: 520.83, prob: 74.5, approved: true, label: "Approved (Y)", ts: "2026-12-01 16:05" },
  { id: 5, name: "Rahul Sharma", area: "Rural", income: 3100, loan: 210, credit: 0, emi: 583.33, prob: 22.1, approved: false, label: "Rejected (N)", ts: "2026-12-02 11:30" }
];

let history = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null") || SEED_HISTORY;
let currentView = "dashboard";
let batchResults = [];

function saveHistory() { localStorage.setItem(STORAGE_KEY, JSON.stringify(history)); }
function showToast(msg) { const t = document.getElementById("toast"); t.textContent = msg; t.classList.add("show"); setTimeout(() => t.classList.remove("show"), 3000); }

function scoreApplicant(rec) {
  const appInc = Number(rec.ApplicantIncome || 0);
  const coInc = Number(rec.CoapplicantIncome || 0);
  const loanAmt = Number(rec.LoanAmount || 137);
  const term = Math.max(Number(rec.Loan_Amount_Term || 360), 12);
  const credit = Number(rec.Credit_History ?? 1);
  const totalInc = appInc + coInc;
  const ratio = (loanAmt * 1000.0) / (totalInc * 12.0 + 1.0);
  const emi = (loanAmt * 1000.0) / term;
  const logInc = Math.log1p(Math.max(totalInc, 0));
  const logLoan = Math.log1p(Math.max(loanAmt, 0));

  const nums = [appInc, coInc, loanAmt, term, credit, totalInc, ratio, emi, logInc, logLoan];
  let z = MODEL.intercept;
  for (let i = 0; i < 10; i++) {
    z += ((nums[i] - MODEL.numMeans[i]) / MODEL.numScales[i]) * MODEL.coefs[i];
  }
  const cats = [rec.Gender, rec.Married, rec.Dependents, rec.Education, rec.Self_Employed, rec.Property_Area];
  let cIdx = 10;
  MODEL.catCategories.forEach((opts, gIdx) => {
    opts.forEach(opt => {
      if (String(cats[gIdx]) === opt) z += MODEL.coefs[cIdx];
      cIdx++;
    });
  });

  const prob = 1.0 / (1.0 + Math.exp(-z));
  const probPct = Math.round(prob * 10000) / 100;
  const approved = prob >= 0.50;
  const tier = prob >= 0.72 ? "Low Risk (Strong Approval)" : prob >= 0.50 ? "Moderate Risk (Eligible)" : "High Risk (Decline Recommended)";

  const factors = [];
  factors.push(credit === 1 ? "Positive credit history strongly supports repayment reliability." : "No/poor credit history is the primary negative risk driver.");
  factors.push(ratio > 3 ? `Loan-to-annual-income ratio (${ratio.toFixed(2)}x) is elevated.` : `Loan-to-annual-income ratio (${ratio.toFixed(2)}x) is within healthy limits.`);
  if (rec.Property_Area === "Semiurban") factors.push("Semiurban property segment historically shows higher approval stability.");
  if (rec.Education === "Graduate") factors.push("Graduate qualification contributes positively to income stability score.");

  return { approved, label: approved ? "Approved (Y)" : "Rejected (N)", probPct, tier, emi: Math.round(emi * 100) / 100, ratio: Math.round(ratio * 100) / 100, factors };
}

function setView(view) {
  currentView = view;
  document.querySelectorAll(".nav-item").forEach(a => a.classList.toggle("active", a.dataset.view === view));
  render();
}

function render() {
  const root = document.getElementById("viewRoot");
  const titleEl = document.getElementById("pageTitle");

  if (currentView === "dashboard") {
    titleEl.textContent = "Executive Risk Dashboard";
    const appCnt = history.filter(h => h.approved).length;
    const avgP = history.length ? (history.reduce((a, h) => a + h.prob, 0) / history.length).toFixed(1) : "0.0";
    root.innerHTML = `
      <section class="stats-grid">
        <div class="stat-card"><div class="label">Model Test Accuracy</div><div class="value">83.1%</div><div class="sub">ROC-AUC: 0.8476</div></div>
        <div class="stat-card"><div class="label">Evaluated Applications</div><div class="value">${history.length}</div><div class="sub">${appCnt} Approved &middot; ${history.length - appCnt} Declined</div></div>
        <div class="stat-card"><div class="label">Mean Approval Prob</div><div class="value">${avgP}%</div><div class="sub">5-Fold CV: 80.2%</div></div>
        <div class="stat-card"><div class="label">Training Dataset</div><div class="value">650</div><div class="sub">Historical approval rate 66.62%</div></div>
      </section>
      <div class="grid-2">
        <section class="card">
          <div class="card-head"><h2>Top Logistic Regression Drivers</h2><button class="btn btn-secondary btn-sm" onclick="setView('insights')">Full Diagnostics</button></div>
          <div class="table-wrap"><table><thead><tr><th>Feature</th><th>Coefficient</th><th>Impact</th></tr></thead><tbody>
            ${TOP_WEIGHTS.slice(0,6).map(w => `<tr><td><strong>${w.feature}</strong></td><td>${w.coef}</td><td><span class="pill ${w.coef>=0?'pill-ok':'pill-no'}">${w.coef>=0?'Positive':'Negative'}</span></td></tr>`).join("")}
          </tbody></table></div>
        </section>
        <section class="card">
          <div class="card-head"><h2>Recent Underwriting Decisions</h2><button class="btn btn-secondary btn-sm" onclick="setView('history')">View Audit Log</button></div>
          <div class="table-wrap"><table><thead><tr><th>Applicant</th><th>Loan ($K)</th><th>Prob</th><th>Decision</th></tr></thead><tbody>
            ${history.slice(0,6).map(h => `<tr><td><strong>${h.name}</strong><div style="font-size:0.75rem;color:var(--text-muted);">${h.area} &middot; ${h.ts}</div></td><td>$${h.loan}K</td><td>${h.prob}%</td><td><span class="pill ${h.approved?'pill-ok':'pill-no'}">${h.label}</span></td></tr>`).join("")}
          </tbody></table></div>
        </section>
      </div>
    `;
  }

  else if (currentView === "evaluate") {
    titleEl.textContent = "Applicant Evaluation";
    root.innerHTML = `
      <div class="grid-2">
        <section class="card">
          <div class="card-head"><h2>Applicant Profile &amp; Financials</h2></div>
          <form onsubmit="runEval(event)">
            <div class="form-grid">
              <div class="field" style="grid-column: span 2;"><label>Applicant Full Name</label><input type="text" id="ApplicantName" value="Vikram Aditya" required /></div>
              <div class="field"><label>Gender</label><select id="Gender"><option>Male</option><option>Female</option></select></div>
              <div class="field"><label>Married</label><select id="Married"><option>Yes</option><option>No</option></select></div>
              <div class="field"><label>Dependents</label><select id="Dependents"><option>0</option><option>1</option><option>2</option><option>3+</option></select></div>
              <div class="field"><label>Education</label><select id="Education"><option>Graduate</option><option>Not Graduate</option></select></div>
              <div class="field"><label>Self Employed</label><select id="Self_Employed"><option>No</option><option>Yes</option></select></div>
              <div class="field"><label>Property Area</label><select id="Property_Area"><option>Semiurban</option><option>Urban</option><option>Rural</option></select></div>
              <div class="field"><label>Applicant Income ($/mo)</label><input type="number" id="ApplicantIncome" value="5800" min="0" required /></div>
              <div class="field"><label>Coapplicant Income ($/mo)</label><input type="number" id="CoapplicantIncome" value="1800" min="0" required /></div>
              <div class="field"><label>Loan Amount ($ in thousands)</label><input type="number" id="LoanAmount" value="145" min="10" required /></div>
              <div class="field"><label>Loan Term (months)</label><select id="Loan_Amount_Term"><option value="360">360 (30 yrs)</option><option value="180">180 (15 yrs)</option><option value="240">240 (20 yrs)</option><option value="120">120 (10 yrs)</option></select></div>
              <div class="field"><label>Credit History</label><select id="Credit_History"><option value="1">1.0 — Meets Guidelines</option><option value="0">0.0 — Poor / None</option></select></div>
            </div>
            <div style="margin-top:16px; display:flex; gap:10px;"><button type="submit" class="btn btn-primary">Evaluate &amp; Log Application</button><button type="button" class="btn btn-secondary" onclick="setView('history')">Audit Log</button></div>
          </form>
        </section>
        <section class="card">
          <div class="card-head"><h2>Underwriting Decision</h2></div>
          <div style="background:var(--surface-2); border:1px solid var(--border); border-radius:10px; padding:18px;">
            <span class="pill pill-ok" id="statusPill">Ready</span>
            <h3 style="margin-top:10px; font-size:1.5rem;" id="probHeading">--% Approval Probability</h3>
            <div class="prob-bar-bg"><div class="prob-bar-fill" id="probBar" style="width:0%;"></div></div>
            <p id="riskTier" style="color:var(--text-secondary); margin-bottom:10px;">Submit the applicant profile to evaluate risk.</p>
            <p id="financeMeta" style="font-size:0.86rem; margin-bottom:10px;"></p>
            <ul id="factorNotes" style="padding-left:18px; color:var(--text-secondary); font-size:0.86rem;"></ul>
          </div>
        </section>
      </div>
    `;
    applyPreview(false);
  }

  else if (currentView === "batch") {
    titleEl.textContent = "Batch CSV Scoring";
    root.innerHTML = `
      <section class="card">
        <div class="card-head"><h2>Batch CSV Portfolio Scoring</h2><button class="btn btn-secondary btn-sm" onclick="downloadSample()">Download Sample CSV</button></div>
        <p style="color:var(--text-secondary); font-size:0.88rem; margin-bottom:14px;">Upload any comma or semicolon applicant CSV to score all rows directly in the browser using the trained Logistic Regression weights.</p>
        <form onsubmit="runBatch(event)" style="display:flex; gap:12px; align-items:center; flex-wrap:wrap;">
          <input type="file" id="batchFile" accept=".csv" style="max-width:360px;" required />
          <button type="submit" class="btn btn-primary">Run Batch Scoring</button>
          <button type="button" class="btn btn-secondary" id="dlScoredBtn" style="${batchResults.length ? '' : 'display:none;'}" onclick="downloadScored()">Download Scored CSV</button>
        </form>
      </section>
      ${batchResults.length ? `<section class="card"><div class="card-head"><h2>Scored Applications (${batchResults.length} rows)</h2></div><div class="table-wrap"><table><thead><tr><th>Loan / App ID</th><th>Income</th><th>Loan ($K)</th><th>Credit</th><th>Decision</th><th>Probability</th></tr></thead><tbody>${batchResults.map(r=>`<tr><td><strong>${r.id}</strong></td><td>$${r.income}</td><td>$${r.loan}K</td><td>${r.credit}</td><td><span class="pill ${r.approved?'pill-ok':'pill-no'}">${r.label}</span></td><td>${r.probPct}%</td></tr>`).join("")}</tbody></table></div></section>` : ""}
    `;
  }

  else if (currentView === "history") {
    titleEl.textContent = "Application History";
    root.innerHTML = `
      <section class="card">
        <div class="card-head"><h2>Underwriting Audit Log</h2><input type="text" id="hSearch" placeholder="Search applicant or area" style="width:220px;" oninput="filterHist()" /></div>
        <div class="table-wrap"><table><thead><tr><th>Applicant</th><th>Area</th><th>Income</th><th>Loan ($K)</th><th>Credit</th><th>EMI</th><th>Probability</th><th>Decision</th><th>Timestamp</th></tr></thead><tbody id="histBody"></tbody></table></div>
      </section>
    `;
    filterHist();
  }

  else if (currentView === "insights") {
    titleEl.textContent = "Model Performance";
    root.innerHTML = `
      <section class="stats-grid">
        <div class="stat-card"><div class="label">Accuracy</div><div class="value">83.08%</div></div>
        <div class="stat-card"><div class="label">Precision</div><div class="value">80.37%</div></div>
        <div class="stat-card"><div class="label">Recall</div><div class="value">98.85%</div></div>
        <div class="stat-card"><div class="label">F1 Score</div><div class="value">88.66%</div></div>
        <div class="stat-card"><div class="label">ROC-AUC</div><div class="value">0.8476</div></div>
      </section>
      <section class="card">
        <div class="card-head"><h2>Diagnostic Charts</h2></div>
        <div class="charts-grid">
          <div class="chart-box"><img src="charts/confusion_matrix.png" alt="Confusion Matrix" /></div>
          <div class="chart-box"><img src="charts/roc_curve.png" alt="ROC Curve" /></div>
          <div class="chart-box"><img src="charts/feature_importance.png" alt="Feature Importance" /></div>
        </div>
      </section>
    `;
  }
}

function applyPreview(saveLog) {
  const rec = {
    ApplicantName: document.getElementById("ApplicantName").value.trim() || "Applicant",
    Gender: document.getElementById("Gender").value,
    Married: document.getElementById("Married").value,
    Dependents: document.getElementById("Dependents").value,
    Education: document.getElementById("Education").value,
    Self_Employed: document.getElementById("Self_Employed").value,
    Property_Area: document.getElementById("Property_Area").value,
    ApplicantIncome: Number(document.getElementById("ApplicantIncome").value),
    CoapplicantIncome: Number(document.getElementById("CoapplicantIncome").value),
    LoanAmount: Number(document.getElementById("LoanAmount").value),
    Loan_Amount_Term: Number(document.getElementById("Loan_Amount_Term").value),
    Credit_History: Number(document.getElementById("Credit_History").value)
  };
  const res = scoreApplicant(rec);
  const pill = document.getElementById("statusPill");
  pill.textContent = res.label;
  pill.className = "pill " + (res.approved ? "pill-ok" : "pill-no");
  document.getElementById("probHeading").textContent = `${res.probPct}% Approval Probability`;
  document.getElementById("probBar").style.width = `${res.probPct}%`;
  document.getElementById("riskTier").textContent = `${rec.ApplicantName} — ${res.tier}`;
  document.getElementById("financeMeta").textContent = `Estimated Monthly Principal: $${res.emi} | Loan-to-Annual-Income: ${res.ratio}x`;
  document.getElementById("factorNotes").innerHTML = res.factors.map(f => `<li style="margin-bottom:4px;">${f}</li>`).join("");

  if (saveLog) {
    history.unshift({
      id: Date.now(), name: rec.ApplicantName, area: rec.Property_Area, income: rec.ApplicantIncome,
      loan: rec.LoanAmount, credit: rec.Credit_History, emi: res.emi, prob: res.probPct,
      approved: res.approved, label: res.label, ts: new Date().toISOString().slice(0, 16).replace("T", " ")
    });
    saveHistory();
    showToast(`Saved assessment for ${rec.ApplicantName}`);
  }
}

window.runEval = (e) => { e.preventDefault(); applyPreview(true); };

window.filterHist = () => {
  const q = (document.getElementById("hSearch")?.value || "").toLowerCase();
  const rows = history.filter(h => !q || h.name.toLowerCase().includes(q) || h.area.toLowerCase().includes(q));
  document.getElementById("histBody").innerHTML = rows.map(r => `
    <tr><td><strong>${r.name}</strong></td><td>${r.area}</td><td>$${r.income}</td><td>$${r.loan}K</td><td>${r.credit}</td><td>$${r.emi}</td><td>${r.prob}%</td><td><span class="pill ${r.approved?'pill-ok':'pill-no'}">${r.label}</span></td><td style="color:var(--text-muted);">${r.ts}</td></tr>
  `).join("");
};

window.runBatch = async (e) => {
  e.preventDefault();
  const f = document.getElementById("batchFile").files[0];
  if (!f) return;
  const text = await f.text();
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  const sep = lines[0].includes(";") ? ";" : ",";
  const headers = lines[0].split(sep).map(h => h.trim().toLowerCase().replace(/\s+/g, "_"));
  batchResults = lines.slice(1).map((line, idx) => {
    const vals = line.split(sep);
    const row = {};
    headers.forEach((h, i) => row[h] = (vals[i] || "").trim());
    const rec = {
      Gender: row.gender || "Male", Married: row.married || "Yes", Dependents: row.dependents || "0",
      Education: row.education || "Graduate", Self_Employed: row.self_employed || "No", Property_Area: row.property_area || "Semiurban",
      ApplicantIncome: Number(row.applicantincome || row.applicant_income || row.income || 5000),
      CoapplicantIncome: Number(row.coapplicantincome || row.coapplicant_income || 0),
      LoanAmount: Number(row.loanamount || row.loan_amount || 140),
      Loan_Amount_Term: Number(row.loan_amount_term || row.loan_term || 360),
      Credit_History: Number(row.credit_history ?? 1)
    };
    const res = scoreApplicant(rec);
    return { id: row.loan_id || row.name || `APP-${idx+1}`, income: rec.ApplicantIncome, loan: rec.LoanAmount, credit: rec.Credit_History, ...res };
  });
  showToast(`Scored ${batchResults.length} applications`);
  render();
};

window.downloadSample = () => {
  const csv = "Loan_ID,Gender,Married,Dependents,Education,Self_Employed,ApplicantIncome,CoapplicantIncome,LoanAmount,Loan_Amount_Term,Credit_History,Property_Area\nLP2001,Male,Yes,1,Graduate,No,6400,1500,135,360,1,Semiurban\nLP2002,Female,No,0,Not Graduate,Yes,2200,0,280,360,0,Rural";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "sample_loan_applicants.csv"; a.click();
};

window.downloadScored = () => {
  const lines = ["Loan_ID,Income,Loan_Amount,Credit_History,Decision,Probability", ...batchResults.map(r => `${r.id},${r.income},${r.loan},${r.credit},${r.label},${r.probPct}`)];
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
  a.download = "scored_loan_portfolio.csv"; a.click();
};

window.exportLog = () => {
  const lines = ["Applicant,Area,Income,Loan_K,Credit,EMI,Probability,Decision,Timestamp", ...history.map(h => `${h.name},${h.area},${h.income},${h.loan},${h.credit},${h.emi},${h.prob},${h.label},${h.ts}`)];
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
  a.download = "loan_underwriting_log.csv"; a.click();
};

document.querySelectorAll(".nav-item").forEach(a => { a.onclick = (e) => { e.preventDefault(); setView(a.dataset.view); }; });
render();
