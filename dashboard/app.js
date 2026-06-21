// App JS for Customer Churn Analysis & Prediction Dashboard

// Global variables to store loaded data
let dashboardData = null;
let modelWeights = null;
let scalerParams = null;

// DOM Elements
const navTabs = document.querySelectorAll('.nav-tab');
const tabPanes = document.querySelectorAll('.tab-pane');

// Initial load
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    loadDashboardData();
    setupSimulatorListeners();
});

// 1. Navigation Logic
function initNavigation() {
    navTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            // Remove active class from all tabs
            navTabs.forEach(t => t.classList.remove('active'));
            // Add active class to clicked tab
            tab.classList.add('active');
            
            // Hide all tab panes
            tabPanes.forEach(pane => pane.classList.remove('active'));
            
            // Show corresponding pane
            const targetTab = tab.getAttribute('data-tab');
            document.getElementById(targetTab).classList.add('active');
        });
    });
}

// 2. Fetch and Load Consolidated Data
async function loadDashboardData() {
    try {
        const response = await fetch('data.json');
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        dashboardData = await response.json();
        
        // Extract model weights and scaler
        modelWeights = dashboardData.model_weights;
        scalerParams = modelWeights.scaler;
        
        // Populate UI elements
        populateOverview();
        populateSegmentation();
        populateModelPerformance();
        populateRetentionAndLTV();
        
        // Run initial simulator prediction
        calculateRisk();
        
    } catch (error) {
        console.error("Error loading dashboard data:", error);
        alert("Failed to load dashboard data. Please make sure run_all.py has executed successfully.");
    }
}

// 3. Populate Overview Tab
function populateOverview() {
    const stats = dashboardData.overall_stats;
    
    // Formatting numbers
    const formatNumber = (num) => new Intl.NumberFormat().format(num);
    const formatCurrency = (num) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(num);
    
    document.getElementById('stat-total-customers').textContent = formatNumber(stats.total_customers);
    document.getElementById('stat-churned-count').textContent = formatNumber(stats.churned_count);
    document.getElementById('stat-retained-count').textContent = formatNumber(stats.retained_count);
    document.getElementById('stat-churn-rate').textContent = `${stats.overall_churn_rate.toFixed(2)}%`;
    
    document.getElementById('stat-avg-monthly').textContent = formatCurrency(stats.avg_monthly_charges);
    document.getElementById('stat-avg-tenure').textContent = `${stats.avg_tenure.toFixed(1)} months`;
    
    // Calculate total LTV for the portfolio: average LTV of all cohorts combined (weighted)
    let totalLtv = 0;
    dashboardData.kmeans_segments.forEach(seg => {
        totalLtv += seg.avg_ltv * seg.size;
    });
    document.getElementById('stat-total-ltv').textContent = formatCurrency(totalLtv);
}

// 4. Populate Segmentation Tab
function populateSegmentation() {
    const segments = dashboardData.kmeans_segments;
    const container = document.getElementById('kmeans-cards-container');
    container.innerHTML = ''; // Clear
    
    const formatCurrency = (num) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 }).format(num);
    
    segments.forEach(seg => {
        const card = document.createElement('div');
        card.className = 'segment-cohort-card';
        
        card.innerHTML = `
            <div class="cohort-info">
                <h4>Cluster ${seg.cluster_id}: ${seg.name}</h4>
                <p>Size: <strong>${seg.size} customers</strong> | Avg. Tenure: <strong>${seg.avg_tenure.toFixed(1)}m</strong> | Avg. Monthly: <strong>$${seg.avg_monthly_charges.toFixed(0)}</strong></p>
                <p>Expected Customer Lifetime: <strong>${seg.expected_lifetime.toFixed(1)} months</strong></p>
            </div>
            <div class="cohort-badge">
                <span class="val">${seg.churn_rate.toFixed(1)}%</span>
                <span class="lbl">Churn Rate</span>
                <span class="val" style="font-size: 1.1rem; color: #00FFCC; margin-top: 0.3rem; display: block;">${formatCurrency(seg.avg_ltv)}</span>
                <span class="lbl">Est. LTV</span>
            </div>
        `;
        container.appendChild(card);
    });
}

// 5. Populate ML Model Performance Tab
function populateModelPerformance() {
    const metrics = modelWeights.metrics;
    
    document.getElementById('model-val-accuracy').textContent = `${(metrics.Accuracy * 100).toFixed(2)}%`;
    document.getElementById('model-val-auc').textContent = metrics.ROC_AUC.toFixed(3);
    document.getElementById('model-val-precision').textContent = `${(metrics.Precision * 100).toFixed(2)}%`;
    document.getElementById('model-val-recall').textContent = `${(metrics.Recall * 100).toFixed(2)}%`;
}

// 6. Populate Retention & LTV Tab
function populateRetentionAndLTV() {
    // Populate Strategies
    const strategies = dashboardData.retention_strategies;
    const stratContainer = document.getElementById('strategies-container');
    stratContainer.innerHTML = '';
    
    strategies.forEach(strat => {
        const item = document.createElement('div');
        const isHigh = strat.impact.includes("High");
        item.className = `strategy-item ${isHigh ? 'high-impact' : ''}`;
        
        item.innerHTML = `
            <div class="strategy-header">
                <h4>${strat.title}</h4>
                <span class="strategy-badge">${strat.impact}</span>
            </div>
            <p><strong>Finding:</strong> ${strat.finding}</p>
            <div class="strategy-action">
                <strong>Action Plan:</strong> ${strat.action}
            </div>
        `;
        stratContainer.appendChild(item);
    });
    
    // Populate At-Risk Customers Table
    const atRiskList = dashboardData.high_value_at_risk_list;
    document.getElementById('at-risk-count').textContent = atRiskList.length;
    
    const tableBody = document.getElementById('at-risk-table-body');
    tableBody.innerHTML = '';
    
    atRiskList.forEach(cust => {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${cust.customerID}</td>
            <td>${cust.tenure}m</td>
            <td>$${cust.monthly_charges.toFixed(2)}</td>
            <td>${cust.contract}</td>
            <td>${cust.payment_method.replace(' (automatic)', '')}</td>
            <td><strong>${(cust.churn_probability * 100).toFixed(1)}%</strong></td>
        `;
        tableBody.appendChild(row);
    });
}

// 7. Setup Simulator Event Listeners
function setupSimulatorListeners() {
    const tenureInput = document.getElementById('tenure');
    const tenureVal = document.getElementById('tenure-val');
    tenureInput.addEventListener('input', () => {
        tenureVal.textContent = tenureInput.value;
        // Keep TotalCharges synced approximately if we want, or just calculate risk
        calculateRisk();
    });
    
    const chargesInput = document.getElementById('MonthlyCharges');
    const chargesVal = document.getElementById('charges-val');
    chargesInput.addEventListener('input', () => {
        chargesVal.textContent = parseFloat(chargesInput.value).toFixed(2);
        calculateRisk();
    });
}

// 8. Churn Simulator Prediction Engine
function calculateRisk() {
    if (!modelWeights) return;
    
    // Read input values
    const gender = document.getElementById('gender').value;
    const SeniorCitizen = parseInt(document.getElementById('SeniorCitizen').value);
    const Partner = document.getElementById('Partner').value;
    const Dependents = document.getElementById('Dependents').value;
    const tenure = parseInt(document.getElementById('tenure').value);
    const PhoneService = document.getElementById('PhoneService').value;
    const MultipleLines = document.getElementById('MultipleLines').value;
    const InternetService = document.getElementById('InternetService').value;
    const OnlineSecurity = document.getElementById('OnlineSecurity').value;
    const OnlineBackup = document.getElementById('OnlineBackup').value;
    const DeviceProtection = document.getElementById('DeviceProtection').value;
    const TechSupport = document.getElementById('TechSupport').value;
    const StreamingTV = document.getElementById('StreamingTV').value;
    const StreamingMovies = document.getElementById('StreamingMovies').value;
    const Contract = document.getElementById('Contract').value;
    const PaperlessBilling = document.getElementById('PaperlessBilling').value;
    const PaymentMethod = document.getElementById('PaymentMethod').value;
    const MonthlyCharges = parseFloat(document.getElementById('MonthlyCharges').value);
    
    // Total charges approximated as MonthlyCharges * tenure for realism in a new customer simulator
    const TotalCharges = MonthlyCharges * tenure;
    
    // Compile inputs mapping
    const inputs = {
        gender,
        SeniorCitizen,
        Partner,
        Dependents,
        tenure,
        PhoneService,
        MultipleLines,
        InternetService,
        OnlineSecurity,
        OnlineBackup,
        DeviceProtection,
        TechSupport,
        StreamingTV,
        StreamingMovies,
        Contract,
        PaperlessBilling,
        PaymentMethod,
        MonthlyCharges,
        TotalCharges
    };
    
    // Calculate raw decision function (z = beta_0 + sum(beta_i * x_i))
    let z = modelWeights.intercept;
    const coefs = modelWeights.coefficients;
    const keyContributions = [];
    
    for (const [feat, coef] of Object.entries(coefs)) {
        let val = 0;
        
        // 1. Handle continuous numerical variables (scaled)
        if (feat === 'tenure' || feat === 'MonthlyCharges' || feat === 'TotalCharges') {
            const rawVal = inputs[feat];
            const mean = scalerParams[feat].mean;
            const scale = scalerParams[feat].scale;
            val = (rawVal - mean) / scale;
        }
        // 2. Handle binary variables
        else if (feat === 'gender') {
            val = (gender === 'Male') ? 1 : 0;
        } else if (feat === 'SeniorCitizen') {
            val = SeniorCitizen;
        } else if (feat === 'Partner' || feat === 'Dependents' || feat === 'PhoneService' || feat === 'PaperlessBilling') {
            val = (inputs[feat] === 'Yes') ? 1 : 0;
        }
        // 3. Handle one-hot encoded multi-class variables (keys with underscores)
        else if (feat.includes('_')) {
            const splitIdx = feat.indexOf('_');
            const prefix = feat.substring(0, splitIdx);
            const suffix = feat.substring(splitIdx + 1);
            
            if (inputs[prefix] !== undefined) {
                val = (inputs[prefix] === suffix) ? 1 : 0;
            }
        }
        
        // Add contribution to decision function
        z += coef * val;
        
        // Keep track of feature weighted contribution for explainability
        if (Math.abs(coef * val) > 0.01) {
            keyContributions.push({
                feature: feat,
                coef: coef,
                value: val,
                contribution: coef * val
            });
        }
    }
    
    // Calculate Logistic Probability: p = 1 / (1 + exp(-z))
    const prob = 1.0 / (1.0 + Math.exp(-z));
    const probPercent = prob * 100;
    
    // Update Gauge in UI
    const fillPath = document.getElementById('gauge-fill-path');
    const dashArray = 125.6; // Represents semicircle circumference
    // Offset ranges from 125.6 (0%) to 0 (100%)
    const offset = dashArray * (1 - prob);
    fillPath.style.strokeDashoffset = offset;
    
    // Update Text outputs
    document.getElementById('prediction-percentage').textContent = `${probPercent.toFixed(1)}%`;
    
    const verdictEl = document.getElementById('prediction-verdict');
    const detailsEl = document.getElementById('prediction-details');
    
    verdictEl.className = 'prediction-verdict'; // Reset
    
    if (prob < 0.30) {
        verdictEl.textContent = 'LOW RISK';
        verdictEl.classList.add('low');
        detailsEl.textContent = 'This customer shows standard behavior and has a high likelihood of retention. No active intervention needed.';
    } else if (prob < 0.60) {
        verdictEl.textContent = 'MEDIUM RISK';
        verdictEl.classList.add('medium');
        detailsEl.textContent = 'Customer demonstrates borderline retention signals. Monitor activity and consider proposing contract upgrades.';
    } else {
        verdictEl.textContent = 'HIGH RISK';
        verdictEl.classList.add('high');
        detailsEl.textContent = 'CRITICAL: Customer is highly likely to churn. Proactively reach out immediately with contract/pricing incentives.';
    }
    
    // Populate top influencers explainability list
    // Sort contributions by magnitude of their contribution
    keyContributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
    
    const listEl = document.getElementById('key-influencers-list');
    listEl.innerHTML = '';
    
    // Show top 4 contributing factors
    const topInfluencers = keyContributions.slice(0, 4);
    
    topInfluencers.forEach(contrib => {
        const li = document.createElement('li');
        const isPositive = contrib.contribution > 0;
        li.className = isPositive ? 'positive' : 'negative';
        
        // Clean feature name for human reading
        let cleanName = contrib.feature
            .replace('Contract_', 'Contract: ')
            .replace('InternetService_', 'Internet: ')
            .replace('PaymentMethod_', 'Pay: ')
            .replace('OnlineSecurity_', 'Security: ')
            .replace('TechSupport_', 'Support: ')
            .replace('MonthlyCharges', 'Monthly Charges')
            .replace('TotalCharges', 'Total Charges');
            
        // Capitalise first letter
        cleanName = cleanName.charAt(0).toUpperCase() + cleanName.slice(1);
        
        const impactText = isPositive ? 'Increases Risk' : 'Reduces Risk';
        const impactClass = isPositive ? 'increase' : 'decrease';
        
        li.innerHTML = `
            <span class="influencer-name">${cleanName}</span>
            <span class="influencer-impact ${impactClass}">${impactText}</span>
        `;
        listEl.appendChild(li);
    });
}
