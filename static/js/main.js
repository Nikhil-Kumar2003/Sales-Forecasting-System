function runForecast() {
    const category = document.getElementById('category').value;
    const region = document.getElementById('region').value;
    const sales_channel = document.getElementById('sales_channel').value;
    const promotion_type = document.getElementById('promotion_type').value;
    const units_sold = parseFloat(document.getElementById('units_sold').value);
    const unit_price = parseFloat(document.getElementById('unit_price').value);
    const marketing_spend = parseFloat(document.getElementById('marketing_spend').value);
    const forecast_weeks = parseInt(document.getElementById('forecast_weeks').value);
    const is_holiday = document.getElementById('is_holiday_season').checked ? 1 : 0;

    if (!units_sold || !unit_price) {
        showError('Please enter valid Units Sold and Unit Price.');
        return;
    }

    document.getElementById('placeholder-box').classList.add('d-none');
    document.getElementById('result-box').classList.add('d-none');
    document.getElementById('error-box').classList.add('d-none');
    document.getElementById('loading-box').classList.remove('d-none');

    fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            category, region, sales_channel, promotion_type,
            units_sold, unit_price, marketing_spend,
            forecast_weeks, is_holiday_season: is_holiday
        })
    })
        .then(res => res.json())
        .then(data => {
            document.getElementById('loading-box').classList.add('d-none');
            if (data.status === 'error') {
                showError(data.message);
                return;
            }
            renderResults(data);
        })
        .catch(err => {
            document.getElementById('loading-box').classList.add('d-none');
            showError('Network error: ' + err.message);
        });
}

function renderResults(data) {
    const f = data.forecast;

    const summaryHTML = `
    <div class="col-6 col-md-3">
      <div class="summary-card">
        <div class="summary-val text-primary">Rs.${formatNum(f.total_revenue)}</div>
        <div class="summary-lbl">Total Revenue</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="summary-card">
        <div class="summary-val text-success">Rs.${formatNum(f.total_profit)}</div>
        <div class="summary-lbl">Total Profit</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="summary-card">
        <div class="summary-val text-warning">Rs.${formatNum(f.avg_weekly)}</div>
        <div class="summary-lbl">Avg Weekly Revenue</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="summary-card">
        <div class="summary-val text-info">${f.profit_margin}%</div>
        <div class="summary-lbl">Profit Margin</div>
      </div>
    </div>
  `;
    document.getElementById('summary-cards').innerHTML = summaryHTML;

    const chartUrl = data.chart_url + '?t=' + new Date().getTime();
    document.getElementById('forecast-chart').src = chartUrl;

    let tableHTML = '';
    f.dates.forEach((date, i) => {
        const margin = ((f.profits[i] / f.revenues[i]) * 100).toFixed(1);
        tableHTML += `
      <tr>
        <td><span class="badge bg-primary">Week ${i + 1}</span></td>
        <td>${date}</td>
        <td class="fw-semibold text-primary">Rs.${formatNum(f.revenues[i])}</td>
        <td class="fw-semibold text-success">Rs.${formatNum(f.profits[i])}</td>
        <td><span class="badge bg-success">${margin}%</span></td>
      </tr>
    `;
    });
    document.getElementById('forecast-table').innerHTML = tableHTML;

    document.getElementById('result-box').classList.remove('d-none');
}

function formatNum(num) {
    return Number(num).toLocaleString('en-IN', {
        minimumFractionDigits: 0,
        maximumFractionDigits: 0
    });
}

function showError(msg) {
    document.getElementById('error-msg').textContent = msg;
    document.getElementById('error-box').classList.remove('d-none');
    document.getElementById('placeholder-box').classList.add('d-none');
    document.getElementById('result-box').classList.add('d-none');
}