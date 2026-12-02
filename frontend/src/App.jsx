
import { useEffect, useState } from 'react'
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ChevronRight,
  CircleHelp,
  Clock3,
  Cpu,
  Download,
  FileSpreadsheet,
  Gauge,
  LayoutDashboard,
  LoaderCircle,
  Menu,
  RefreshCw,
  ShieldCheck,
  Upload,
  Wrench,
  XCircle,
  Zap,
} from 'lucide-react'

import {
  checkHealth,
  predictEquipment,
  uploadPredictionCsv,
  downloadPredictionCsv,
} from './api'

import './App.css'

const INITIAL_FORM = {
  equipment_id: 'MACHINE_001',
  airTemperature: '300.5',
  processTemperature: '310.0',
  rotationalSpeed: '1500',
  torque: '40',
  toolWear: '100',
  type: 'L',
}

const SENSOR_FIELDS = [
  {
    key: 'airTemperature',
    label: 'Air temperature',
    unit: 'K',
    min: 1,
    step: '0.1',
  },
  {
    key: 'processTemperature',
    label: 'Process temperature',
    unit: 'K',
    min: 1,
    step: '0.1',
  },
  {
    key: 'rotationalSpeed',
    label: 'Rotational speed',
    unit: 'rpm',
    min: 0,
    step: '1',
  },
  {
    key: 'torque',
    label: 'Torque',
    unit: 'Nm',
    step: '0.1',
  },
  {
    key: 'toolWear',
    label: 'Tool wear',
    unit: 'min',
    min: 0,
    step: '1',
  },
]

function formatDate(value) {
  if (!value) return '—'

  const date = new Date(value)

  if (Number.isNaN(date.getTime())) return value

  return date.toLocaleString()
}

function percent(value) {
  const number = Number(value)
  return Number.isFinite(number) ? `${(number * 100).toFixed(2)}%` : '—'
}

function riskClass(risk) {
  const value = String(risk || '').toLowerCase()

  if (value.includes('high') || value.includes('critical')) return 'danger'
  if (value.includes('medium') || value.includes('moderate')) return 'warning'

  return 'safe'
}

function StatCard({ label, value, detail, icon: Icon, tone = 'blue' }) {
  return (
    <article className="stat-card">
      <div className={`stat-icon ${tone}`}>
        <Icon size={19} />
      </div>
      <div className="stat-copy">
        <span className="stat-label">{label}</span>
        <strong>{value}</strong>
        <span className="stat-detail">{detail}</span>
      </div>
    </article>
  )
}

function SectionHeading({ eyebrow, title, description, action }) {
  return (
    <div className="section-heading">
      <div>
        <span className="eyebrow">{eyebrow}</span>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  )
}

function RiskBadge({ risk }) {
  return (
    <span className={`risk-badge ${riskClass(risk)}`}>
      <span className="risk-dot" />
      {risk || 'Unknown'} risk
    </span>
  )
}

function EmptyState({ icon: Icon, title, description }) {
  return (
    <div className="empty-state">
      <div className="empty-icon">
        <Icon size={25} />
      </div>
      <h3>{title}</h3>
      <p>{description}</p>
    </div>
  )
}

function App() {
  const [activePage, setActivePage] = useState('overview')
  const [health, setHealth] = useState('checking')
  const [healthMessage, setHealthMessage] = useState('')
  const [form, setForm] = useState(INITIAL_FORM)
  const [prediction, setPrediction] = useState(null)
  const [predicting, setPredicting] = useState(false)
  const [predictionError, setPredictionError] = useState('')

  const [csvFile, setCsvFile] = useState(null)
  const [batchResult, setBatchResult] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [batchError, setBatchError] = useState('')
  const [downloading, setDownloading] = useState('')

  async function refreshHealth() {
    setHealth('checking')

    try {
      const result = await checkHealth()
      setHealth('online')
      setHealthMessage(result.message || result.service || 'Backend connected')
    } catch (error) {
      setHealth('offline')
      setHealthMessage(error.message)
    }
  }

  useEffect(() => {
    refreshHealth()
  }, [])

  function updateForm(event) {
    const { name, value } = event.target
    setForm((current) => ({ ...current, [name]: value }))
  }

  async function handlePrediction(event) {
    event.preventDefault()
    setPredicting(true)
    setPredictionError('')
    setPrediction(null)

    const sensorData = {
      'Air temperature [K]': Number(form.airTemperature),
      'Process temperature [K]': Number(form.processTemperature),
      'Rotational speed [rpm]': Number(form.rotationalSpeed),
      'Torque [Nm]': Number(form.torque),
      'Tool wear [min]': Number(form.toolWear),
      Type: form.type,
    }

    if (
      Object.entries(sensorData)
        .filter(([key]) => key !== 'Type')
        .some(([, value]) => !Number.isFinite(value))
    ) {
      setPredictionError('Enter valid numeric values for every sensor field.')
      setPredicting(false)
      return
    }

    try {
      const result = await predictEquipment({
        equipment_id: form.equipment_id.trim() || 'UNIDENTIFIED_MACHINE',
        sensor_data: sensorData,
      })

      setPrediction(result)
    } catch (error) {
      setPredictionError(error.message)
    } finally {
      setPredicting(false)
    }
  }

  async function handleCsvUpload(event) {
    event.preventDefault()

    if (!csvFile) {
      setBatchError('Choose a CSV file before uploading.')
      return
    }

    setUploading(true)
    setBatchError('')
    setBatchResult(null)

    try {
      const result = await uploadPredictionCsv(csvFile)
      setBatchResult(result)
    } catch (error) {
      setBatchError(error.message)
    } finally {
      setUploading(false)
    }
  }

  async function handleDownload(type) {
    if (!csvFile) return

    setDownloading(type)
    setBatchError('')

    try {
      await downloadPredictionCsv(csvFile, type)
    } catch (error) {
      setBatchError(error.message)
    } finally {
      setDownloading('')
    }
  }

  const batchSummary = batchResult?.summary
  const previewRows = batchResult?.preview_rows || []
  const rejectedRows = batchResult?.rejected_preview_rows || []
  const anomalyDetails =
    prediction?.anomaly_details ||
    prediction?.anomaly_results ||
    {}

  const navigation = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'prediction', label: 'Live prediction', icon: Activity },
    { id: 'batch', label: 'Batch analysis', icon: FileSpreadsheet },
  ]

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <Activity size={23} />
          </div>
          <div>
            <strong>FaultSense</strong>
            <span>Predictive intelligence</span>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav className="side-nav" aria-label="Main navigation">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              className={`nav-item ${activePage === id ? 'active' : ''}`}
              onClick={() => setActivePage(id)}
            >
              <Icon size={18} />
              <span>{label}</span>
              {activePage === id && <ChevronRight size={16} />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <span className={`status-indicator ${health}`} />
            <div>
              <strong>
                {health === 'online'
                  ? 'Backend online'
                  : health === 'checking'
                    ? 'Checking backend'
                    : 'Backend offline'}
              </strong>
              <span>FastAPI service</span>
            </div>
            <button
              type="button"
              className="icon-button"
              onClick={refreshHealth}
              title="Refresh backend status"
              aria-label="Refresh backend status"
            >
              <RefreshCw size={15} />
            </button>
          </div>
          <div className="sidebar-footer">
            <span>FAULT DETECTION & PREDICTION</span>
            <span>ML dashboard · v1.0</span>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <ChevronRight size={14} />
            <strong>
              {navigation.find((item) => item.id === activePage)?.label}
            </strong>
          </div>

          <div className="topbar-right">
            <span className={`connection-pill ${health}`}>
              <span className="status-indicator" />
              {health === 'online'
                ? 'System connected'
                : health === 'checking'
                  ? 'Connecting'
                  : 'Disconnected'}
            </span>
            <div className="avatar">ML</div>
          </div>
        </header>

        <div className="page-content">
          {activePage === 'overview' && (
            <OverviewPage
              health={health}
              healthMessage={healthMessage}
              onNavigate={setActivePage}
              prediction={prediction}
              batchSummary={batchSummary}
            />
          )}

          {activePage === 'prediction' && (
            <PredictionPage
              form={form}
              updateForm={updateForm}
              onSubmit={handlePrediction}
              predicting={predicting}
              error={predictionError}
              prediction={prediction}
              anomalyDetails={anomalyDetails}
            />
          )}

          {activePage === 'batch' && (
            <BatchPage
              csvFile={csvFile}
              setCsvFile={setCsvFile}
              onSubmit={handleCsvUpload}
              uploading={uploading}
              error={batchError}
              summary={batchSummary}
              previewRows={previewRows}
              rejectedRows={rejectedRows}
              onDownload={handleDownload}
              downloading={downloading}
            />
          )}
        </div>
      </main>
    </div>
  )
}

function OverviewPage({
  health,
  healthMessage,
  onNavigate,
  prediction,
  batchSummary,
}) {
  return (
    <>
      <SectionHeading
        eyebrow="SYSTEM OVERVIEW"
        title="Predictive maintenance"
        description="Monitor equipment condition, detect anomalies, and support maintenance decisions."
        action={
          <button
            type="button"
            className="primary-button"
            onClick={() => onNavigate('prediction')}
          >
            <Zap size={17} />
            New prediction
          </button>
        }
      />

      <section className="welcome-banner">
        <div className="welcome-content">
          <span className="banner-kicker">
            <ShieldCheck size={15} /> INTELLIGENT EQUIPMENT MONITORING
          </span>
          <h2>Turn sensor data into maintenance insight.</h2>
          <p>
            Run an equipment assessment or analyze multiple sensor records
            using your integrated machine-learning pipeline.
          </p>
          <div className="banner-actions">
            <button
              type="button"
              className="banner-button"
              onClick={() => onNavigate('prediction')}
            >
              Run live prediction <ArrowUpRight size={16} />
            </button>
            <button
              type="button"
              className="banner-link"
              onClick={() => onNavigate('batch')}
            >
              Analyze a CSV
            </button>
          </div>
        </div>
        <div className="banner-graphic" aria-hidden="true">
          <div className="graphic-ring ring-one" />
          <div className="graphic-ring ring-two" />
          <div className="graphic-core">
            <Cpu size={43} />
          </div>
          <span className="graphic-node node-one"><Activity size={16} /></span>
          <span className="graphic-node node-two"><Gauge size={16} /></span>
          <span className="graphic-node node-three"><Zap size={16} /></span>
        </div>
      </section>

      <div className="section-subheading">
        <div>
          <h2>System status</h2>
          <p>Current connection and model service information</p>
        </div>
        <span className={`status-tag ${health}`}>
          <span className="status-indicator" />
          {health === 'online'
            ? 'Operational'
            : health === 'checking'
              ? 'Checking'
              : 'Offline'}
        </span>
      </div>

      <div className="stats-grid">
        <StatCard
          label="API connection"
          value={health === 'online' ? 'Connected' : health === 'checking' ? 'Checking' : 'Offline'}
          detail={healthMessage || 'FastAPI health endpoint'}
          icon={Activity}
          tone={health === 'online' ? 'green' : 'orange'}
        />
        <StatCard
          label="Classification model"
          value="XGBoost"
          detail="Registered failure classifier"
          icon={Cpu}
          tone="blue"
        />
        <StatCard
          label="Anomaly detectors"
          value="03"
          detail="Isolation Forest · LOF · One-Class SVM"
          icon={Gauge}
          tone="purple"
        />
        <StatCard
          label="Explainability"
          value="SHAP"
          detail="TreeExplainer integration"
          icon={Zap}
          tone="orange"
        />
      </div>

      <div className="content-grid overview-grid">
        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Prediction workflow</h2>
              <p>Available assessment capabilities</p>
            </div>
            <Activity size={19} className="muted-icon" />
          </div>

          <div className="workflow-list">
            <WorkflowItem
              number="01"
              title="Failure classification"
              description="Estimate equipment failure probability with XGBoost."
              icon={ShieldCheck}
            />
            <WorkflowItem
              number="02"
              title="Anomaly detection"
              description="Compare sensor behavior using three unsupervised detectors."
              icon={AlertTriangle}
            />
            <WorkflowItem
              number="03"
              title="Explainability"
              description="Identify the strongest contributing sensor features with SHAP."
              icon={Zap}
            />
            <WorkflowItem
              number="04"
              title="Maintenance guidance"
              description="Combine model outputs into risk levels and recommendations."
              icon={Wrench}
              last
            />
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Latest activity</h2>
              <p>Results from this dashboard session</p>
            </div>
            <Clock3 size={19} className="muted-icon" />
          </div>

          {prediction ? (
            <div className="activity-result">
              <div className="activity-result-top">
                <span className="activity-icon"><Activity size={18} /></span>
                <div>
                  <strong>Live prediction completed</strong>
                  <span>{prediction.equipment_id || 'Equipment'}</span>
                </div>
              </div>
              <div className="activity-metric">
                <span>Failure probability</span>
                <strong>{percent(prediction.failure_probability)}</strong>
              </div>
              <div className="activity-metric">
                <span>Risk level</span>
                <RiskBadge risk={prediction.risk_level} />
              </div>
            </div>
          ) : batchSummary ? (
            <div className="activity-result">
              <div className="activity-result-top">
                <span className="activity-icon"><FileSpreadsheet size={18} /></span>
                <div>
                  <strong>Batch analysis completed</strong>
                  <span>{batchSummary.total_rows} input rows</span>
                </div>
              </div>
              <div className="activity-metric">
                <span>Successful predictions</span>
                <strong>{batchSummary.successful_predictions}</strong>
              </div>
              <div className="activity-metric">
                <span>Rejected rows</span>
                <strong>{batchSummary.rejected_rows}</strong>
              </div>
            </div>
          ) : (
            <EmptyState
              icon={Clock3}
              title="No recent predictions"
              description="Your latest live or batch assessment will appear here."
            />
          )}
        </section>
      </div>

      <div className="notice">
        <CircleHelp size={17} />
        <p>
          Model outputs are decision-support estimates, not certified safety
          measurements. Health scores are inverse failure probabilities and
          should not be interpreted as calibrated physical health.
        </p>
      </div>
    </>
  )
}

function WorkflowItem({ number, title, description, icon: Icon, last }) {
  return (
    <div className={`workflow-item ${last ? 'last' : ''}`}>
      <span className="workflow-number">{number}</span>
      <span className="workflow-icon"><Icon size={18} /></span>
      <div>
        <strong>{title}</strong>
        <p>{description}</p>
      </div>
      <CheckCircle2 size={17} className="workflow-check" />
    </div>
  )
}

function PredictionPage({
  form,
  updateForm,
  onSubmit,
  predicting,
  error,
  prediction,
  anomalyDetails,
}) {
  const factors = prediction?.explanations?.top_factors || []

  return (
    <>
      <SectionHeading
        eyebrow="EQUIPMENT ASSESSMENT"
        title="Live prediction"
        description="Enter sensor readings to evaluate equipment condition and potential failure risk."
      />

      <div className="content-grid prediction-grid">
        <section className="panel form-panel">
          <div className="panel-heading">
            <div>
              <h2>Sensor input</h2>
              <p>Provide the six required AI4I sensor fields</p>
            </div>
            <span className="required-label">* Required</span>
          </div>

          <form onSubmit={onSubmit}>
            <label className="field-label" htmlFor="equipment_id">
              Equipment ID
            </label>
            <input
              id="equipment_id"
              name="equipment_id"
              value={form.equipment_id}
              onChange={updateForm}
              placeholder="e.g. MACHINE_001"
            />

            <div className="field-grid">
              {SENSOR_FIELDS.map((field) => (
                <div className="field-group" key={field.key}>
                  <label className="field-label" htmlFor={field.key}>
                    {field.label} <span>({field.unit})</span>
                  </label>
                  <input
                    id={field.key}
                    name={field.key}
                    type="number"
                    step={field.step}
                    min={field.min}
                    value={form[field.key]}
                    onChange={updateForm}
                    required
                  />
                </div>
              ))}
            </div>

            <div className="field-group type-field">
              <label className="field-label" htmlFor="type">
                Machine type
              </label>
              <select
                id="type"
                name="type"
                value={form.type}
                onChange={updateForm}
              >
                <option value="L">L — Low</option>
                <option value="M">M — Medium</option>
                <option value="H">H — High</option>
              </select>
            </div>

            {error && <ErrorMessage message={error} />}

            <button
              className="primary-button full-button"
              type="submit"
              disabled={predicting}
            >
              {predicting ? (
                <><LoaderCircle className="spin" size={17} /> Analyzing sensor data...</>
              ) : (
                <><Zap size={17} /> Run prediction</>
              )}
            </button>
          </form>
        </section>

        <section className="panel result-panel">
          <div className="panel-heading">
            <div>
              <h2>Assessment result</h2>
              <p>Integrated ML prediction output</p>
            </div>
            <span className="result-live-tag">LIVE</span>
          </div>

          {!prediction ? (
            <EmptyState
              icon={Gauge}
              title="Awaiting sensor data"
              description="Submit the sensor form to view failure probability, risk, anomaly checks, and explanations."
            />
          ) : (
            <div className="result-content">
              <div className={`prediction-status ${prediction.failure_prediction === 'FAILURE' ? 'failure' : 'normal'}`}>
                {prediction.failure_prediction === 'FAILURE'
                  ? <AlertTriangle size={21} />
                  : <CheckCircle2 size={21} />}
                <div>
                  <span>Failure classification</span>
                  <strong>{prediction.failure_prediction || 'Unknown'}</strong>
                </div>
                <RiskBadge risk={prediction.risk_level} />
              </div>

              <div className="probability-card">
                <div className="probability-heading">
                  <span>Failure probability</span>
                  <strong>{percent(prediction.failure_probability)}</strong>
                </div>
                <div className="probability-track">
                  <div
                    className="probability-fill"
                    style={{
                      width: `${Math.max(0, Math.min(100, Number(prediction.failure_probability || 0) * 100))}%`,
                    }}
                  />
                </div>
                <div className="probability-foot">
                  <span>0%</span>
                  <span>100%</span>
                </div>
              </div>

              <div className="result-metrics">
                <div>
                  <span>Health score</span>
                  <strong>{prediction.model_metadata?.health_score ?? '—'}<small>/100</small></strong>
                </div>
                <div>
                  <span>Maintenance priority</span>
                  <strong>{prediction.model_metadata?.maintenance_priority || '—'}</strong>
                </div>
              </div>

              <div className="result-divider" />

              <div className="subsection-title">
                <h3>Anomaly detector results</h3>
                <span>{Object.keys(anomalyDetails).length} detectors</span>
              </div>

              <div className="detector-list">
                {Object.entries(anomalyDetails).map(([name, detail]) => (
                  <div className="detector-row" key={name}>
                    <span className={`detector-indicator ${detail.is_anomaly ? 'detected' : ''}`} />
                    <span>{name}</span>
                    <strong className={detail.is_anomaly ? 'text-danger' : 'text-safe'}>
                      {detail.is_anomaly ? 'Anomaly' : 'Normal'}
                    </strong>
                  </div>
                ))}
                {Object.keys(anomalyDetails).length === 0 && (
                  <p className="muted-text">No anomaly details returned.</p>
                )}
              </div>

              <div className="result-divider" />

              <div className="subsection-title">
                <h3>Maintenance recommendation</h3>
                <Wrench size={17} />
              </div>
              <p className="recommendation-text">
                {Array.isArray(prediction.recommendations)
                  ? prediction.recommendations.join(' ')
                  : prediction.recommendations || 'No recommendation returned.'}
              </p>

              <div className="result-divider" />

              <div className="subsection-title">
                <h3>Top SHAP factors</h3>
                <span>{prediction.explanations?.explanation_method || 'Explainability'}</span>
              </div>
              {factors.length > 0 ? (
                <div className="factor-list">
                  {factors.map((factor) => (
                    <div className="factor-row" key={factor.feature}>
                      <span>{factor.feature}</span>
                      <div>
                        <strong>{Number(factor.shap_value).toFixed(5)}</strong>
                        <small>{factor.impact}</small>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="muted-text">No SHAP factors returned.</p>
              )}

              {prediction.rul_available && (
                <div className="rul-note">
                  <Clock3 size={17} />
                  RUL prediction: {prediction.rul_prediction ?? 'Available'}
                </div>
              )}

              <p className="result-timestamp">
                Assessed {formatDate(prediction.timestamp)}
              </p>
            </div>
          )}
        </section>
      </div>

      <div className="notice">
        <CircleHelp size={17} />
        <p>
          The health score is calculated as the inverse of model failure
          probability. It is not a calibrated physical measurement. RUL
          requires separate compatible NASA C-MAPSS input.
        </p>
      </div>
    </>
  )
}

function BatchPage({
  csvFile,
  setCsvFile,
  onSubmit,
  uploading,
  error,
  summary,
  previewRows,
  rejectedRows,
  onDownload,
  downloading,
}) {
  const [dragging, setDragging] = useState(false)

  function selectFile(file) {
    if (!file) return

    if (!file.name.toLowerCase().endsWith('.csv')) {
      setCsvFile(null)
      return
    }

    setCsvFile(file)
  }

  function onDrop(event) {
    event.preventDefault()
    setDragging(false)
    selectFile(event.dataTransfer.files?.[0])
  }

  return (
    <>
      <SectionHeading
        eyebrow="MULTI-ROW ASSESSMENT"
        title="Batch analysis"
        description="Upload a sensor CSV to run integrated predictions across multiple equipment records."
      />

      <section className="panel upload-panel">
        <div className="panel-heading">
          <div>
            <h2>Upload sensor dataset</h2>
            <p>CSV format · Maximum upload size 25 MB</p>
          </div>
          <FileSpreadsheet size={21} className="muted-icon" />
        </div>

        <form onSubmit={onSubmit}>
          <label
            className={`drop-zone ${dragging ? 'dragging' : ''}`}
            onDragOver={(event) => {
              event.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
          >
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={(event) => selectFile(event.target.files?.[0])}
            />
            <span className="upload-icon"><Upload size={24} /></span>
            <strong>{csvFile ? csvFile.name : 'Drop your CSV file here'}</strong>
            <span>
              {csvFile
                ? `${(csvFile.size / 1024).toFixed(1)} KB · Selected`
                : 'or click to browse your computer'}
            </span>
            <small>Supported format: .csv</small>
          </label>

          <div className="upload-help">
            <CircleHelp size={16} />
            Required columns: Air temperature [K], Process temperature [K],
            Rotational speed [rpm], Torque [Nm], Tool wear [min], Type.
          </div>

          {error && <ErrorMessage message={error} />}

          <button
            type="submit"
            className="primary-button"
            disabled={!csvFile || uploading}
          >
            {uploading ? (
              <><LoaderCircle className="spin" size={17} /> Processing file...</>
            ) : (
              <><Activity size={17} /> Analyze CSV</>
            )}
          </button>
        </form>
      </section>

      {summary && (
        <>
          <div className="section-subheading batch-heading">
            <div>
              <h2>Batch results</h2>
              <p>Processing summary for {summary.total_rows} uploaded rows</p>
            </div>
            <span className="status-tag online">
              <CheckCircle2 size={14} /> {summary.status || 'Completed'}
            </span>
          </div>

          <div className="stats-grid batch-stats">
            <StatCard
              label="Total rows"
              value={summary.total_rows ?? 0}
              detail="Records submitted"
              icon={FileSpreadsheet}
              tone="blue"
            />
            <StatCard
              label="Successful"
              value={summary.successful_predictions ?? 0}
              detail="Predictions generated"
              icon={CheckCircle2}
              tone="green"
            />
            <StatCard
              label="Rejected"
              value={summary.rejected_rows ?? 0}
              detail="Rows requiring review"
              icon={XCircle}
              tone="orange"
            />
            <StatCard
              label="SHAP explanations"
              value={summary.shap_explanations_available ?? 0}
              detail="Per-row explanations"
              icon={Zap}
              tone="purple"
            />
          </div>

          <div className="download-actions">
            <button
              type="button"
              className="secondary-button"
              disabled={!csvFile || downloading !== ''}
              onClick={() => onDownload('predictions')}
            >
              {downloading === 'predictions'
                ? <LoaderCircle className="spin" size={16} />
                : <Download size={16} />}
              Download predictions
            </button>
            <button
              type="button"
              className="secondary-button"
              disabled={!csvFile || Number(summary.rejected_rows) === 0 || downloading !== ''}
              onClick={() => onDownload('rejected')}
            >
              {downloading === 'rejected'
                ? <LoaderCircle className="spin" size={16} />
                : <Download size={16} />}
              Download rejected rows
            </button>
          </div>

          <section className="panel table-panel">
            <div className="panel-heading">
              <div>
                <h2>Prediction preview</h2>
                <p>Successful records returned by the API</p>
              </div>
              <span className="table-count">{previewRows.length} shown</span>
            </div>
            {previewRows.length > 0 ? (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Row</th>
                      <th>Machine type</th>
                      <th>Failure probability</th>
                      <th>Prediction</th>
                      <th>Risk</th>
                      <th>Priority</th>
                    </tr>
                  </thead>
                  <tbody>
                    {previewRows.map((row, index) => (
                      <tr key={`${row.row_number || index}-${index}`}>
                        <td>{row.row_number ?? index + 1}</td>
                        <td>{row.Type || '—'}</td>
                        <td>{percent(row.failure_probability)}</td>
                        <td>
                          <span className={`table-status ${row.failure_predicted ? 'failure' : 'normal'}`}>
                            {row.failure_predicted ? 'Failure' : 'Normal'}
                          </span>
                        </td>
                        <td><RiskBadge risk={row.risk_level} /></td>
                        <td>{row.maintenance_priority || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <EmptyState
                icon={FileSpreadsheet}
                title="No successful rows"
                description="There are no successful prediction records to display."
              />
            )}
          </section>

          {rejectedRows.length > 0 && (
            <section className="panel table-panel rejected-panel">
              <div className="panel-heading">
                <div>
                  <h2>Rejected rows</h2>
                  <p>Rows that failed input validation or prediction processing</p>
                </div>
                <span className="table-count danger-count">{summary.rejected_rows} rejected</span>
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Row</th>
                      <th>Processing status</th>
                      <th>Rejection stage</th>
                      <th>Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rejectedRows.map((row, index) => (
                      <tr key={`${row.row_number || index}-${index}`}>
                        <td>{row.row_number ?? index + 1}</td>
                        <td><span className="table-status failure">{row.processing_status}</span></td>
                        <td>{row.rejection_stage || '—'}</td>
                        <td className="reason-cell">{row.rejection_reason || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          <div className="notice">
            <CircleHelp size={17} />
            <p>
              Predictions are model outputs, not ground-truth validation.
              Failure metrics are not calculated from uploaded labels.
              Rejected rows should be reviewed before resubmission.
            </p>
          </div>
        </>
      )}
    </>
  )
}

function ErrorMessage({ message }) {
  return (
    <div className="error-message" role="alert">
      <AlertCircle size={17} />
      <span>{message}</span>
    </div>
  )
}

export default App

