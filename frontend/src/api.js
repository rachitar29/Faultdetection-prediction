
const API_BASE = '/api/v1/ml'

async function request(path, options = {}) {
  let response

  try {
    response = await fetch(`${API_BASE}${path}`, options)
  } catch {
    throw new Error(
      'Cannot connect to the backend. Check that FastAPI is running on http://127.0.0.1:8000.',
    )
  }

  const contentType = response.headers.get('content-type') || ''
  const data = contentType.includes('application/json')
    ? await response.json()
    : await response.text()

  if (!response.ok) {
    const detail =
      typeof data === 'object'
        ? data.detail || data.message || JSON.stringify(data)
        : data

    throw new Error(detail || `Request failed with HTTP ${response.status}`)
  }

  return data
}

function fileFormData(file) {
  const formData = new FormData()
  formData.append('file', file)
  return formData
}

export function checkHealth() {
  return request('/health')
}

export function predictEquipment(payload) {
  return request('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function uploadPredictionCsv(file) {
  return request('/predict-csv', {
    method: 'POST',
    body: fileFormData(file),
  })
}

export async function downloadPredictionCsv(file, type = 'predictions') {
  const endpoint =
    type === 'rejected'
      ? '/predict-csv/download/rejected'
      : '/predict-csv/download'

  const response = await fetch(`${API_BASE}${endpoint}`, {
    method: 'POST',
    body: fileFormData(file),
  })

  if (!response.ok) {
    const contentType = response.headers.get('content-type') || ''
    let message = `Download failed with HTTP ${response.status}`

    if (contentType.includes('application/json')) {
      const data = await response.json()
      message = data.detail || data.message || message
    }

    throw new Error(message)
  }

  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')

  link.href = url
  link.download =
    type === 'rejected'
      ? 'rejected_rows.csv'
      : 'batch_predictions.csv'

  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}
