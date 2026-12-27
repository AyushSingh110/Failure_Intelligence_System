/**
 * Parse CSV text into { headers, rows }.
 *
 * Follows the usual quoting rules: a quoted field may contain commas, line
 * breaks and doubled quotes (""). Blank lines are skipped.
 */
export function parseCSV(text) {
  const records = []
  let record = []
  let field = ''
  let quoted = false

  const endField = () => { record.push(field.trim()); field = '' }
  const endRecord = () => {
    endField()
    if (record.some(value => value !== '')) records.push(record)
    record = []
  }

  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (quoted) {
      if (c !== '"') field += c
      else if (text[i + 1] === '"') { field += '"'; i++ }
      else quoted = false
    } else if (c === '"' && field.trim() === '') {
      field = ''
      quoted = true
    } else if (c === ',') {
      endField()
    } else if (c === '\n') {
      endRecord()
    } else if (c !== '\r') {
      field += c
    }
  }
  endRecord()

  const [headers = [], ...body] = records
  const rows = body.map(values => Object.fromEntries(headers.map((h, i) => [h, values[i] ?? ''])))
  return { headers, rows }
}
