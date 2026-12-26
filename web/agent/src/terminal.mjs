// Render a static transcript. Only SGR changes presentation. Cursor movement,
// terminal titles, hyperlinks and other controls never become markup or URLs.
const controls =
  /(?:\x1b\[|\x9b)([0-?]*)[ -/]*([@-~]|$)|(?:\x1b[\]PX^_]|[\x90\x98\x9d-\x9f])[^\x07\x1b\x9c\r\n]*(?:\x07|\x1b\\|\x9c)?|\x1b[ -/]*[0-~]|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]/g

// Use readable foreground colors on the dark output panel.
const palette = [
  '#94aaa3',
  '#ff928d',
  '#7de2ab',
  '#efcd80',
  '#8dbdff',
  '#dfa1ef',
  '#7bdcdf',
  '#dae6e2',
  '#abc1bb',
  '#ffb5ad',
  '#a6f4be',
  '#ffe59b',
  '#b2d4ff',
  '#f0bcff',
  '#adf6f9',
  '#ffffff',
]

function sgr(previous, params) {
  let style = { ...previous }
  const codes = params.split(';').map(Number)
  for (let i = 0; i < codes.length; i++) {
    const code = codes[i]
    if (code === 0) style = {}
    else if (code === 1) style.fontWeight = 700
    else if (code === 2) style.opacity = 0.72
    else if (code === 3) style.fontStyle = 'italic'
    else if (code === 4) style.textDecoration = 'underline'
    else if (code === 22) {
      delete style.fontWeight
      delete style.opacity
    } else if (code === 23) delete style.fontStyle
    else if (code === 24) delete style.textDecoration
    else if (code === 39) delete style.color
    else if (code >= 30 && code <= 37) style.color = palette[code - 30]
    else if (code >= 90 && code <= 97) style.color = palette[code - 90 + 8]
    else if (code === 38 || code === 48 || code === 58) {
      // Consume extended color parameters together so RGB values cannot
      // accidentally turn on bold, dim or other unrelated styles.
      const mode = codes[++i]
      if (mode === 5) {
        const index = codes[++i]
        if (code === 38 && index < 16) style.color = palette[index]
      } else if (mode === 2) i += 3
    }
  }
  return style
}

export function terminalOutput(raw) {
  const source = raw.replace(/\r\n?/g, '\n')
  const runs = []
  let offset = 0,
    style = {}
  function append(end) {
    if (end > offset) runs.push({ text: source.slice(offset, end), style })
  }
  for (const match of source.matchAll(controls)) {
    append(match.index)
    if (match[2] === 'm') style = sgr(style, match[1])
    offset = match.index + match[0].length
  }
  append(source.length)
  return { runs, text: runs.map((run) => run.text).join('') }
}
