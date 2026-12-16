#import "@preview/cetz:0.4.2": canvas, draw
#let plan = json("../../experiments/recoverable_kv/results/full/compact.json")
#let ink = rgb("#10253D")
#let teal = rgb("#007967")
#set page(width: auto, height: auto, margin: 14pt, fill: rgb("#F5F8FC"))
#set text(font: "DejaVu Sans", size: 11pt, fill: ink)
#canvas(length: 1pt, {
  import draw: *
  content((0, 98), text(size: 14pt, weight: "bold")[Compact  /  All 28 layers retain 128 channels], anchor:"west")
  for (i, label) in ("Layer","K bits","V bits","Extra pages").enumerate() {
    content((0, 66-i*20), text(weight:"bold")[#label], anchor:"west")
  }
  for i in range(28) {
    let x = 92+i*21
    content((x,66),text(size: 9pt)[#i])
    for (j,bits) in (plan.key_bits.at(i),plan.value_bits.at(i),plan.delay_pages.at(i)).enumerate(){
      let y=46-20*j
      let col = if j==2 {if bits==3 { rgb("#BDECDC") } else {rgb("#E4EBF2")}} else if bits==16 {ink} else if bits==8 {teal} else {rgb("#FBC37D")}
      rect((x - 9.6,y - 9),(x + 9.6,y + 9),fill:col,stroke:none)
      content((x,y), text(size: 9pt, weight:"bold",fill:if bits>=8 {white} else {ink})[#bits])
    }
  }
})
