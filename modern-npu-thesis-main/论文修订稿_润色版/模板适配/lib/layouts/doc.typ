#import "../deps.typ": cjk-spacer, show-cn-fakebold, zh
#import "../utils.typ": 字体

#let doc(
  graduate: false,
  it,
) = {
  let margin = if graduate {
    (top: 2.54cm, bottom: 2.54cm, left: 2.5cm, right: 2.5cm)
  } else {
    (top: 2.54cm, bottom: 2.54cm, left: 3.18cm, right: 3.18cm)
  }
  show: show-cn-fakebold
  // 按中文论文排版习惯关闭自动中英插空（中英文间不加空格）
  // show: cjk-spacer
  set text(12pt, top-edge: 0.8em, bottom-edge: 0.2em, font: 字体.宋体混排, hyphenate: true, lang: "zh")
  set smartquote(enabled: false)
  show regex("[a-zA-Z]+"): set text(lang: "en")
  set par(leading: 8pt, spacing: 0pt)
  set align(center)
  set table(stroke: none, align: center, inset: (x: 0pt, y: 4pt))
  set page(
    margin: margin,
  )

  it
}
