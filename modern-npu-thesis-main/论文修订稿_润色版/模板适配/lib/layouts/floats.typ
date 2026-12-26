#import "../deps.typ": algorithm-figure, cap-style, capfig-style, captab-style, i-figured, style-algorithm, zh
#import "../utils.typ": 字体

// 统一编号格式状态：正文 "1-1"，附录 "A-1"
#let numbering-format = state("nwpu-numbering-format", "1-1")

// 英文写作模式状态，由 setup-floats 在正文开始时写入
#let english-writing-state = state("nwpu-english-writing", false)

#let with-numbering-format(format, it) = {
  numbering-format.update(format)
  show: cap-style.with(numbering-format: format)
  it
}

#let algorithm(title: none, ..body) = {
  algorithm-figure(
    title,
    supplement: context {
      let en = english-writing-state.get()
      if en { [Algorithm] } else { [算法] }
    },
    inset: 0.43em,
    ..body,
  )
}

// 三线伪代码算法框（对齐西工大硕士学位论文“算法 X.Y”排版样式）
#let algo-box(
  title: none,
  label: none,
  inputs: (),
  output: none,
  steps: (),
  placement: auto,
) = {
  let content = figure(
    kind: "algo-block",
    supplement: [算法],
    numbering: n => context {
      let ch = counter(heading).get().at(0, default: 1)
      [#ch.#n]
    },
    caption: none,
    placement: placement,
  )[
    #block(width: 100%, breakable: false, above: 8pt, below: 8pt)[
      #set par(first-line-indent: 0pt, justify: false, leading: 0.55em)
      #set text(size: 9.5pt)
      #set align(left)
      #line(length: 100%, stroke: 1.2pt + black)
      #block(above: 4pt, below: 4pt)[
        #context {
          let ch = counter(heading).get().at(0, default: 1)
          let n = counter(figure.where(kind: "algo-block")).get().at(0, default: 1)
          [*算法 #ch.#n* #h(0.6em) #title]
        }
      ]
      #line(length: 100%, stroke: 0.7pt + black)
      #v(4pt)
      #if inputs.len() > 0 [
        #block(above: 0pt, below: 3pt)[*输入：*]
        #for item in inputs [
          #block(above: 3pt, below: 3pt, inset: (left: 1.6em))[#item]
        ]
        #v(3pt)
      ]
      #grid(
        columns: (1.7em, 1fr, auto),
        column-gutter: (0.45em, 0.8em),
        row-gutter: 4.5pt,
        align: (right, left, right),
        ..steps.enumerate().map(((idx, st)) => {
          let indent = st.at(0)
          let code = st.at(1)
          let cmt = st.at(2, default: none)
          (
            text(size: 8.8pt)[#(idx + 1):],
            pad(left: indent * 1.3em)[#code],
            if cmt != none {
              text(size: 8.6pt, fill: rgb("#4B5563"))[#cmt]
            } else { [] },
          )
        }).flatten()
      )
      #if output != none [
        #block(above: 4pt, below: 4pt)[*输出：* #output]
      ]
      #line(length: 100%, stroke: 1.2pt + black)
    ]
  ]
  if label != none { [#content #label] } else { content }
}

#let equation-note(body) = context {
  let en = english-writing-state.get()
  block(width: 100%)[
    #set par(first-line-indent: 0pt, justify: false)
    #set text(zh(5))
    #if en {
      [where ]
    } else {
      [式中，]
    }
    #body
  ]
}

#let setup-floats(
  graduate: false,
  english-writing: false,
  // 研究生正文行距，由 mainmatter 传入，用于与段落 leading 保持一致的间距（仅 graduate 分支使用）
  leading: 11.8pt,
  body,
) = {
  english-writing-state.update(english-writing)

  let line-height = 23pt

  // 算法样式
  show figure.where(kind: "algorithm"): set text(zh(5))
  show: style-algorithm.with(
    caption-style: body => text(zh(5), strong(body)),
    hlines: (
      grid.hline(stroke: 1.5pt + black),
      grid.hline(stroke: 1pt + black),
      grid.hline(stroke: 1.5pt + black),
    ),
  )
  // 本科生格式要求：算法三线表前后各空一行，与图、表的处理一致
  // 注意：必须定义在 style-algorithm 之后（后定义的 show 规则先应用），block 才会包在三线表外层
  show figure.where(kind: "algorithm"): it => block(
    above: if graduate { auto } else { line-height },
    below: if graduate { auto } else { line-height },
    breakable: true,
    it,
  )

  // 公式编号
  set math.equation(supplement: if english-writing { [Equation] } else { [式] })
  show math.equation.where(block: true): i-figured.show-equation.with(
    numbering: (..nums) => context {
      set text(font: 字体.宋体混排)
      if graduate {
        numbering("(" + numbering-format.get() + ")", ..nums)
      } else {
        [（#numbering(numbering-format.get(), ..nums)）]
      }
    },
  )

  // cap-able 全局样式（共享参数）
  show: cap-style.with(
    numbering-format: "1-1",
    use-chapter: true,
    caption-size: zh(5),
    pre-supplement-number-spacing: if english-writing { 0.3em } else { 0em },
  )

  // 表格样式
  show table: it => {
    set par(justify: false)
    block(width: 100%)[#align(center)[#it]]
  }
  set table(
    stroke: if graduate { 1pt } else { 0.5pt },
    align: center + horizon,
  )

  // 表格独有配置
  show: captab-style.with(
    three-line-table: if graduate { true } else { false },
    supplement: if english-writing { "Table" } else { "表" },
    body-size: zh(5),
    cell-inset: (x: if graduate { 0.5em } else { 0.8em }, y: if graduate { 0.55em } else { 0.7em }),
    middle-rule: 1pt,
    caption-text: if graduate { (font: 字体.宋体混排) } else { (font: 字体.黑体) },
    caption-below: if graduate { 17pt } else { 10pt },
    table-below: if graduate { leading } else { line-height },
    caption-above: if graduate { 12pt } else { line-height },
    breakable: false,
    continued-caption: true,
    width: if graduate { 100% } else { auto },
    number-title-spacing: if graduate { auto } else { 0.5em },
    extra-rule: if graduate { 1pt } else { 0.5pt },
  )

  // 图片独有配置
  show: capfig-style.with(
    supplement: if english-writing { "Figure" } else { "图" },
    show-subcaption: true,
    label-style: if english-writing { "(a)" } else { "（a）" },
    subcaption-number-title-spacing: if english-writing { 2pt } else { 0pt },
    caption-above: 0pt,
    figure-below: if graduate { auto } else { line-height },
    figure-above: if graduate { auto } else { line-height },
    subref-style: "full",
  )

  body
}
