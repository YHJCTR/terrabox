#import "../deps.typ": outrageous
#import "../layouts/floats.typ": numbering-format

// 目录页
#let outline-page(
  title: none,
  indent: none,
  weight: none,
  fill: none,
  vspace: none,
  gap: none,
) = {
  [
    #heading(level: 1, outlined: false, title)

    #set outline(indent: level => indent.slice(0, calc.min(level + 1, indent.len())).sum())
    #show outline.entry: entry => {
      let entry-page-number = counter(page).at(entry.element.location()).first()
      let in-mainmatter-or-later = query(
        selector(label("__nwpu_mainmatter_start__")).before(entry.element.location()),
      ).len() > 0
      let page-display = if not in-mainmatter-or-later {
        numbering("I", entry-page-number)
      } else {
        numbering("1", entry-page-number)
      }
      let is-abstract = entry.element.body == [*Abstract*]

      outrageous.show-entry(
        entry,
        font: (auto,),
        font-weight: weight,
        fill: fill,
        vspace: vspace,
        gap: gap,
        fill-right-pad: 0em,
        fill-align: false,
        body-transform: (level, prefix, body) => {
          if is-abstract { [ABSTRACT] }
        },
        page-transform: (level, page) => {
          set text(weight: "regular")
          page-display
        },
      )
    }

    #outline(title: none, depth: 3)
  ]
}

// 图目录 / 表目录页（对齐西工大硕士学位论文前置清单体例）
#let figure-outline-page(
  title: none,
  target: figure.where(kind: image),
  fill: (repeat(gap: 2pt)[.],),
) = {
  [
    #heading(level: 1, outlined: true, title)

    #set par(first-line-indent: 0pt, leading: 0.85em, spacing: 0.55em)
    #show outline.entry: entry => {
      let loc = entry.element.location()
      let page-num = counter(page).at(loc).first()
      let fmt = numbering-format.at(loc)
      let chap-nums = counter(heading).at(loc)
      let fig-nums = counter(target).at(loc)
      let chap-idx = if chap-nums.len() > 0 { chap-nums.first() } else { 0 }
      let fig-idx = if fig-nums.len() > 0 { fig-nums.first() } else { 0 }
      let prefix-str = numbering(fmt, chap-idx, fig-idx)

      // 跨章留白：若为本章第 1 个图表且非全篇第 1 个图表，增加半行间距
      let prev-figs = query(selector(target).before(loc, inclusive: false))
      let extra-top = if fig-idx == 1 and prev-figs.len() > 0 { 0.7em } else { 0pt }

      // 提取纯题注文本
      let cap-body = if entry.element.caption != none { entry.element.caption.body } else { entry.body() }

      block(above: extra-top, below: 0.35em, breakable: false)[
        #outrageous.show-entry(
          entry,
          font: (auto,),
          font-weight: ("regular",),
          fill: fill,
          vspace: (none,),
          gap: (1.0em,),
          fill-right-pad: 0.4em,
          fill-align: false,
          prefix-transform: (level, prefix) => box(width: 2.6em)[#prefix-str],
          body-transform: (level, prefix, body) => cap-body,
          page-transform: (level, page) => {
            set text(weight: "regular")
            str(page-num)
          },
        )
      ]
    }

    #outline(title: none, target: target)
  ]
}
