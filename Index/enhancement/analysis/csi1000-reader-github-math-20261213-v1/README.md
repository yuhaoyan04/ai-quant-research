# GitHub公式校验

GitHub Markdown API实际返回74个math-renderer节点，与报告74个公式逐项一致。再将这些节点中的LaTeX交给MathJax 3.2.2，74个均渲染成功。GitHub采用MathJax，但这里不声称其部署版本恰为3.2.2。

修复：移出表格中的长公式；避免百分号、花括号和竖线转义被Markdown消耗；避免下标被当成强调标记；为行内公式补齐空格边界。

离线复查：python check.py。重做MathJax转换时，在独立环境安装mathjax-full@3.2.2，再设置MATHJAX_MODULE为该包目录执行node render-mathjax.cjs；请在副本中运行以保留归档。

[GitHub数学公式语法](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions)
