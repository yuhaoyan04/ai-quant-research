# GitHub正文流程图与公式检查

GitHub Markdown API返回流程图A的img元素；线上SVG返回200且类型为image/svg+xml，字节与仓库源文件一致。离线浏览器加载实际GitHub HTML中的该元素，用刚下载的同一SVG字节显示，验证桌面/手机预览。该检查不等同于在GitHub网页内嵌draw.io编辑器；在线编辑和源文件下载链接仍独立保留。

全部74个math-renderer节点与报告公式相同，MathJax 3.2.2兼容性检查无错误。离线复查：python check.py。
