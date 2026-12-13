"""Build native draw.io objects and SVGs embedding the same editable page data."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import xml.etree.ElementTree as ET

INDEX = Path(__file__).resolve().parents[2]
OUT = INDEX/'diagrams/research-workflow-20261213'
PALETTE = {'source': ('#ffffff', '#94a3b8'), 'process': ('#ffffff', '#64748b'),
           'risk': ('#eff6ff', '#3b82f6'), 'decision': ('#ffffff', '#64748b'),
           'output': ('#eff6ff', '#2563eb'), 'exception': ('#fff7ed', '#c28242')}



def node(key, label, x, y, kind='process', w=280, h=70):
    return dict(id=key, label=label, x=x, y=y, width=w, height=h, kind=kind)


def edge(a, b, label='', points=None, orientation=None, ports=None):
    return dict(source=a, target=b, label=label, points=points or [], orientation=orientation, ports=ports)


def specifications():
    return [dict(id='overview', title='研究总览', width=1320, height=1120,
      frames=[('01  共享数据：先核验，再进入研究',56,60,1208,250),
              ('02  指数基线',56,350,420,390),
              ('03  增强目标',508,350,756,390),
              ('04  共用执行规则',56,780,1208,150)],
      nodes=[
        node('bars','个股行情\n原始OHLC、量额与状态',88,116,'source',336,64),
        node('actions','公司行动\n分红、送转与核实参考价',492,116,'source',336,64),
        node('weights','历史成分与权重\n参考日、生效日与披露日',896,116,'source',336,64),
        node('clean','统一证券身份与可用时点 · 核对状态和参考价 · 连续复权\n输出：可追溯行情、收益与历史篮子',88,222,'process',1144,64),
        node('baseline','维护历史指数篮子\n换样生效 → 逐日权重漂移',88,408,'process',352,72),
        node('alpha','股票评分 α\n18个价量特征 → HGB → 两头融合',540,408,'risk',324,72),
        node('risk','股票协方差 Σ\n因子模型 F / D → 成熟风险校准',908,408,'risk',324,72),
        node('index-target','指数持仓目标 b\n直接使用重建指数权重',88,564,'output',352,72),
        node('optimizer','约束组合优化\n基准 b + 评分 α + 风险 Σ + 成本',704,564,'output',352,72),
        node('model-target','增强持仓目标 w\n在指数权重附近小幅超配与低配',704,656,'output',352,64),
        node('index-execution','按指数权重买入\n同样受成交限制并扣交易成本',88,834,'process',352,72),
        node('model-execution','按模型评分微调权重\n同样受成交限制并扣交易成本',704,834,'process',352,72),
        node('evaluation','05  结果比较\n净值与净超额 · 主动IR与TE · 回撤、换手及成本',350,1000,'output',620,80)],
      edges=[
        edge('bars','clean',ports=(.5,1,.147,0)),
        edge('actions','clean',ports=(.5,1,.5,0)),
        edge('weights','clean',ports=(.5,1,.853,0)),
        edge('clean','baseline',ports=(.154,1,.5,0)),
        edge('clean','alpha',ports=(.537,1,.5,0)),
        edge('clean','risk',ports=(.858,1,.5,0)),
        edge('baseline','index-target'),
        edge('alpha','optimizer',ports=(.5,1,.25,0),points=[(702,522),(792,522)]),
        edge('risk','optimizer',ports=(.5,1,.75,0),points=[(1070,522),(968,522)]),
        edge('index-target','optimizer','同一基准 b',ports=(1,.5,0,.5)),
        edge('optimizer','model-target'),
        edge('index-target','index-execution'),
        edge('model-target','model-execution'),
        edge('index-execution','evaluation',ports=(.5,1,.15,0),points=[(264,962),(443,962)]),
        edge('model-execution','evaluation',ports=(.5,1,.85,0),points=[(880,962),(877,962)])]),
      dict(id='data', title='数据处理', width=1000, height=800, nodes=[
        node('raw','保留供应商原始字段\n记录文件摘要与来源',45,40,'source'),
        node('identity','统一稳定证券ID\n保留代码变更与历史退市证券',365,40),
        node('clock','连接交易日历、ST和可用日期\n估值资格与成交资格分开',685,40),
        node('evidence','价格与参考价\n有核对依据？',690,185,'decision',265,100),
        node('quarantine','保留缺口与争议记录\n隔离交易，不凭跳空猜分红',365,200,'exception'),
        node('reference','普通日用昨收\n权益日用已核实参考价',685,350),
        node('linked','收益可连续比较？',690,480,'decision',265,95),
        node('segment','未知连接新开分段\n不跨段计算，不把标签填零',365,490,'exception'),
        node('adjusted','累计复权尺度\n同日同比例调整OHLC',685,650),
        node('fields','输出行情、收益和状态\n原值、派生值与来源均可追溯',365,650,'output')], edges=[
        edge('raw','identity'),edge('identity','clock'),edge('clock','evidence'),
        edge('evidence','quarantine','缺少证据'),edge('evidence','reference','证据支持'),
        edge('reference','linked'),edge('linked','segment','不可比'),
        edge('linked','adjusted','可比'),edge('segment','fields'),edge('adjusted','fields')]),
      dict(id='alpha-risk', title='打分与风险优化', width=1000, height=825, nodes=[
        node('prices','决策前连续行情\n当期基准权重 b',40,40,'source'),
        node('x','全市场合格股票的18个X\n逐日排名与缺失标记',40,170),
        node('y','历史成熟五日开盘标签\n按日期截尾、居中和等权',370,170),
        node('fit','每年用此前四年成熟样本\n固定浅层HGB参数拟合',40,310),
        node('alpha','同一预测的两种映射\n幅度与先验融合后等权',40,450),
        node('exposure','历史行业、规模与动量\n截面因子暴露 B',690,40,'source'),
        node('fd','历史截面回归与残差\n估计因子F和特异方差D',690,190,'risk'),
        node('feedback','只使用已成熟参考簿收益\n慢窗口与20日半衰期反馈',690,340,'risk'),
        node('covariance','协方差 BFBᵀ + D\n只缩放一次风险水平',690,490,'risk'),
        node('optimizer','完整账户凸优化\n打分 + 风险 + 换手成本及约束',365,640,'output'),
        node('targets','目标权重与现金预算\n数值失败时沿用实际持仓',365,745,'output')],edges=[
        edge('prices','x'),edge('x','fit'),edge('y','fit'),edge('fit','alpha'),
        edge('exposure','fd'),edge('fd','feedback'),edge('feedback','covariance'),
        edge('alpha','optimizer'),edge('covariance','optimizer'),edge('optimizer','targets')]),
      dict(id='execution', title='每日交易与记账', width=1000, height=800, nodes=[
        node('prior','前一收盘\n旧持仓与现金 V(t−1)',40,40,'source'),
        node('signal','开盘前锁定目标\n仅用此前的信号、风险及ADV',360,40),
        node('overnight','旧仓承担昨收到今开损益\n目标持仓不能提前赚隔夜收益',40,190),
        node('limits','开盘检查可成交条件\n停牌、ST、涨跌停和容量',360,190),
        node('sell','按可成交数量卖出\n扣实际卖出费税和冲击',680,190),
        node('cash','可用现金 = 原现金 + 净卖款\n费用占用资金',680,350),
        node('buy','买单受现金及容量限制\n不足时缩量，按成交扣费',360,350),
        node('post','实际成交后的持仓与现金\n再次检查预测风险和暴露',40,350),
        node('intraday','成交后持仓承担开到收损益\n未成交旧仓继续估值',40,520),
        node('close','今日净损益\n隔夜 + 日内 − 实际费用',360,520,'output'),
        node('compare','两种持仓规则使用相同流程\n计算净值、净超额与风险',680,520,'output'),
        node('next','保留真实模拟持仓与现金\n进入下一交易日',360,680,'output')],edges=[
        edge('prior','signal'),edge('prior','overnight'),edge('signal','limits'),
        edge('limits','sell'),edge('sell','cash'),edge('cash','buy'),edge('buy','post'),
        edge('post','intraday'),edge('intraday','close'),edge('overnight','close',orientation='horizontal'),
        edge('close','compare'),edge('close','next')])]


def endpoints(a, b, orientation=None):
    ax,ay=a['x']+a['width']/2,a['y']+a['height']/2
    bx,by=b['x']+b['width']/2,b['y']+b['height']/2
    horizontal_overlap = min(a['x']+a['width'],b['x']+b['width']) > max(a['x'],b['x'])
    if orientation=='horizontal' or (orientation is None and not horizontal_overlap and abs(bx-ax)>abs(by-ay)):
        return ((a['x']+a['width'] if bx>ax else a['x'],ay),
                (b['x'] if bx>ax else b['x']+b['width'],by),'right' if bx>ax else 'left')
    return ((ax,a['y']+a['height'] if by>ay else a['y']),
            (bx,b['y'] if by>ay else b['y']+b['height']),'bottom' if by>ay else 'top')


def routed(e, nodes):
    a,b=nodes[e['source']],nodes[e['target']]
    if e.get('ports'):
        p=e['ports']
        return ((a['x']+p[0]*a['width'],a['y']+p[1]*a['height']),
                (b['x']+p[2]*b['width'],b['y']+p[3]*b['height']),p)
    start,end,direction=endpoints(a,b,e['orientation'])
    p={'right':(1,.5,0,.5),'left':(0,.5,1,.5),'bottom':(.5,1,.5,0),'top':(.5,0,.5,1)}[direction]
    return start,end,p


def model(page):
    m=ET.Element('mxGraphModel',dx='1000',dy=str(page['height']),grid='1',gridSize='10',guides='1',
                 tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',
                 pageWidth=str(page['width']),pageHeight=str(page['height']),math='0',shadow='0')
    r=ET.SubElement(m,'root');ET.SubElement(r,'mxCell',id='0');ET.SubElement(r,'mxCell',id='1',parent='0')
    for i,(title,x,y,w,h) in enumerate(page.get('frames',[])):
        c=ET.SubElement(r,'mxCell',id='section'+str(i),value=title,style='swimlane;startSize=34;horizontal=1;rounded=1;arcSize=8;html=1;whiteSpace=wrap;fillColor=#f8fafc;swimlaneFillColor=#f8fafc;strokeColor=#dbe3ed;fontColor=#334155;fontSize=15;fontStyle=1;align=left;spacingLeft=16;fontFamily=Noto Sans CJK SC;',vertex='1',parent='1')
        ET.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
    ids={n['id']:n for n in page['nodes']}
    for n in page['nodes']:
        fill,stroke=PALETTE[n['kind']]
        shape='rhombus;' if n['kind']=='decision' else 'rounded=1;arcSize=12;'
        style=shape+'whiteSpace=wrap;html=1;fontSize=14;fontFamily=Noto Sans CJK SC;strokeWidth=1.2;'+f'fillColor={fill};strokeColor={stroke};fontColor=#203744;'
        c=ET.SubElement(r,'mxCell',id=n['id'],value=n['label'].replace('\n','<br>'),style=style,vertex='1',parent='1')
        ET.SubElement(c,'mxGeometry',x=str(n['x']),y=str(n['y']),width=str(n['width']),height=str(n['height']),attrib={'as':'geometry'})
    for i,e in enumerate(page['edges']):
        start,end,ports=routed(e,ids)
        style='edgeStyle=orthogonalEdgeStyle;rounded=1;arcSize=8;orthogonalLoop=1;jettySize=auto;html=1;endArrow=classic;endSize=6;endFill=1;strokeColor=#64748b;strokeWidth=1.4;fontSize=12;labelBackgroundColor=#ffffff;fontColor=#475569;'
        style+=f'exitX={ports[0]};exitY={ports[1]};entryX={ports[2]};entryY={ports[3]};'
        c=ET.SubElement(r,'mxCell',id='edge'+str(i),value=e['label'],style=style,edge='1',parent='1',source=e['source'],target=e['target'])
        geo=ET.SubElement(c,'mxGeometry',relative='1',attrib={'as':'geometry'})
        if e['points']:
            a=ET.SubElement(geo,'Array',attrib={'as':'points'})
            for x,y in e['points']:ET.SubElement(a,'mxPoint',x=str(x),y=str(y))
    return m


def native(pages):
    f=ET.Element('mxfile',host='app.diagrams.net',agent='Index editable workflow',version='24.7.17',type='device')
    for page in pages:
        d=ET.SubElement(f,'diagram',id=page['id'],name=page['title']);d.append(model(page))
    return ET.tostring(f,encoding='unicode')


def svg(page):
    ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns)
    root=ET.Element('{'+ns+'}svg',width=str(page['width']),height=str(page['height']),viewBox=f'0 0 {page["width"]} {page["height"]}',content=native([page]))
    def s(tag,**attrs):return ET.SubElement(root,'{'+ns+'}'+tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
    defs=s('defs');marker=ET.SubElement(defs,'{'+ns+'}marker',id='arrow',viewBox='0 0 10 10',refX='9',refY='5',markerWidth='7',markerHeight='7',orient='auto-start-reverse');ET.SubElement(marker,'{'+ns+'}path',d='M 0 0 L 10 5 L 0 10 z',fill='#64748b')
    s('rect',x=0,y=0,width=page['width'],height=page['height'],fill='white')
    for title,x,y,w,h in page.get('frames',[]):
        s('rect',x=x,y=y,width=w,height=h,rx=10,fill='#f8fafc',stroke='#dbe3ed',stroke_width=1)
        t=s('text',x=x+16,y=y+24,font_size=15,font_weight=600,fill='#334155',font_family='Noto Sans CJK SC, sans-serif');t.text=title
    nodes={n['id']:n for n in page['nodes']}
    for e in page['edges']:
        start,end,ports=routed(e,nodes)
        direction='bottom' if ports[1] in (0,1) and ports[3] in (0,1) else 'right'
        if e['points']:points=[start,*e['points'],end]
        elif direction in ('top','bottom'):
            mid=(start[1]+end[1])/2;points=[start,(start[0],mid),(end[0],mid),end]
        else:
            mid=(start[0]+end[0])/2;points=[start,(mid,start[1]),(mid,end[1]),end]
        s('polyline',points=' '.join(f'{x},{y}' for x,y in points),fill='none',stroke='#64748b',stroke_width='1.4',marker_end='url(#arrow)')
        if e['label']:
            x,y=(start[0]+end[0])/2,(start[1]+end[1])/2;t=s('text',x=x-40,y=y-10,font_size=12,fill='#647882',font_family='Noto Sans CJK SC, Microsoft YaHei, sans-serif');t.text=e['label']
    for n in page['nodes']:
        fill,stroke=PALETTE[n['kind']];x,y,w,h=n['x'],n['y'],n['width'],n['height']
        if n['kind']=='decision':s('polygon',points=f'{x+w/2},{y} {x+w},{y+h/2} {x+w/2},{y+h} {x},{y+h/2}',fill=fill,stroke=stroke,stroke_width='1.4')
        else:s('rect',x=x,y=y,width=w,height=h,rx=10,fill=fill,stroke=stroke,stroke_width='1.4')
        lines=n['label'].split('\n')
        for i,line in enumerate(lines):
            t=s('text',x=x+w/2,y=y+h/2+(i-(len(lines)-1)/2)*22+5,text_anchor='middle',font_size=15,fill='#203744',font_family='Noto Sans CJK SC, Microsoft YaHei, sans-serif');t.text=line
    return ET.tostring(root,encoding='unicode')


def check():
    graph=ET.parse(OUT/'index_research.drawio').getroot();assert len(graph.findall('diagram'))==4
    counts=[]
    for d in graph.findall('diagram'):
        cells=d.findall('./mxGraphModel/root/mxCell');nodes={c.get('id') for c in cells if c.get('vertex')=='1'}
        edges=[c for c in cells if c.get('edge')=='1'];assert nodes and edges
        assert all(c.get('source') in nodes and c.get('target') in nodes for c in edges)
        assert not any('image=' in c.get('style','') for c in cells)
        embedded=ET.parse(OUT/(d.get('id')+'.drawio.svg')).getroot().get('content')
        assert ET.fromstring(embedded).find('diagram').get('id')==d.get('id')
        counts.append(dict(page=d.get('name'),editable_nodes=len(nodes),editable_edges=len(edges)))
    return counts


def build():
    if OUT.exists():raise FileExistsError('Choose a fresh diagram package')
    OUT.mkdir(parents=True);pages=specifications()
    (OUT/'index_research.drawio').write_text(native(pages)+'\n')
    for page in pages:
        (OUT/(page['id']+'.drawio.svg')).write_text(svg(page)+'\n')
        (OUT/(page['id']+'.drawio')).write_text(native([page])+'\n')
    (OUT/'README.md').write_text('# 原生draw.io研究流程\n\nindex_research.drawio包含四页；overview/data/alpha-risk/execution.drawio可分别编辑单页。报告链接直接进入draw.io编辑器，而非图片查看器。XML中的框、文字、分区及连接器均为独立对象。在线编辑生成个人副本，不会自动写回GitHub；保存时下载.drawio文件。离线使用draw.io桌面版。\n\n总览：共享数据 → 指数基线与增强目标 → 相同成交规则 → 结果比较。基准b明确传入增强优化器；两个目标分别经过相同执行规则，之后比较收益。分区不编码额外的金融逻辑。\n\nSVG仅保留供排版检查，不再嵌入报告充当流程图入口。\n\n[原生格式](https://www.drawio.com/docs/reference/file-format/) · [在线打开参数](https://www.drawio.com/docs/reference/supported-url-parameters/)\n')
    counts=check();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/'manifest.json').write_text(json.dumps(dict(native_format='draw.io uncompressed XML',raster_images=0,pages=counts,source_sha256=sha(Path(__file__)),files_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
    if parser.parse_args().check:print(json.dumps(check(),ensure_ascii=False))
    else:build()
