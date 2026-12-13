"""Build native draw.io objects and SVGs embedding the same editable page data."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import xml.etree.ElementTree as ET

INDEX = Path(__file__).resolve().parents[2]
OUT = INDEX/'diagrams/research-workflow-20261212'
PALETTE = {'source': ('#f0f3f8', '#63758a'), 'process': ('#edf8f6', '#257f7a'),
           'risk': ('#fff6e6', '#a87624'), 'decision': ('#fff6e6', '#a87624'),
           'output': ('#eaf1fb', '#416a9a'), 'exception': ('#fff0ee', '#ac5546')}


def node(key, label, x, y, kind='process', w=280, h=70):
    return dict(id=key, label=label, x=x, y=y, width=w, height=h, kind=kind)


def edge(a, b, label='', points=None, orientation=None):
    return dict(source=a, target=b, label=label, points=points or [], orientation=orientation)


def specifications():
    return [dict(id='overview', title='研究总览', width=1000, height=825, nodes=[
        node('bars','行情\nBaoStock等供应商',40,40,'source'),
        node('actions','公司行动\n交易所记录与发行人公告',360,40,'source'),
        node('weights','成分与权重\n官网及公开历史归档',680,40,'source'),
        node('clean','统一身份、日期和状态\n核对参考价并连续复权',360,175),
        node('baseline','维护中证1000指数基线\n换样、权重与逐日收益',40,310),
        node('alpha','18个价量特征 → HGB\n幅度头与排名融合头',360,310),
        node('risk','市场、行业、规模、动量\nF / D 与成熟风险校准',680,310,'risk'),
        node('index-target','组合甲\n按指数权重设置目标',40,445,'output'),
        node('model-target','组合乙：模型微调指数权重\n同时约束风险、仓位和成本',530,445,'output',430),
        node('execution','两组合共用交易与估值规则\n现金、成交限制、费税和冲击',360,585),
        node('evaluation','比较净值与净超额\nIR、TE、回撤、换手和成本',360,720,'output')], edges=[
        edge('bars','clean'),edge('actions','clean'),edge('weights','clean'),
        edge('clean','baseline',orientation='vertical'),edge('clean','alpha'),edge('clean','risk',orientation='vertical'),
        edge('baseline','index-target'),edge('alpha','model-target'),edge('risk','model-target'),
        edge('index-target','execution'),edge('model-target','execution'),edge('execution','evaluation')]),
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


def model(page):
    m=ET.Element('mxGraphModel',dx='1000',dy=str(page['height']),grid='1',gridSize='10',guides='1',
                 tooltips='1',connect='1',arrows='1',fold='1',page='1',pageScale='1',
                 pageWidth='1000',pageHeight=str(page['height']),math='0',shadow='0')
    r=ET.SubElement(m,'root');ET.SubElement(r,'mxCell',id='0');ET.SubElement(r,'mxCell',id='1',parent='0')
    ids={n['id']:n for n in page['nodes']}
    for n in page['nodes']:
        fill,stroke=PALETTE[n['kind']]
        shape='rhombus;' if n['kind']=='decision' else 'rounded=1;arcSize=12;'
        style=shape+'whiteSpace=wrap;html=1;fontSize=14;fontFamily=Noto Sans CJK SC;strokeWidth=1.4;'+f'fillColor={fill};strokeColor={stroke};fontColor=#203744;'
        c=ET.SubElement(r,'mxCell',id=n['id'],value=n['label'].replace('\n','<br>'),style=style,vertex='1',parent='1')
        ET.SubElement(c,'mxGeometry',x=str(n['x']),y=str(n['y']),width=str(n['width']),height=str(n['height']),attrib={'as':'geometry'})
    for i,e in enumerate(page['edges']):
        start,end,direction=endpoints(ids[e['source']],ids[e['target']],e['orientation'])
        ports={'right':(1,.5,0,.5),'left':(0,.5,1,.5),'bottom':(.5,1,.5,0),'top':(.5,0,.5,1)}[direction]
        style='edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;endArrow=block;endFill=1;strokeColor=#718591;strokeWidth=1.5;fontSize=12;'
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
    defs=s('defs');marker=ET.SubElement(defs,'{'+ns+'}marker',id='arrow',viewBox='0 0 10 10',refX='9',refY='5',markerWidth='7',markerHeight='7',orient='auto-start-reverse');ET.SubElement(marker,'{'+ns+'}path',d='M 0 0 L 10 5 L 0 10 z',fill='#718591')
    s('rect',x=0,y=0,width=page['width'],height=page['height'],fill='white')
    nodes={n['id']:n for n in page['nodes']}
    for e in page['edges']:
        start,end,direction=endpoints(nodes[e['source']],nodes[e['target']],e['orientation'])
        if e['points']:points=[start,*e['points'],end]
        elif direction in ('top','bottom'):
            mid=(start[1]+end[1])/2;points=[start,(start[0],mid),(end[0],mid),end]
        else:
            mid=(start[0]+end[0])/2;points=[start,(mid,start[1]),(mid,end[1]),end]
        s('polyline',points=' '.join(f'{x},{y}' for x,y in points),fill='none',stroke='#718591',stroke_width='1.6',marker_end='url(#arrow)')
        if e['label']:
            x,y=points[len(points)//2];t=s('text',x=x+8,y=y-7,font_size=12,fill='#647882',font_family='Noto Sans CJK SC, Microsoft YaHei, sans-serif');t.text=e['label']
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
    for page in pages:(OUT/(page['id']+'.drawio.svg')).write_text(svg(page)+'\n')
    (OUT/'README.md').write_text('# 可编辑的研究流程\n\n打开index_research.drawio可编辑全部四页；overview/data/alpha-risk/execution.drawio.svg也各自内嵌本页原生图数据。节点、文本和带source/target的连接器均为独立对象，不使用位图。用draw.io桌面版或diagrams.net的“文件→打开”导入，随后可拖动节点、改文字和重接连线。\n\n格式依据：https://www.drawio.com/docs/reference/file-format/\n')
    counts=check();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/'manifest.json').write_text(json.dumps(dict(native_format='draw.io uncompressed XML',raster_images=0,pages=counts,source_sha256=sha(Path(__file__)),files_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
    if parser.parse_args().check:print(json.dumps(check(),ensure_ascii=False))
    else:build()
