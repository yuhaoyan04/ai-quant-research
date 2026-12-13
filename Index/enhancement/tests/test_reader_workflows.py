import xml.etree.ElementTree as ET

from build_editable_research_workflows import native, specifications, svg


def test_drawio_contains_editable_nodes_and_connectors():
    document = ET.fromstring(native(specifications()))
    assert len(document.findall('diagram')) == 4
    for diagram in document.findall('diagram'):
        cells = diagram.findall('./mxGraphModel/root/mxCell')
        ids = {c.get('id') for c in cells if c.get('vertex') == '1'}
        edges = [c for c in cells if c.get('edge') == '1']
        assert len(ids) >= 10 and len(edges) >= 10
        assert all(c.get('source') in ids and c.get('target') in ids for c in edges)


def test_node_label_and_geometry_can_roundtrip_independently():
    document = ET.fromstring(native(specifications()))
    first = document.find('./diagram/mxGraphModel/root/mxCell[@vertex="1"]')
    first.set('value', '独立修改的节点文字')
    first.find('mxGeometry').set('x', '120')
    restored = ET.fromstring(ET.tostring(document))
    changed = restored.find('./diagram/mxGraphModel/root/mxCell[@vertex="1"]')
    assert changed.get('value') == '独立修改的节点文字'
    assert changed.find('mxGeometry').get('x') == '120'
    assert len(restored.findall('diagram')) == 4


def test_svg_keeps_native_data_and_uses_no_raster_objects():
    for page in specifications():
        preview = ET.fromstring(svg(page))
        embedded = ET.fromstring(preview.get('content'))
        assert embedded.find('diagram').get('name') == page['title']
        assert not preview.findall('.//{http://www.w3.org/2000/svg}image')
        assert preview.findall('.//{http://www.w3.org/2000/svg}text')


def test_overview_explicitly_passes_baseline_into_optimizer():
    page=specifications()[0]
    pairs={(e['source'],e['target']) for e in page['edges']}
    assert ('index-target','optimizer') in pairs
    assert ('alpha','optimizer') in pairs and ('risk','optimizer') in pairs
    assert ('index-target','index-execution') in pairs
    assert ('model-target','model-execution') in pairs
    assert ('index-execution','evaluation') in pairs and ('model-execution','evaluation') in pairs


def test_overview_connectors_do_not_cross_unrelated_cards():
    from build_editable_research_workflows import routed
    page=specifications()[0];nodes={n['id']:n for n in page['nodes']}
    for e in page['edges']:
        start,end,ports=routed(e,nodes)
        if e['points']:points=[start,*e['points'],end]
        elif ports[1] in (0,1) and ports[3] in (0,1):
            mid=(start[1]+end[1])/2;points=[start,(start[0],mid),(end[0],mid),end]
        else:
            mid=(start[0]+end[0])/2;points=[start,(mid,start[1]),(mid,end[1]),end]
        for a,b in zip(points,points[1:]):
            assert a[0]==b[0] or a[1]==b[1]
            for name,n in nodes.items():
                if name in (e['source'],e['target']):continue
                x,y,w,h=n['x'],n['y'],n['width'],n['height']
                if a[0]==b[0]:cross=x<a[0]<x+w and max(min(a[1],b[1]),y)<min(max(a[1],b[1]),y+h)
                else:cross=y<a[1]<y+h and max(min(a[0],b[0]),x)<min(max(a[0],b[0]),x+w)
                assert not cross,(e['source'],e['target'],name)
