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
