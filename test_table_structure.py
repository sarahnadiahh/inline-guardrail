import unittest

from table_structure import resolve_table
from web_evidence import TextExtractor, retrieve_web_passages


def extract_rows(html):
    parser = TextExtractor()
    parser.feed(html)
    return parser.table_passages


class TableStructureTests(unittest.TestCase):
    def test_year_and_status_are_inherited_only_for_explicit_rowspan(self):
        rows = extract_rows('<main><h1>Product catalogue</h1><table>'
            '<tr><th>Year</th><th>Product</th><th>Status</th></tr>'
            '<tr><td rowspan="2">2025</td><td>Orion Base</td><td rowspan="2">Available</td></tr>'
            '<tr><td>Orion Pro</td></tr>'
            '<tr><td>2026</td><td>Nova Base</td><td>Planned</td></tr></table></main>')
        self.assertIn('2025 | Orion Pro | Available', rows[1]['excerpt'])
        self.assertEqual([(c['text'], c['inherited']) for c in rows[1]['table_cells']],
                         [('2025', True), ('Orion Pro', False), ('Available', True)])
        self.assertNotIn('Available', rows[2]['model_text'])
        self.assertIn('Status: Planned', rows[2]['model_text'])

    def test_no_forward_fill_without_declared_span(self):
        rows = extract_rows('<h1>Readings</h1><table><tr><th>Time</th><th>Value</th></tr>'
            '<tr><td>2025</td><td>Measured</td></tr><tr><td></td><td>Unknown</td></tr></table>')
        self.assertNotIn('2025', rows[1]['excerpt'])
        self.assertEqual(rows[1]['table_cells'][0]['text'], '')

    def test_multilevel_headers_and_colspan_align_fields(self):
        rows = extract_rows('<h1>Laboratory results</h1><table>'
            '<thead><tr><th rowspan="2">Sample</th><th colspan="2">Measurement</th></tr>'
            '<tr><th>Temperature</th><th>Pressure</th></tr></thead>'
            '<tbody><tr><td>Sample Alpha</td><td>21</td><td>98</td></tr></tbody></table>')
        self.assertIn('Measurement / Temperature: 21', rows[0]['model_text'])
        self.assertIn('Measurement / Pressure: 98', rows[0]['model_text'])
        self.assertNotIn('Temperature: 98', rows[0]['model_text'])

    def test_rowspan_zero_stops_at_row_group_boundary(self):
        rows = extract_rows('<h1>Departments</h1><table><tr><th>Division</th><th>Name</th></tr>'
            '<tbody><tr><td rowspan="0">Science</td><td>Alex Lee</td></tr>'
            '<tr><td>Sam Kim</td></tr></tbody>'
            '<tbody><tr><td>Arts</td><td>Morgan Green</td></tr></tbody></table>')
        self.assertIn('Science | Sam Kim', rows[1]['excerpt'])
        self.assertNotIn('Science', rows[2]['excerpt'])
        self.assertIn('Arts | Morgan Green', rows[2]['excerpt'])

    def test_nonzero_span_cannot_leak_into_next_row_group(self):
        rows = extract_rows('<h1>Teams</h1><table><tr><th>Year</th><th>Name</th></tr>'
            '<tbody><tr><td rowspan="50">2024</td><td>Team Alpha</td></tr></tbody>'
            '<tbody><tr><td>2025</td><td>Team Beta</td></tr></tbody></table>')
        self.assertNotIn('2024', rows[1]['excerpt'])

    def test_shared_value_keeps_its_original_source_cell_coordinates(self):
        rows = extract_rows('<h1>Records</h1><table><tr><th>Year</th><th>Name</th></tr>'
            '<tr><td rowspan="2">2025</td><td>Alpha Record</td></tr>'
            '<tr><td>Beta Record</td></tr></table>')
        inherited = rows[1]['table_cells'][0]
        self.assertEqual((inherited['source_row'], inherited['source_cell']), (2, 1))
        self.assertTrue(inherited['inherited'])

    def test_row_header_is_data_not_a_global_column_header(self):
        rows = extract_rows('<h1>Profiles</h1><table><tr><th scope="row">Director</th>'
            '<td>Alex Lee</td></tr><tr><th scope="row">Deputy</th><td>Sam Kim</td></tr></table>')
        self.assertEqual(len(rows), 2)
        self.assertNotIn('Director', rows[1]['excerpt'])

    def test_values_do_not_leak_between_separate_tables(self):
        rows = extract_rows('<h1>Groups</h1><table><tr><td rowspan="10">2025</td>'
            '<td>Alpha Group</td></tr></table><table><tr><td>2026</td><td>Beta Group</td></tr></table>')
        self.assertNotIn('2025', rows[1]['excerpt'])

    def test_optional_cell_and_row_closing_tags(self):
        rows = extract_rows('<h1>Inventory</h1><table><tr><th>Name<th>Count'
            '<tr><td>Alpha Item<td>3<tr><td>Beta Item<td>4</table>')
        self.assertIn('Alpha Item | 3', rows[0]['excerpt'])
        self.assertIn('Beta Item | 4', rows[1]['excerpt'])

    def test_record_identity_does_not_borrow_status_from_other_rows(self):
        rows = extract_rows('<h1>Catalogue</h1><table><tr><th>Year</th><th>Title</th><th>Status</th></tr>'
            '<tr><td rowspan="2">2025</td><td>Alpha</td><td rowspan="2">Main role</td></tr>'
            '<tr><td>Target Record</td></tr></table>')
        selected = retrieve_web_passages(rows, 'Target Record had a main role in 2025.', '')
        self.assertEqual(len(selected), 1)
        self.assertIn('Target Record', selected[0]['excerpt'])
        self.assertNotIn('Alpha', selected[0]['excerpt'])

    def test_release_symbol_remains_literal_without_invented_status(self):
        rows = extract_rows('<h1>Projects</h1><table><tr><th>Year</th><th>Title</th></tr>'
            '<tr><td>TBA</td><td>Future Project †</td></tr></table>')
        self.assertIn('†', rows[0]['model_text'])
        self.assertNotIn('released', rows[0]['model_text'])

    def test_malformed_attributes_are_bounded(self):
        rows = resolve_table([{'group': 1, 'cells': [
            {'text': 'Alpha', 'colspan': 'invalid', 'rowspan': '-4'},
            {'text': 'Beta', 'colspan': '999999999', 'rowspan': '999999999'}]}])
        self.assertEqual(rows, [])  # Invalid-width row is not published with shifted columns.


if __name__ == '__main__':
    unittest.main()
