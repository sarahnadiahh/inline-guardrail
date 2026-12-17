"""Resolve explicit HTML cell spans without inferring missing table values."""


def resolve_table(rows, max_columns=64):
    """Return row-local cells with their source coordinates and column labels.

    Each input row has a group and cells. Row spans end at the row-group
    boundary; rowspan=0 lasts to that boundary. No value is forward-filled
    unless an actual HTML span declares the shared cell.
    """
    rows = rows[:500]
    active, labels, resolved = {}, {}, []
    previous_group = None
    def span(value, maximum, zero=False):
        try:
            number = int(value)
        except (ValueError, TypeError):
            return 1
        if zero and number == 0:
            return 0
        return min(maximum, max(1, number))
    for row_index, row in enumerate(rows):
        group = row.get('group')
        if row_index and group != previous_group:
            active.clear()
        previous_group = group
        active = {column: cell for column, cell in active.items() if cell['end_row'] > row_index}
        grid = dict(active)
        cursor = 0
        malformed = False
        for cell_index, cell in enumerate(row['cells']):
            width = span(cell.get('colspan'), max_columns)
            height = span(cell.get('rowspan'), len(rows), zero=True)
            if height == 0:
                height = next((i - row_index for i in range(row_index + 1, len(rows))
                               if rows[i].get('group') != group), len(rows) - row_index)
            while cursor < max_columns and any(c in grid for c in range(cursor, cursor + width)):
                cursor += 1
            if cursor + width > max_columns:
                malformed = True
                break
            origin = {'text': cell['text'], 'source_row': row_index + 1,
                      'source_cell': cell_index + 1, 'header': cell.get('header', False),
                      'scope': cell.get('scope', ''), 'rowspan': height, 'colspan': width,
                      'end_row': row_index + height}
            for column in range(cursor, cursor + width):
                grid[column] = origin
                if height > 1:
                    active[column] = origin
            cursor += width
        if malformed:
            # Do not publish a row with potentially shifted field associations.
            active.clear()
            continue
        is_header = bool(row['cells']) and all(c.get('header') and c.get('scope') not in ('row', 'rowgroup')
                                                for c in row['cells'])
        if is_header:
            for column, cell in grid.items():
                value = cell['text']
                if value and value not in labels.setdefault(column, []):
                    labels[column].append(value)
        cells = []
        for column in sorted(grid):
            cell = grid[column]
            cells.append({k: v for k, v in cell.items() if k != 'end_row'} | {
                'column': column + 1, 'inherited': cell['source_row'] != row_index + 1,
                'column_label': ' / '.join(labels.get(column, []))})
        resolved.append({'row': row_index + 1, 'is_header': is_header, 'cells': cells})
    return resolved
